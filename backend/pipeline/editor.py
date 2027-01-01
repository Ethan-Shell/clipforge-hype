"""Interactive clip editor: transcript word-level recutting & scene-only re-rendering."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from backend.pipeline.reframe import CropBox, CropSegment, ReframePlan, render_reframed_clip
from backend.pipeline.transcribe import WordTimestamp
from backend.security import subprocess_no_window_kwargs, validate_subprocess_args


@dataclass
class SceneEditSpec:
    """User-editable crop specification for a single scene inside a clip."""

    scene_index: int
    start_time: float
    end_time: float
    layout: str
    primary_box: CropBox
    secondary_box: CropBox | None = None


def compute_kept_segments(
    clip_start: float,
    clip_end: float,
    words: list[WordTimestamp],
    deleted_word_indices: Iterable[int],
    pad_sec: float = 0.03,
) -> list[tuple[float, float]]:
    """Compute kept [start, end] intervals after removing toggled-off transcript words."""
    deleted = set(deleted_word_indices)
    removed_ranges: list[tuple[float, float]] = []
    for idx, w in enumerate(words):
        if idx in deleted:
            r_start = max(clip_start, w.start - pad_sec)
            r_end = min(clip_end, w.end + pad_sec)
            if r_end > r_start:
                removed_ranges.append((r_start, r_end))

    if not removed_ranges:
        return [(round(clip_start, 3), round(clip_end, 3))]

    # Merge overlapping removed ranges
    removed_ranges.sort()
    merged: list[tuple[float, float]] = [removed_ranges[0]]
    for rs, re in removed_ranges[1:]:
        prev_s, prev_e = merged[-1]
        if rs <= prev_e + 0.05:
            merged[-1] = (prev_s, max(prev_e, re))
        else:
            merged.append((rs, re))

    kept: list[tuple[float, float]] = []
    cursor = clip_start
    for rs, re in merged:
        if rs > cursor + 0.05:
            kept.append((round(cursor, 3), round(rs, 3)))
        cursor = max(cursor, re)
    if clip_end > cursor + 0.05:
        kept.append((round(cursor, 3), round(clip_end, 3)))

    return kept


def remap_words_to_cuts(
    words: list[WordTimestamp],
    deleted_word_indices: Iterable[int],
    kept_segments: list[tuple[float, float]],
) -> list[WordTimestamp]:
    """Shift remaining word timestamps to match the concatenated recut clip timeline."""
    deleted = set(deleted_word_indices)
    remapped: list[WordTimestamp] = []
    timeline_offset = 0.0

    for seg_start, seg_end in kept_segments:
        seg_dur = seg_end - seg_start
        for idx, w in enumerate(words):
            if idx in deleted:
                continue
            if w.end <= seg_start or w.start >= seg_end:
                continue
            new_start = timeline_offset + max(0.0, w.start - seg_start)
            new_end = timeline_offset + min(seg_dur, w.end - seg_start)
            if new_end > new_start:
                remapped.append(
                    WordTimestamp(
                        word=w.word,
                        start=round(new_start, 3),
                        end=round(new_end, 3),
                        confidence=w.confidence,
                    )
                )
        timeline_offset += seg_dur

    return remapped


def recut_clip_by_transcript(
    video_path: str | Path,
    output_path: str | Path,
    kept_segments: list[tuple[float, float]],
    ffmpeg_bin: str,
    encoder: str = "libx264",
) -> Path:
    """Rebuild a clip by concatenating kept time segments via FFmpeg trim/atrim filtergraph."""
    if not kept_segments:
        raise ValueError("Cannot recut clip: all segments were deleted.")

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    parts: list[str] = []
    concat_inputs: list[str] = []

    for i, (s, e) in enumerate(kept_segments):
        parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{i}]")
        parts.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{i}]")
        concat_inputs.append(f"[v{i}][a{i}]")

    parts.append(f"{''.join(concat_inputs)}concat=n={len(kept_segments)}:v=1:a=1[vout][aout]")
    filtergraph = ";".join(parts)

    enc_args = ["-c:v", encoder]
    if encoder == "libx264":
        enc_args.extend(["-preset", "veryfast", "-crf", "22"])

    cmd = validate_subprocess_args(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(Path(video_path).resolve()),
            "-filter_complex",
            filtergraph,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            *enc_args,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, check=False, **subprocess_no_window_kwargs())
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg transcript recut failed: {res.stderr.strip()}")
    return out


def rerender_edited_scenes(
    source_video: str | Path,
    source_width: int,
    source_height: int,
    scenes: list[SceneEditSpec],
    dirty_scene_indices: Iterable[int],
    scene_cache_dir: str | Path,
    output_path: str | Path,
    ffmpeg_bin: str,
    encoder: str = "libx264",
) -> dict[str, object]:
    """Re-render ONLY edited (or uncached) scenes and stream-copy assemble the final 9:16 clip."""
    if not scenes:
        raise ValueError("No scenes provided for scene-level re-render.")

    cache_dir = Path(scene_cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dirty_set = set(dirty_scene_indices)
    rendered_indices: list[int] = []
    reused_indices: list[int] = []
    scene_files: list[Path] = []

    for spec in sorted(scenes, key=lambda s: s.scene_index):
        chunk_path = cache_dir / f"scene_{spec.scene_index:04d}.mp4"
        if spec.scene_index in dirty_set or not chunk_path.is_file():
            plan = ReframePlan(
                source_width=source_width,
                source_height=source_height,
                layout=spec.layout,
                segments=[
                    CropSegment(
                        start_time=spec.start_time,
                        end_time=spec.end_time,
                        layout=spec.layout,
                        primary_box=spec.primary_box,
                        secondary_box=spec.secondary_box,
                    )
                ],
            )
            render_reframed_clip(
                video_path=source_video,
                output_path=chunk_path,
                plan=plan,
                ffmpeg_bin=ffmpeg_bin,
                encoder=encoder,
            )
            rendered_indices.append(spec.scene_index)
        else:
            reused_indices.append(spec.scene_index)
        scene_files.append(chunk_path)

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        concat_list = Path(fh.name)
        for sf in scene_files:
            escaped = str(sf).replace("'", "'\\''")
            fh.write(f"file '{escaped}'\n")

    try:
        cmd = validate_subprocess_args(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out),
            ]
        )
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False, **subprocess_no_window_kwargs())
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg scene concat failed: {res.stderr.strip()}")
    finally:
        concat_list.unlink(missing_ok=True)

    return {
        "output_path": str(out),
        "rendered_scenes": rendered_indices,
        "reused_scenes": reused_indices,
    }
