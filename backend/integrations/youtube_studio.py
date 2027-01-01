"""YouTube Studio Helper: SEO titles, chapter timestamps, and thumbnail snapshots."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from backend.security import subprocess_no_window_kwargs, validate_subprocess_args


def _fmt_chapter_ts(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h > 0 else f"{m:02d}:{sec:02d}"


def generate_youtube_studio_package(
    project_title: str,
    clips: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate SEO title options, description with chapter timestamps, and hashtags."""
    sorted_clips = sorted(clips, key=lambda c: float(c.get("start_time", 0.0)))
    chapters = ["00:00 Intro"]
    tags: list[str] = []

    for idx, c in enumerate(sorted_clips, start=1):
        ts = _fmt_chapter_ts(float(c.get("start_time", 0.0)))
        chapters.append(f"{ts} {c.get('title', f'Highlight {idx}')}")
        for t in c.get("suggested_tags", []):
            if t not in tags:
                tags.append(t)

    top = max(clips, key=lambda c: int(c.get("virality_score", 0)), default={})
    top_title = str(top.get("title") or project_title)
    seo_titles = [
        f"{top_title} (Full Breakdown)",
        f"Why Nobody Talks About This: {project_title}",
        f"{project_title} — Top {len(clips)} Moments",
    ]
    hashtags = " ".join(f"#{t}" for t in (tags[:8] or ["shorts", "video", "clipforge"]))
    description = (
        f"{project_title}\n\n"
        "Chapters:\n"
        + "\n".join(chapters)
        + f"\n\n{hashtags}\n"
    )
    return {
        "seo_titles": seo_titles,
        "chapters": chapters,
        "description": description,
        "tags": tags[:15],
    }


def extract_thumbnail_snapshots(
    video_path: str | Path,
    output_dir: str | Path,
    timestamps: list[float],
    ffmpeg_bin: str,
) -> list[str]:
    """Extract crisp JPEG thumbnail frames at the given timestamps via FFmpeg."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for i, ts in enumerate(timestamps[:5]):
        out = out_dir / f"thumb_{i + 1}.jpg"
        cmd = validate_subprocess_args(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, ts):.3f}",
                "-i",
                str(Path(video_path).resolve()),
                "-vframes",
                "1",
                "-q:v",
                "2",
                str(out),
            ]
        )
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, check=False, **subprocess_no_window_kwargs())
        if res.returncode == 0 and out.is_file():
            paths.append(str(out))
    return paths
