"""Ultra-fast scene boundary detection via FFmpeg C-native scene filter with OpenCV fallback."""

from __future__ import annotations

import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from backend.security import subprocess_no_window_kwargs, validate_subprocess_args


PTS_TIME_RE = re.compile(r"pts_time:(\d+(?:\.\d+)?)")


@dataclass
class SceneBoundary:
    index: int
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return round(max(0.0, self.end_time - self.start_time), 3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probe_duration_opencv(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return round(total / fps, 3) if total > 0 and fps > 0 else 0.0
    finally:
        cap.release()


def _detect_with_ffmpeg(
    video_path: Path,
    ffmpeg_bin: str,
    duration_sec: float = 0.0,
    scene_threshold: float = 0.30,
    min_scene_len_sec: float = 1.5,
    on_progress: Callable[[float, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[SceneBoundary]:
    """Scan scene cuts in seconds using FFmpeg's C-native scene filter (keyframe-only for long videos)."""
    dur = duration_sec if duration_sec > 0 else _probe_duration_opencv(video_path)
    # For videos > 2 minutes, decoding keyframes only (-skip_frame nokey) runs 30-50x faster
    # while still catching real camera/stage cuts at I-frame boundaries.
    use_nokey = dur > 120.0
    vf = (
        f"scale=160:-2,select='gt(scene,{scene_threshold:.2f})',showinfo"
        if use_nokey
        else f"fps=2,scale=160:-2,select='gt(scene,{scene_threshold:.2f})',showinfo"
    )
    raw_cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "info"]
    if use_nokey:
        raw_cmd.extend(["-skip_frame", "nokey"])
    raw_cmd.extend(["-i", str(video_path), "-an", "-vf", vf, "-f", "null", "-"])
    cmd = validate_subprocess_args(raw_cmd)

    if on_progress:
        on_progress(10.0, "Scanning scene cuts (fast FFmpeg engine)...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **subprocess_no_window_kwargs(),
    )
    assert proc.stderr is not None

    cuts: list[float] = [0.0]
    last_cut = 0.0
    last_reported = 10.0
    try:
        for line in proc.stderr:
            if should_cancel and should_cancel():
                proc.terminate()
                raise InterruptedError("Job cancelled by user.")
            m = PTS_TIME_RE.search(line)
            if m:
                t = round(float(m.group(1)), 3)
                if t - last_cut >= min_scene_len_sec:
                    cuts.append(t)
                    last_cut = t
                if on_progress and dur > 0:
                    pct = min(98.0, 10.0 + (t / dur) * 88.0)
                    if pct - last_reported >= 8.0:
                        last_reported = pct
                        on_progress(pct, f"Detecting scenes ({pct:.0f}%)")
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    if proc.returncode not in (0, None):
        raise RuntimeError(f"FFmpeg scene detection exited with code {proc.returncode}")

    final_dur = round(max(dur, cuts[-1]), 3)
    if final_dur > cuts[-1]:
        cuts.append(final_dur)

    scenes = [
        SceneBoundary(index=i, start_time=cuts[i], end_time=cuts[i + 1])
        for i in range(len(cuts) - 1)
    ]
    return scenes or [SceneBoundary(index=0, start_time=0.0, end_time=final_dur)]


def _detect_with_opencv(
    video_path: Path,
    threshold: float = 28.0,
    min_scene_len_sec: float = 1.0,
    sample_fps: float = 1.0,
    on_progress: Callable[[float, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[SceneBoundary]:
    """Fast OpenCV HSV content-cut detector using grab() skipping (zero full-frame waste)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for scene detection: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if total_frames > 0 else 0.0
        step = max(1, int(round(fps / sample_fps)))

        cuts: list[float] = [0.0]
        prev_hsv: np.ndarray | None = None
        last_cut_time = 0.0
        frame_idx = 0
        last_reported = 0.0

        while True:
            if should_cancel and should_cancel():
                raise InterruptedError("Job cancelled by user.")
            if frame_idx % step == 0:
                ret, frame = cap.read()
                if not ret:
                    break
                t = frame_idx / fps
                small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
                if prev_hsv is not None:
                    diff = float(np.mean(np.abs(hsv - prev_hsv)))
                    if diff >= threshold and (t - last_cut_time) >= min_scene_len_sec:
                        cuts.append(round(t, 3))
                        last_cut_time = t
                prev_hsv = hsv
                if on_progress and total_frames > 0:
                    pct = min(99.0, (frame_idx / total_frames) * 100.0)
                    if pct - last_reported >= 8.0:
                        last_reported = pct
                        on_progress(pct, f"Detecting scenes ({pct:.0f}%)")
            else:
                if not cap.grab():
                    break
            frame_idx += 1

        final_duration = round(max(duration, frame_idx / fps), 3)
        if final_duration > cuts[-1]:
            cuts.append(final_duration)

        scenes: list[SceneBoundary] = []
        for i in range(len(cuts) - 1):
            scenes.append(SceneBoundary(index=i, start_time=cuts[i], end_time=cuts[i + 1]))
        return scenes or [SceneBoundary(index=0, start_time=0.0, end_time=final_duration)]
    finally:
        cap.release()


def detect_scenes(
    video_path: str | Path,
    threshold: float = 27.0,
    min_scene_len_sec: float = 1.0,
    on_progress: Callable[[float, str], None] | None = None,
    ffmpeg_bin: str | None = None,
    duration_sec: float = 0.0,
    should_cancel: Callable[[], bool] | None = None,
) -> list[SceneBoundary]:
    """Detect scene cuts quickly via FFmpeg C-native filter (with fast OpenCV grab() fallback)."""
    path = Path(video_path).resolve()
    if ffmpeg_bin:
        try:
            return _detect_with_ffmpeg(
                path,
                ffmpeg_bin=ffmpeg_bin,
                duration_sec=duration_sec,
                min_scene_len_sec=max(1.0, min_scene_len_sec),
                on_progress=on_progress,
                should_cancel=should_cancel,
            )
        except InterruptedError:
            raise
        except Exception:
            pass
    return _detect_with_opencv(
        path,
        threshold=threshold,
        min_scene_len_sec=min_scene_len_sec,
        on_progress=on_progress,
        should_cancel=should_cancel,
    )


def snap_to_scene_boundaries(
    start_time: float,
    end_time: float,
    scenes: list[SceneBoundary],
    tolerance_sec: float = 2.0,
    min_duration: float = 5.0,
) -> tuple[float, float]:
    """Snap clip start/end times to the nearest scene cut within tolerance_sec."""
    if not scenes:
        return round(start_time, 3), round(end_time, 3)

    cut_points = sorted({s.start_time for s in scenes} | {s.end_time for s in scenes})

    def _nearest(val: float) -> float:
        closest = min(cut_points, key=lambda c: abs(c - val))
        return closest if abs(closest - val) <= tolerance_sec else val

    snapped_start = _nearest(start_time)
    snapped_end = _nearest(end_time)
    if snapped_end - snapped_start < min_duration:
        return round(start_time, 3), round(end_time, 3)
    return round(snapped_start, 3), round(snapped_end, 3)
