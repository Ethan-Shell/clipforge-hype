"""Vertical 9:16 reframing engine: Python face tracking + stabilizer -> native FFmpeg render."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2

from backend.pipeline.layout_picker import VALID_LAYOUTS
from backend.security import subprocess_no_window_kwargs, validate_subprocess_args


TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920


@dataclass
class CropBox:
    """Pixel crop rectangle in source video coordinates."""

    x: int
    y: int
    w: int
    h: int


@dataclass
class CropSegment:
    """Time-bounded crop plan for a single reframing segment."""

    start_time: float
    end_time: float
    layout: str
    primary_box: CropBox
    secondary_box: CropBox | None = None


@dataclass
class ReframePlan:
    """Complete Python-analyzed reframing plan consumed by FFmpeg renderer."""

    source_width: int
    source_height: int
    layout: str
    segments: list[CropSegment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CropStabilizer:
    """Dead-zone stabilizer with damped movement and speaker-switch cooldown.

    Prevents camera jitter on small head nods and eliminates ping-ponging between speakers.
    """

    def __init__(
        self,
        initial_x: float = 0.5,
        dead_zone: float = 0.06,
        damping: float = 0.18,
        max_step: float = 0.04,
        switch_threshold: float = 0.22,
        cooldown_sec: float = 1.5,
    ) -> None:
        self.current_x = max(0.0, min(1.0, initial_x))
        self.dead_zone = dead_zone
        self.damping = damping
        self.max_step = max_step
        self.switch_threshold = switch_threshold
        self.cooldown_sec = cooldown_sec
        self._last_switch_time = -999.0

    def update(self, target_x: float | None, timestamp_sec: float) -> float:
        """Return stabilized normalized horizontal center [0.0, 1.0]."""
        if target_x is None:
            return round(self.current_x, 4)

        clamped = max(0.0, min(1.0, float(target_x)))
        delta = clamped - self.current_x

        # 1. Dead-zone: ignore tiny head nods/drift
        if abs(delta) <= self.dead_zone:
            return round(self.current_x, 4)

        # 2. Speaker-switch cooldown: block large jumps during cooldown window
        if abs(delta) >= self.switch_threshold:
            if (timestamp_sec - self._last_switch_time) < self.cooldown_sec:
                return round(self.current_x, 4)
            self._last_switch_time = timestamp_sec

        # 3. Damped velocity-clamped movement
        step = delta * self.damping
        if step > self.max_step:
            step = self.max_step
        elif step < -self.max_step:
            step = -self.max_step

        self.current_x = max(0.0, min(1.0, self.current_x + step))
        return round(self.current_x, 4)


def _clamp_box(x: int, y: int, w: int, h: int, src_w: int, src_h: int) -> CropBox:
    cw = max(16, min(w, src_w))
    ch = max(16, min(h, src_h))
    # Keep even dimensions for yuv420p compatibility
    cw -= cw % 2
    ch -= ch % 2
    cx = max(0, min(x, src_w - cw))
    cy = max(0, min(y, src_h - ch))
    return CropBox(x=cx, y=cy, w=cw, h=ch)


def _detect_primary_face_x(frame: Any, cascade: cv2.CascadeClassifier | None) -> float | None:
    """Detect primary speaker horizontal center [0.0, 1.0] on a fast 480px downscaled frame."""
    if cascade is None:
        return None
    h, w = frame.shape[:2]
    if w > 480:
        scale = 480.0 / float(w)
        small = cv2.resize(frame, (480, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = frame
    sw = small.shape[1]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(24, 24))
    if len(faces) == 0:
        return None
    x, _, fw, _ = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    return (x + fw / 2.0) / float(sw)


def analyze_reframe_plan(
    video_path: str | Path,
    start_time: float,
    end_time: float,
    layout: str = "TRACK",
    sample_fps: float = 2.0,
) -> ReframePlan:
    """Phase 1: Analyze source video in Python and produce crop-coordinate segments JSON."""
    layout_upper = layout.upper()
    if layout_upper not in VALID_LAYOUTS:
        raise ValueError(f"Unsupported layout '{layout}'. Expected one of {VALID_LAYOUTS}.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        duration = max(0.1, end_time - start_time)

        if layout_upper == "STACKED":
            half_w = src_w // 2
            left_box = _clamp_box(0, 0, half_w, src_h, src_w, src_h)
            right_box = _clamp_box(src_w - half_w, 0, half_w, src_h, src_w, src_h)
            return ReframePlan(
                source_width=src_w,
                source_height=src_h,
                layout="STACKED",
                segments=[CropSegment(start_time, end_time, "STACKED", left_box, right_box)],
            )

        if layout_upper == "SCREEN_PRESENTER":
            screen_box = _clamp_box(0, 0, int(src_w * 0.72), src_h, src_w, src_h)
            presenter_box = _clamp_box(int(src_w * 0.68), int(src_h * 0.15), int(src_w * 0.32), int(src_h * 0.7), src_w, src_h)
            return ReframePlan(
                source_width=src_w,
                source_height=src_h,
                layout="SCREEN_PRESENTER",
                segments=[CropSegment(start_time, end_time, "SCREEN_PRESENTER", screen_box, presenter_box)],
            )

        if layout_upper == "FACECAM_INSET":
            main_box = _clamp_box(0, 0, src_w, src_h, src_w, src_h)
            cam_w, cam_h = int(src_w * 0.26), int(src_h * 0.28)
            cam_box = _clamp_box(src_w - cam_w, src_h - cam_h, cam_w, cam_h, src_w, src_h)
            return ReframePlan(
                source_width=src_w,
                source_height=src_h,
                layout="FACECAM_INSET",
                segments=[CropSegment(start_time, end_time, "FACECAM_INSET", main_box, cam_box)],
            )

        if layout_upper in ("WIDE", "BLUR_9_16", "BLANK_9_16", "ORIGINAL", "FILL_9_16", "INSTA_FB_4_5"):
            full_box = _clamp_box(0, 0, src_w, src_h, src_w, src_h)
            return ReframePlan(
                source_width=src_w,
                source_height=src_h,
                layout=layout_upper,
                segments=[CropSegment(start_time, end_time, layout_upper, full_box)],
            )

        # TRACK layout: face tracking + dead-zone stabilizer
        crop_h = src_h
        crop_w = min(src_w, int(round(src_h * (9.0 / 16.0))))
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        cascade_path = Path(haar_dir) / "haarcascade_frontalface_default.xml" if haar_dir else None
        cascade = cv2.CascadeClassifier(str(cascade_path)) if (cascade_path and cascade_path.is_file()) else None
        stabilizer = CropStabilizer(initial_x=0.5)

        effective_fps = min(1.0, max(0.5, sample_fps))
        step_frames = max(1, int(round(fps / effective_fps)))
        start_f = max(0, int(start_time * fps))
        end_f = max(start_f + 1, int(end_time * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        raw_samples: list[tuple[float, int]] = []

        curr_f = start_f
        while curr_f < end_f:
            if (curr_f - start_f) % step_frames == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                t = curr_f / fps
                face_x = _detect_primary_face_x(frame, cascade)
                stable_x = stabilizer.update(face_x, t)
                px = int(round(stable_x * src_w - crop_w / 2.0))
                box = _clamp_box(px, 0, crop_w, crop_h, src_w, src_h)
                raw_samples.append((t, box.x))
            else:
                if not cap.grab():
                    break
            curr_f += 1

        # Merge adjacent samples with identical/near-identical crop X into clean segments
        segments: list[CropSegment] = []
        if not raw_samples:
            box = _clamp_box((src_w - crop_w) // 2, 0, crop_w, crop_h, src_w, src_h)
            segments.append(CropSegment(start_time, end_time, "TRACK", box))
        else:
            seg_start, seg_x = raw_samples[0]
            for sample_t, sample_x in raw_samples[1:]:
                if abs(sample_x - seg_x) >= 12:
                    box = _clamp_box(seg_x, 0, crop_w, crop_h, src_w, src_h)
                    segments.append(CropSegment(round(seg_start, 3), round(sample_t, 3), "TRACK", box))
                    seg_start, seg_x = sample_t, sample_x
            box = _clamp_box(seg_x, 0, crop_w, crop_h, src_w, src_h)
            segments.append(CropSegment(round(seg_start, 3), round(end_time, 3), "TRACK", box))

        return ReframePlan(
            source_width=src_w,
            source_height=src_h,
            layout="TRACK",
            segments=segments,
        )
    finally:
        cap.release()


def _escape_ffmpeg_path(path: Path) -> str:
    """Escape a path for FFmpeg filtergraph arguments (Windows & POSIX safe)."""
    s = str(path).replace("\\", "/")
    return s.replace(":", "\\:").replace("'", "\\'")


def build_reframe_filtergraph(
    plan: ReframePlan,
    ass_path: Path | None = None,
    fonts_dir: Path | None = None,
    mask_bottom_subtitles: bool = False,
) -> str:
    """Construct a native FFmpeg filter_complex graph for any of the 5 layouts to 1080x1920."""
    pre = "[0:v]"
    chains: list[str] = []

    if mask_bottom_subtitles:
        mask_y = int(plan.source_height * 0.86)
        mask_h = max(4, plan.source_height - mask_y)
        chains.append(f"[0:v]drawbox=x=0:y={mask_y}:w=iw:h={mask_h}:color=black@0.85:t=fill[vpre]")
        pre = "[vpre]"

    seg = plan.segments[0]
    b1 = seg.primary_box
    b2 = seg.secondary_box

    if plan.layout == "TRACK":
        if len(plan.segments) == 1:
            chains.append(
                f"{pre}crop={b1.w}:{b1.h}:{b1.x}:{b1.y},scale={TARGET_WIDTH}:{TARGET_HEIGHT}:flags=bilinear[vbase]"
            )
        else:
            # Piecewise constant expression for crop X by timestamp `t` (clip-relative)
            t0 = plan.segments[0].start_time
            expr = str(plan.segments[-1].primary_box.x)
            for s in reversed(plan.segments[:-1]):
                rel_end = max(0.0, s.end_time - t0)
                expr = f"if(lt(t,{rel_end:.3f}),{s.primary_box.x},{expr})"
            chains.append(
                f"{pre}crop=w={b1.w}:h={b1.h}:x='{expr}':y={b1.y},scale={TARGET_WIDTH}:{TARGET_HEIGHT}:flags=bilinear[vbase]"
            )

    elif plan.layout == "STACKED":
        assert b2 is not None
        chains.append(f"{pre}split=2[s1][s2]")
        chains.append(
            f"[s1]crop={b1.w}:{b1.h}:{b1.x}:{b1.y},scale={TARGET_WIDTH}:960:force_original_aspect_ratio=increase,crop={TARGET_WIDTH}:960[top]"
        )
        chains.append(
            f"[s2]crop={b2.w}:{b2.h}:{b2.x}:{b2.y},scale={TARGET_WIDTH}:960:force_original_aspect_ratio=increase,crop={TARGET_WIDTH}:960[bot]"
        )
        chains.append("[top][bot]vstack=inputs=2[vbase]")

    elif plan.layout == "SCREEN_PRESENTER":
        assert b2 is not None
        chains.append(f"{pre}split=2[s1][s2]")
        chains.append(
            f"[s1]crop={b1.w}:{b1.h}:{b1.x}:{b1.y},scale={TARGET_WIDTH}:1120:force_original_aspect_ratio=decrease,"
            f"pad={TARGET_WIDTH}:1120:(ow-iw)/2:(oh-ih)/2:color=black[top]"
        )
        chains.append(
            f"[s2]crop={b2.w}:{b2.h}:{b2.x}:{b2.y},scale={TARGET_WIDTH}:800:force_original_aspect_ratio=increase,crop={TARGET_WIDTH}:800[bot]"
        )
        chains.append("[top][bot]vstack=inputs=2[vbase]")

    elif plan.layout in ("WIDE", "BLUR_9_16"):
        chains.append(f"{pre}split=2[bgsrc][fgsrc]")
        chains.append(
            f"[bgsrc]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},gblur=sigma=28[bg]"
        )
        chains.append(
            f"[fgsrc]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease:flags=bilinear[fg]"
        )
        chains.append("[bg][fg]overlay=(W-w)/2:(H-h)/2[vbase]")

    elif plan.layout == "BLANK_9_16":
        chains.append(
            f"{pre}scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease:flags=bilinear,"
            f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black[vbase]"
        )

    elif plan.layout == "ORIGINAL":
        chains.append(f"{pre}scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=bilinear[vbase]")

    elif plan.layout == "FILL_9_16":
        chains.append(
            f"{pre}scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}[vbase]"
        )

    elif plan.layout == "INSTA_FB_4_5":
        chains.append(
            f"{pre}scale=1080:1350:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop=1080:1350[vbase]"
        )

    elif plan.layout == "FACECAM_INSET":
        assert b2 is not None
        chains.append(f"{pre}split=2[main][cam]")
        chains.append(
            f"[main]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}[bg]"
        )
        chains.append(
            f"[cam]crop={b2.w}:{b2.h}:{b2.x}:{b2.y},scale=380:380:force_original_aspect_ratio=increase,"
            f"crop=380:380,pad=388:388:4:4:color=white[inset]"
        )
        chains.append("[bg][inset]overlay=W-w-36:140[vbase]")

    if ass_path is not None:
        esc_ass = _escape_ffmpeg_path(ass_path.resolve())
        opts = f"filename='{esc_ass}'"
        if fonts_dir and fonts_dir.is_dir():
            opts += f":fontsdir='{_escape_ffmpeg_path(fonts_dir.resolve())}'"
        chains.append(f"[vbase]ass={opts}[vout]")
    else:
        chains.append("[vbase]null[vout]")

    return ";".join(chains)


def render_reframed_clip(
    video_path: str | Path,
    output_path: str | Path,
    plan: ReframePlan,
    ffmpeg_bin: str,
    encoder: str = "libx264",
    ass_path: Path | None = None,
    fonts_dir: Path | None = None,
    mask_bottom_subtitles: bool = False,
) -> Path:
    """Phase 2: Render the analyzed ReframePlan natively in FFmpeg to 1080x1920 MP4."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    start_t = plan.segments[0].start_time
    duration = max(0.1, plan.segments[-1].end_time - start_t)
    filtergraph = build_reframe_filtergraph(
        plan,
        ass_path=ass_path,
        fonts_dir=fonts_dir,
        mask_bottom_subtitles=mask_bottom_subtitles,
    )

    enc_args = ["-c:v", encoder]
    if encoder == "libx264":
        enc_args.extend(["-preset", "veryfast", "-crf", "22"])
    elif encoder == "h264_nvenc":
        enc_args.extend(["-preset", "p4", "-cq", "23"])
    elif encoder == "h264_qsv":
        enc_args.extend(["-preset", "veryfast", "-global_quality", "24"])
    elif encoder == "h264_videotoolbox":
        enc_args.extend(["-b:v", "6M"])

    cmd = validate_subprocess_args(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_t:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(Path(video_path).resolve()),
            "-filter_complex",
            filtergraph,
            "-map",
            "[vout]",
            "-map",
            "0:a?",
            *enc_args,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, check=False, **subprocess_no_window_kwargs())
    if res.returncode != 0 and encoder != "libx264":
        return render_reframed_clip(
            video_path=video_path,
            output_path=output_path,
            plan=plan,
            ffmpeg_bin=ffmpeg_bin,
            encoder="libx264",
            ass_path=ass_path,
            fonts_dir=fonts_dir,
            mask_bottom_subtitles=mask_bottom_subtitles,
        )
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg reframe render failed: {res.stderr.strip()}")
    return out
