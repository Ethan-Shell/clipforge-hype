"""Video ingest service: local file validation, yt-dlp download, and ffprobe metadata."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from backend.config import RuntimeConfig
from backend.security import sanitize_filename, subprocess_no_window_kwargs, validate_subprocess_args


ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
PROGRESS_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")


@dataclass
class AudioTrack:
    index: int
    codec: str
    language: str | None = None
    channels: int = 2
    sample_rate: int = 48000


@dataclass
class SubtitleTrack:
    index: int
    codec: str
    language: str | None = None


@dataclass
class MediaMetadata:
    """Probed media properties returned by ffprobe."""

    video_path: str
    duration_sec: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_tracks: list[AudioTrack] = field(default_factory=list)
    subtitle_tracks: list[SubtitleTrack] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_video_url(url: str) -> str:
    """Validate that a user-supplied URL uses http(s) and cannot be parsed as a CLI flag."""
    cleaned = url.strip()
    if not cleaned or cleaned.startswith("-"):
        raise ValueError("Invalid video URL.")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Only http:// and https:// URLs are supported.")
    return cleaned


def validate_local_video_path(file_path: str | Path) -> Path:
    """Verify a local video file exists and has a supported video extension."""
    raw = str(file_path)
    if "\x00" in raw:
        raise ValueError("File path contains null byte.")
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{path.suffix}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}"
        )
    return path


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d != 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 30.0


def probe_media(video_path: str | Path, ffprobe_bin: str | None) -> MediaMetadata:
    """Probe resolution, FPS, duration, audio tracks, and subtitle streams via ffprobe."""
    if not ffprobe_bin:
        raise RuntimeError("ffprobe binary is not available.")
    resolved = validate_local_video_path(video_path)

    cmd = validate_subprocess_args(
        [
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(resolved),
        ]
    )
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, check=False, **subprocess_no_window_kwargs())
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {res.stderr.strip() or 'unknown error'}")

    payload = json.loads(res.stdout or "{}")
    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    width = 0
    height = 0
    fps = 30.0
    video_codec = "unknown"
    audio_tracks: list[AudioTrack] = []
    subtitle_tracks: list[SubtitleTrack] = []

    for stream in streams:
        stype = stream.get("codec_type")
        tags = stream.get("tags") or {}
        lang = tags.get("language")
        if stype == "video" and width == 0:
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            video_codec = str(stream.get("codec_name") or "unknown")
            fps = _parse_fps(stream.get("avg_frame_rate") or stream.get("r_frame_rate"))
        elif stype == "audio":
            audio_tracks.append(
                AudioTrack(
                    index=int(stream.get("index", 0)),
                    codec=str(stream.get("codec_name") or "unknown"),
                    language=lang,
                    channels=int(stream.get("channels") or 2),
                    sample_rate=int(stream.get("sample_rate") or 48000),
                )
            )
        elif stype == "subtitle":
            subtitle_tracks.append(
                SubtitleTrack(
                    index=int(stream.get("index", 0)),
                    codec=str(stream.get("codec_name") or "unknown"),
                    language=lang,
                )
            )

    duration_raw = fmt.get("duration")
    duration_sec = round(float(duration_raw), 3) if duration_raw else 0.0
    if width <= 0 or height <= 0:
        raise RuntimeError("No valid video stream found in file.")

    return MediaMetadata(
        video_path=str(resolved),
        duration_sec=duration_sec,
        width=width,
        height=height,
        fps=fps,
        video_codec=video_codec,
        audio_tracks=audio_tracks,
        subtitle_tracks=subtitle_tracks,
    )


def ingest_local_file(
    source_path: str | Path,
    config: RuntimeConfig,
    project_id: str | None = None,
    copy_to_media: bool = False,
) -> MediaMetadata:
    """Validate and probe a local video file, optionally copying it into app-data/media."""
    src = validate_local_video_path(source_path)
    target = src
    if copy_to_media:
        pid = project_id or uuid.uuid4().hex[:12]
        dest_dir = config.media_dir / pid
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / sanitize_filename(src.name, fallback="source.mp4")
        if src != target.resolve():
            shutil.copy2(src, target)
    return probe_media(target, config.ffprobe_bin)


def ingest_url(
    url: str,
    config: RuntimeConfig,
    project_id: str | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> MediaMetadata:
    """Download a video from YouTube, Twitch, Kick, TikTok, or direct link via yt-dlp."""
    if not config.ytdlp_bin:
        raise RuntimeError("yt-dlp binary is not available. Bundle or install yt-dlp first.")

    safe_url = validate_video_url(url)
    pid = project_id or uuid.uuid4().hex[:12]
    dest_dir = config.media_dir / pid
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(dest_dir / "source.%(ext)s")

    raw_cmd = [
        config.ytdlp_bin,
        "--no-playlist",
        "--newline",
        "-f",
        "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080]+ba/b",
        "--merge-output-format",
        "mp4",
        "-o",
        out_template,
    ]
    if config.ffmpeg_bin:
        ffmpeg_path = Path(config.ffmpeg_bin)
        ffmpeg_loc = (
            str(ffmpeg_path.parent)
            if ffmpeg_path.name.lower() in ("ffmpeg", "ffmpeg.exe")
            else str(ffmpeg_path)
        )
        raw_cmd.extend(["--ffmpeg-location", ffmpeg_loc])
    raw_cmd.extend(["--", safe_url])
    cmd = validate_subprocess_args(raw_cmd)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        **subprocess_no_window_kwargs(),
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for line in proc.stdout:
        lines.append(line.strip())
        if on_progress:
            match = PROGRESS_RE.search(line)
            if match:
                on_progress(float(match.group(1)), f"Downloading video ({match.group(1)}%)")
    ret = proc.wait()
    if ret != 0:
        tail = "\n".join(lines[-5:])
        raise RuntimeError(f"yt-dlp failed with exit code {ret}: {tail}")

    downloaded = sorted(
        (p for p in dest_dir.iterdir() if p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not downloaded:
        raise RuntimeError("yt-dlp finished but no supported video file was produced.")

    return probe_media(downloaded[0], config.ffprobe_bin)


def update_ytdlp(ytdlp_bin: str | None) -> dict[str, Any]:
    """Run yt-dlp's built-in self-updater (-U) for the in-app one-click updater."""
    if not ytdlp_bin:
        return {"ok": False, "message": "yt-dlp binary not found."}
    cmd = validate_subprocess_args([ytdlp_bin, "-U"])
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, check=False, **subprocess_no_window_kwargs())
    output = (res.stdout + "\n" + res.stderr).strip()
    return {"ok": res.returncode == 0, "message": output or "yt-dlp update check complete."}
