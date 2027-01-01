"""Word-level transcription service using faster-whisper with fast CPU music-safe settings."""

from __future__ import annotations

import gc
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from backend.config import RuntimeConfig
from backend.pipeline.hardware import HardwareProfile
from backend.security import subprocess_no_window_kwargs, validate_subprocess_args


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    confidence: float = 1.0


@dataclass
class TranscriptSegment:
    id: int
    start: float
    end: float
    text: str
    words: list[WordTimestamp] = field(default_factory=list)


@dataclass
class TranscriptResult:
    language: str
    duration_sec: float
    backend_used: str
    segments: list[TranscriptSegment] = field(default_factory=list)

    @property
    def words(self) -> list[WordTimestamp]:
        return [w for seg in self.segments for w in seg.words]

    @property
    def is_silent(self) -> bool:
        return len(self.words) == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_timestamped_text(self) -> str:
        """Render a compact timestamped transcript string for LLM moment detection."""
        lines: list[str] = []
        for seg in self.segments:
            lines.append(f"[{seg.start:.2f}s - {seg.end:.2f}s] {seg.text.strip()}")
        return "\n".join(lines)


def extract_audio_wav(video_path: Path, wav_path: Path, ffmpeg_bin: str) -> Path:
    """Extract 16kHz mono PCM WAV audio from a video using FFmpeg subprocess."""
    cmd = validate_subprocess_args(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
    )
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
        **subprocess_no_window_kwargs(),
    )
    if res.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {res.stderr.strip()}")
    return wav_path


def _run_faster_whisper(
    audio_path: Path,
    model_size: str,
    device: str,
    compute_type: str,
    models_dir: Path,
    language: str | None,
    on_progress: Callable[[float, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> TranscriptResult:
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from faster_whisper import WhisperModel  # type: ignore

    if on_progress:
        on_progress(5.0, f"Loading Whisper '{model_size}' model (auto-downloads once into app folder)...")

    cpu_threads = max(2, min(8, os.cpu_count() or 4))
    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        download_root=str(models_dir / "whisper"),
    )
    try:
        if on_progress:
            on_progress(12.0, "Transcribing audio track...")

        # beam_size=1 + condition_on_previous_text=False is 3x faster on CPU and prevents
        # Whisper from hanging/looping on repetitive instrumental music segments.
        transcribe_kwargs: dict[str, Any] = {
            "language": language or None,
            "word_timestamps": True,
            "beam_size": 1,
            "best_of": 1,
            "condition_on_previous_text": False,
            "vad_filter": True,
        }
        try:
            segments_iter, info = model.transcribe(str(audio_path), **transcribe_kwargs)
        except (FileNotFoundError, OSError, RuntimeError):
            transcribe_kwargs["vad_filter"] = False
            segments_iter, info = model.transcribe(str(audio_path), **transcribe_kwargs)

        duration = float(getattr(info, "duration", 0.0) or 0.0)
        detected_lang = str(getattr(info, "language", language or "en"))
        parsed_segments: list[TranscriptSegment] = []
        last_reported_pct = 12.0

        for idx, seg in enumerate(segments_iter):
            if should_cancel and should_cancel():
                raise InterruptedError("Job cancelled by user.")
            words: list[WordTimestamp] = []
            for w in getattr(seg, "words", None) or []:
                token = str(w.word).strip()
                if not token:
                    continue
                words.append(
                    WordTimestamp(
                        word=token,
                        start=round(float(w.start), 3),
                        end=round(float(w.end), 3),
                        confidence=round(float(getattr(w, "probability", 1.0)), 3),
                    )
                )
            parsed_segments.append(
                TranscriptSegment(
                    id=idx,
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=str(seg.text).strip(),
                    words=words,
                )
            )
            if on_progress and duration > 0:
                pct = min(99.0, 12.0 + (float(seg.end) / duration) * 87.0)
                if pct - last_reported_pct >= 4.0:
                    last_reported_pct = pct
                    on_progress(pct, f"Transcribing ({pct:.0f}%)")

        return TranscriptResult(
            language=detected_lang,
            duration_sec=round(duration, 3),
            backend_used=f"faster-whisper:{device}:{compute_type}",
            segments=parsed_segments,
        )
    finally:
        del model
        gc.collect()


def transcribe_video(
    video_path: str | Path,
    config: RuntimeConfig,
    hardware: HardwareProfile,
    model_size: str | None = None,
    language: str | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    allow_silent_fallback: bool = True,
    should_cancel: Callable[[], bool] | None = None,
) -> TranscriptResult:
    """Transcribe a video into word-level timestamps with automatic CUDA -> CPU retry."""
    if not config.ffmpeg_bin:
        raise RuntimeError("ffmpeg binary is required for audio extraction.")

    chosen_model = model_size or hardware.recommended_whisper_model
    src = Path(video_path).resolve()

    with tempfile.TemporaryDirectory(prefix="clipforge_asr_") as tmp:
        wav_path = Path(tmp) / "audio.wav"
        if on_progress:
            on_progress(2.0, "Extracting audio track...")
        try:
            extract_audio_wav(src, wav_path, config.ffmpeg_bin)
        except RuntimeError:
            if allow_silent_fallback:
                return TranscriptResult(
                    language=language or "unknown",
                    duration_sec=0.0,
                    backend_used="silent-no-audio",
                    segments=[],
                )
            raise

        try:
            return _run_faster_whisper(
                audio_path=wav_path,
                model_size=chosen_model,
                device=hardware.whisper_device if hardware.whisper_device in ("cuda", "cpu") else "cpu",
                compute_type=hardware.whisper_compute_type,
                models_dir=config.models_dir,
                language=language,
                on_progress=on_progress,
                should_cancel=should_cancel,
            )
        except ImportError:
            if not allow_silent_fallback:
                raise RuntimeError(
                    "faster-whisper is not installed. Install backend requirements or download models."
                )
            return TranscriptResult(
                language=language or "en",
                duration_sec=0.0,
                backend_used="unavailable-fallback",
                segments=[],
            )
        except InterruptedError:
            raise
        except Exception as exc:
            if hardware.whisper_device == "cuda":
                if on_progress:
                    on_progress(5.0, f"CUDA transcription failed ({exc}); retrying on CPU int8")
                return _run_faster_whisper(
                    audio_path=wav_path,
                    model_size=chosen_model,
                    device="cpu",
                    compute_type="int8",
                    models_dir=config.models_dir,
                    language=language,
                    on_progress=on_progress,
                    should_cancel=should_cancel,
                )
            raise
