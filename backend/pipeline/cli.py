"""End-to-end Milestone 2 CLI runner: ingest -> scenes -> transcribe -> moments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from backend.config import load_runtime_config
from backend.pipeline.hardware import probe_hardware
from backend.pipeline.ingest import ingest_local_file, ingest_url
from backend.pipeline.moments import detect_moments
from backend.pipeline.scenes import detect_scenes
from backend.pipeline.transcribe import transcribe_video


def run_milestone2_pipeline(
    source: str,
    is_url: bool = False,
    min_clips: int = 3,
    max_clips: int = 8,
    min_duration: float = 10.0,
    max_duration: float = 60.0,
    model_size: str | None = None,
) -> dict:
    """Execute Ingest -> Scenes -> Transcribe -> Moments and return structured JSON."""
    cfg = load_runtime_config()
    hw = probe_hardware(cfg.ffmpeg_bin)

    meta = ingest_url(source, cfg) if is_url else ingest_local_file(source, cfg)
    scenes = detect_scenes(meta.video_path)
    transcript = transcribe_video(meta.video_path, cfg, hw, model_size=model_size)
    moments = detect_moments(
        transcript=transcript,
        scenes=scenes,
        video_duration=meta.duration_sec,
        video_path=meta.video_path,
        min_clips=min_clips,
        max_clips=max_clips,
        min_duration=min_duration,
        max_duration=max_duration,
    )

    return {
        "hardware": hw.to_dict(),
        "media": meta.to_dict(),
        "scenes": [s.to_dict() for s in scenes],
        "transcript": {
            "language": transcript.language,
            "backend_used": transcript.backend_used,
            "word_count": len(transcript.words),
            "is_silent": transcript.is_silent,
        },
        "moments": moments,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ClipForge Milestone 2 Pipeline CLI")
    parser.add_argument("source", help="Path to local video file or http(s) URL")
    parser.add_argument("--url", action="store_true", help="Treat source as a remote URL via yt-dlp")
    parser.add_argument("--min-clips", type=int, default=3)
    parser.add_argument("--max-clips", type=int, default=8)
    parser.add_argument("--min-duration", type=float, default=10.0)
    parser.add_argument("--max-duration", type=float, default=60.0)
    parser.add_argument("--model", default=None, help="Whisper model size override")
    parser.add_argument("--out", default=None, help="Optional path to write JSON output")
    args = parser.parse_args(argv)

    result = run_milestone2_pipeline(
        source=args.source,
        is_url=args.url,
        min_clips=args.min_clips,
        max_clips=args.max_clips,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        model_size=args.model,
    )
    rendered = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered + "\n")


if __name__ == "__main__":
    main()
