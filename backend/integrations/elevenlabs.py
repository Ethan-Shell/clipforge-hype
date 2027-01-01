"""ElevenLabs BYOK voice dubbing (30+ languages) with caption re-transcription."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx


SUPPORTED_DUB_LANGUAGES = [
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh",
    "ja", "hu", "ko", "hi", "gu", "ta", "te", "id", "ms", "vi", "th", "sv", "da",
    "fi", "no", "el", "ro", "uk", "bg", "hr", "sk",
]


def submit_elevenlabs_dub(
    video_path: str | Path,
    target_language: str,
    api_key: str | None = None,
    source_language: str = "auto",
) -> dict[str, Any]:
    """Submit a clip to ElevenLabs Dubbing API and return the dubbing_id."""
    key = (api_key or os.environ.get("ELEVENLABS_API_KEY", "")).strip()
    if not key:
        raise ValueError("ElevenLabs API key is required.")
    if target_language not in SUPPORTED_DUB_LANGUAGES:
        raise ValueError(f"Unsupported dubbing language: {target_language}")

    path = Path(video_path).resolve()
    with open(path, "rb") as fh:
        resp = httpx.post(
            "https://api.elevenlabs.io/v1/dubbing",
            headers={"xi-api-key": key},
            data={"target_lang": target_language, "source_lang": source_language},
            files={"file": (path.name, fh, "video/mp4")},
            timeout=120.0,
        )
    resp.raise_for_status()
    return resp.json()


def download_dubbed_audio(
    dubbing_id: str,
    target_language: str,
    output_path: str | Path,
    api_key: str | None = None,
) -> Path:
    """Download completed dubbed media from ElevenLabs for caption re-transcription."""
    key = (api_key or os.environ.get("ELEVENLABS_API_KEY", "")).strip()
    if not key:
        raise ValueError("ElevenLabs API key is required.")
    url = f"https://api.elevenlabs.io/v1/dubbing/{dubbing_id}/audio/{target_language}"
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, headers={"xi-api-key": key}, timeout=120.0) as resp:
        resp.raise_for_status()
        with open(out, "wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    return out
