"""fal.ai BYOK AI Shorts / UGC generator from script or product prompt."""

from __future__ import annotations

import os
from typing import Any

import httpx


DEFAULT_FAL_MODEL = "fal-ai/kling-video/v1.6/standard/text-to-video"


def generate_ai_short(
    prompt: str,
    api_key: str | None = None,
    model: str = DEFAULT_FAL_MODEL,
    aspect_ratio: str = "9:16",
    duration: str = "5",
) -> dict[str, Any]:
    """Queue an AI Short / UGC video generation job on fal.ai."""
    key = (api_key or os.environ.get("FAL_API_KEY", "")).strip()
    if not key:
        raise ValueError("fal.ai API key is required.")
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    resp = httpx.post(
        f"https://queue.fal.run/{model}",
        headers={
            "Authorization": f"Key {key}",
            "Content-Type": "application/json",
        },
        json={
            "prompt": prompt.strip(),
            "aspect_ratio": aspect_ratio,
            "duration": duration,
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    return resp.json()
