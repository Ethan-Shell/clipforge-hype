"""Upload-Post BYOK social publishing (TikTok, Instagram Reels, YouTube Shorts) & local export."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import httpx

from backend.security import sanitize_filename


ALLOWED_PLATFORMS = {"tiktok", "instagram", "youtube"}


def export_clip_locally(clip_path: str | Path, exports_dir: Path, title: str) -> Path:
    """Copy a rendered clip into the user's exports directory with a clean filename."""
    src = Path(clip_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Clip video not found: {src}")
    exports_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(title, fallback="clip") + ".mp4"
    dest = exports_dir / safe_name
    shutil.copy2(src, dest)
    return dest


def publish_via_upload_post(
    clip_path: str | Path,
    title: str,
    platforms: list[str],
    api_key: str | None = None,
    profile_username: str = "default",
) -> dict[str, Any]:
    """Publish a vertical clip to TikTok, Instagram Reels, and/or YouTube Shorts via Upload-Post."""
    key = (api_key or os.environ.get("UPLOAD_POST_API_KEY", "")).strip()
    if not key:
        raise ValueError("Upload-Post API key is required.")
    valid = [p.lower() for p in platforms if p.lower() in ALLOWED_PLATFORMS]
    if not valid:
        raise ValueError(f"Select at least one valid platform from {sorted(ALLOWED_PLATFORMS)}.")

    path = Path(clip_path).resolve()
    with open(path, "rb") as fh:
        resp = httpx.post(
            "https://api.upload-post.com/api/upload",
            headers={"Authorization": f"Apikey {key}"},
            data={
                "user": profile_username,
                "title": title[:150],
                "platform[]": valid,
            },
            files={"video": (path.name, fh, "video/mp4")},
            timeout=120.0,
        )
    resp.raise_for_status()
    return resp.json()
