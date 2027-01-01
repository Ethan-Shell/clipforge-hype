"""Cross-platform paths, binary resolution, and runtime configuration for ClipForge."""

from __future__ import annotations

import os
import platform
import secrets
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


APP_NAME = "ClipForge"
REPO_ROOT = Path(__file__).resolve().parent.parent


def get_bundle_root() -> Path:
    """Return PyInstaller _MEIPASS bundle root when frozen, otherwise REPO_ROOT."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return REPO_ROOT


def get_app_data_dir() -> Path:
    """Return the OS-appropriate application data directory (created if missing)."""
    override = os.environ.get("CLIPFORGE_DATA_DIR", "").strip()
    if override:
        base = Path(override).expanduser().resolve()
    else:
        system = platform.system()
        if system == "Windows":
            root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            base = root / APP_NAME
        elif system == "Darwin":
            base = Path.home() / "Library" / "Application Support" / APP_NAME
        else:
            xdg = os.environ.get("XDG_DATA_HOME")
            root = Path(xdg) if xdg else Path.home() / ".local" / "share"
            base = root / "clipforge"

    for sub in ("", "media", "models", "exports", "cache", "logs"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def get_tauri_target_triple() -> str:
    """Return the Rust/Tauri target triple suffix for bundled sidecar binaries."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        arch = "x86_64"
    elif machine in ("aarch64", "arm64"):
        arch = "aarch64"
    else:
        arch = machine

    if system == "windows":
        return f"{arch}-pc-windows-msvc"
    if system == "darwin":
        return f"{arch}-apple-darwin"
    return f"{arch}-unknown-linux-gnu"


def resolve_binary(name: str) -> str | None:
    """Resolve a bundled native binary (ffmpeg, ffprobe, yt-dlp) with safe PATH fallback.

    Search order:
    1. Explicit environment override (e.g. CLIPFORGE_FFMPEG_BIN)
    2. Bundled directory next to frozen sidecar executable
    3. Repository src-tauri/binaries/ with Tauri target-triple suffix or plain name
    4. System PATH via shutil.which
    """
    env_key = f"CLIPFORGE_{name.upper().replace('-', '_')}_BIN"
    env_val = os.environ.get(env_key, "").strip()
    if env_val and Path(env_val).is_file():
        return str(Path(env_val).resolve())

    ext = ".exe" if platform.system() == "Windows" else ""
    triple = get_tauri_target_triple()
    candidates: list[Path] = []

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend([
            exe_dir / f"{name}-{triple}{ext}",
            exe_dir / f"{name}{ext}",
        ])

    bundled_dir = REPO_ROOT / "src-tauri" / "binaries"
    candidates.extend([
        bundled_dir / f"{name}-{triple}{ext}",
        bundled_dir / f"{name}{ext}",
    ])

    for path in candidates:
        if path.is_file():
            return str(path.resolve())

    return shutil.which(name)


@dataclass(frozen=True)
class RuntimeConfig:
    """Immutable runtime settings for a single ClipForge sidecar session."""

    host: str
    port: int
    session_token: str
    data_dir: Path
    db_path: Path
    media_dir: Path
    models_dir: Path
    exports_dir: Path
    cache_dir: Path
    ffmpeg_bin: str | None
    ffprobe_bin: str | None
    ytdlp_bin: str | None


def load_runtime_config(host: str = "127.0.0.1", port: int = 0) -> RuntimeConfig:
    """Build RuntimeConfig bound strictly to loopback with a per-session auth token."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Refusing to bind sidecar to non-localhost host: {host!r}")

    data_dir = get_app_data_dir()
    token = os.environ.get("CLIPFORGE_SESSION_TOKEN", "").strip()
    if not token:
        token = secrets.token_hex(32)

    return RuntimeConfig(
        host="127.0.0.1",
        port=port,
        session_token=token,
        data_dir=data_dir,
        db_path=data_dir / "clipforge.db",
        media_dir=data_dir / "media",
        models_dir=data_dir / "models",
        exports_dir=data_dir / "exports",
        cache_dir=data_dir / "cache",
        ffmpeg_bin=resolve_binary("ffmpeg"),
        ffprobe_bin=resolve_binary("ffprobe"),
        ytdlp_bin=resolve_binary("yt-dlp"),
    )
