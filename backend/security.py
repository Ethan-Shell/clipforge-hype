"""Session authentication, path traversal protection, and OS keychain helpers."""

from __future__ import annotations

import hmac
import os
import re
import subprocess
from pathlib import Path
from typing import Iterable

from fastapi import Header, HTTPException, Request, status


SERVICE_NAME = "com.clipforge.desktop"
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def verify_session_token(
    request: Request,
    x_clipforge_token: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> str:
    """FastAPI dependency enforcing per-session token auth on all API routes."""
    expected: str = request.app.state.config.session_token
    provided = x_clipforge_token
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing session token.",
        )
    return provided


def safe_resolve_path(candidate: str | Path, allowed_roots: Iterable[Path]) -> Path:
    """Resolve `candidate` and verify it stays strictly inside one of `allowed_roots`.

    Raises ValueError on null bytes, traversal attempts, or paths outside allowed roots.
    """
    raw = str(candidate)
    if "\x00" in raw:
        raise ValueError("Path contains null byte.")

    resolved = Path(raw).expanduser().resolve()
    roots = [Path(r).expanduser().resolve() for r in allowed_roots]
    for root in roots:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue

    raise ValueError(f"Path '{resolved}' is outside permitted directories.")


def sanitize_filename(name: str, fallback: str = "clip") -> str:
    """Return a filesystem-safe filename with no path separators or traversal segments."""
    base = Path(name).name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or fallback


def validate_subprocess_args(args: list[str]) -> list[str]:
    """Validate that subprocess arguments are a non-empty list of clean strings."""
    if not isinstance(args, list) or not args:
        raise ValueError("Subprocess command must be a non-empty argument list.")
    for item in args:
        if not isinstance(item, str) or "\x00" in item:
            raise ValueError("Invalid argument in subprocess command.")
    return args


def subprocess_no_window_kwargs() -> dict[str, int]:
    """Suppress console window popups for child processes on Windows."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


class SecretStore:
    """OS keychain wrapper with explicit status reporting (never stores plaintext in DB)."""

    def __init__(self, service_name: str = SERVICE_NAME) -> None:
        self.service_name = service_name
        try:
            import keyring  # type: ignore

            self._keyring = keyring
        except Exception:
            self._keyring = None

    @property
    def available(self) -> bool:
        return self._keyring is not None

    def set_secret(self, key: str, value: str) -> bool:
        if not self._keyring:
            return False
        self._keyring.set_password(self.service_name, key, value)
        return True

    def get_secret(self, key: str) -> str | None:
        if not self._keyring:
            return None
        try:
            return self._keyring.get_password(self.service_name, key)
        except Exception:
            return None

    def delete_secret(self, key: str) -> bool:
        if not self._keyring:
            return False
        try:
            self._keyring.delete_password(self.service_name, key)
            return True
        except Exception:
            return False
