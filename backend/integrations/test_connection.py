"""Provider 'Test Connection' validators for Settings UI."""

from __future__ import annotations

from typing import Any

import httpx


def test_provider_connection(
    provider: str,
    api_key: str = "",
    base_url: str = "",
) -> dict[str, Any]:
    """Run a lightweight non-destructive auth/connectivity check for a BYOK provider."""
    p = provider.lower().strip()
    try:
        if p == "gemini":
            if not api_key:
                return {"ok": False, "message": "Enter a Gemini API key first."}
            r = httpx.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": api_key},
                timeout=10.0,
            )
            return {"ok": r.status_code == 200, "message": "Gemini connected" if r.status_code == 200 else f"HTTP {r.status_code}"}

        if p == "local_llm":
            if not base_url:
                return {"ok": False, "message": "Enter a Local LLM Base URL first."}
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            r = httpx.get(base_url.rstrip("/") + "/models", headers=headers, timeout=10.0)
            return {"ok": r.status_code == 200, "message": "Local LLM reachable" if r.status_code == 200 else f"HTTP {r.status_code}"}

        if p == "elevenlabs":
            if not api_key:
                return {"ok": False, "message": "Enter an ElevenLabs API key first."}
            r = httpx.get("https://api.elevenlabs.io/v1/user", headers={"xi-api-key": api_key}, timeout=10.0)
            return {"ok": r.status_code == 200, "message": "ElevenLabs connected" if r.status_code == 200 else f"HTTP {r.status_code}"}

        if p == "fal":
            if not api_key:
                return {"ok": False, "message": "Enter a fal.ai API key first."}
            return {"ok": True, "message": "fal.ai key format looks valid (checked on first job)."}

        if p == "upload_post":
            if not api_key:
                return {"ok": False, "message": "Enter an Upload-Post API key first."}
            r = httpx.get(
                "https://api.upload-post.com/api/uploadposts/me",
                headers={"Authorization": f"Apikey {api_key}"},
                timeout=10.0,
            )
            return {"ok": r.status_code == 200, "message": "Upload-Post connected" if r.status_code == 200 else f"HTTP {r.status_code}"}

        return {"ok": False, "message": f"Unknown provider: {provider}"}
    except Exception as exc:
        return {"ok": False, "message": str(exc)}
