"""Optional ClipForge MCP server (stdio JSON-RPC 2.0) for external AI agents."""

from __future__ import annotations

import json
import sys
from typing import Any

import httpx


MCP_TOOLS = [
    {
        "name": "trigger_clip_job",
        "description": "Start a ClipForge video-to-shorts job from a local file path or URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_type": {"type": "string", "enum": ["file", "url"]},
                "source_uri": {"type": "string"},
                "caption_preset": {"type": "string", "default": "karaoke"},
                "max_clips": {"type": "integer", "default": 5},
            },
            "required": ["source_type", "source_uri"],
        },
    },
    {
        "name": "list_clips",
        "description": "List generated 9:16 short clips with virality scores and paths.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "restyle_clip_captions",
        "description": "Change caption preset (karaoke, one_word_pop, clean_minimal, bold_boxed) on a clip.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "clip_id": {"type": "string"},
                "caption_preset": {"type": "string"},
            },
            "required": ["clip_id", "caption_preset"],
        },
    },
    {
        "name": "get_hardware_profile",
        "description": "Inspect detected GPU/CPU hardware and selected FFmpeg encoder.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class ClipForgeMCPServer:
    """Lightweight MCP JSON-RPC 2.0 bridge forwarding tool calls to the authenticated local sidecar."""

    def __init__(self, base_url: str, session_token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"X-ClipForge-Token": session_token}

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "clipforge-mcp", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            try:
                data = self._dispatch_tool(str(name), args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(data)}]},
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(exc)},
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "trigger_clip_job":
            r = httpx.post(f"{self.base_url}/api/jobs", headers=self.headers, json=args, timeout=30.0)
            r.raise_for_status()
            return r.json()
        if name == "list_clips":
            r = httpx.get(f"{self.base_url}/api/clips", headers=self.headers, timeout=15.0)
            r.raise_for_status()
            return r.json()
        if name == "restyle_clip_captions":
            cid = args["clip_id"]
            r = httpx.post(
                f"{self.base_url}/api/clips/{cid}/restyle",
                headers=self.headers,
                json={"caption_preset": args["caption_preset"]},
                timeout=120.0,
            )
            r.raise_for_status()
            return r.json()
        if name == "get_hardware_profile":
            r = httpx.get(f"{self.base_url}/api/hardware", headers=self.headers, timeout=15.0)
            r.raise_for_status()
            return r.json()
        raise ValueError(f"Unknown MCP tool: {name}")


def run_stdio(base_url: str, session_token: str) -> None:
    """Serve MCP JSON-RPC requests line-by-line over stdin/stdout."""
    server = ClipForgeMCPServer(base_url, session_token)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = server.handle_request(json.loads(line))
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    import os

    run_stdio(
        os.environ.get("CLIPFORGE_API_URL", "http://127.0.0.1:8765"),
        os.environ.get("CLIPFORGE_SESSION_TOKEN", ""),
    )
