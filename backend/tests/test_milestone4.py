"""Automated integration tests for ClipForge Milestone 4 (REST, SSE, Models, BYOK, MCP)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import load_runtime_config
from backend.integrations.youtube_studio import generate_youtube_studio_package
from backend.main import create_app
from backend.mcp_server import ClipForgeMCPServer


def _make_sample_video(path: Path, ffmpeg_bin: str, duration: int = 8) -> Path:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=24:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    return path


class TestMilestone4(unittest.TestCase):
    def test_full_rest_pipeline_clips_models_settings_and_studio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["CLIPFORGE_DATA_DIR"] = tmp
            os.environ["CLIPFORGE_SESSION_TOKEN"] = "m4-test-token"
            cfg = load_runtime_config()
            assert cfg.ffmpeg_bin is not None
            sample = _make_sample_video(Path(tmp) / "input.mp4", cfg.ffmpeg_bin, duration=8)

            app = create_app(cfg)
            headers = {"X-ClipForge-Token": "m4-test-token"}

            with TestClient(app) as client:
                # 1. Models catalog
                models = client.get("/api/models", headers=headers)
                self.assertEqual(models.status_code, 200)
                model_ids = {m["id"] for m in models.json()}
                self.assertIn("whisper-base", model_ids)
                self.assertIn("whisper-large-v3-turbo", model_ids)
                self.assertIn("onnx-yunet-face", model_ids)

                # 2. Settings round-trip + cache clear
                self.assertEqual(
                    client.put(
                        "/api/settings",
                        headers=headers,
                        json={"values": {"default_caption_preset": "one_word_pop"}},
                    ).status_code,
                    200,
                )
                settings = client.get("/api/settings", headers=headers).json()
                self.assertEqual(settings["default_caption_preset"], "one_word_pop")
                self.assertIn("es", settings["supported_dub_languages"])

                # 3. Trigger background job via POST /api/jobs
                job_resp = client.post(
                    "/api/jobs",
                    headers=headers,
                    json={
                        "source_type": "file",
                        "source_uri": str(sample),
                        "min_clips": 1,
                        "max_clips": 2,
                        "min_duration": 5.0,
                        "max_duration": 10.0,
                        "caption_preset": "karaoke",
                        "layout_override": "WIDE",
                    },
                )
                self.assertEqual(job_resp.status_code, 200)
                job_id = job_resp.json()["id"]

                # Wait for background worker thread to complete
                deadline = time.time() + 45.0
                final_job = None
                while time.time() < deadline:
                    j = client.get(f"/api/jobs/{job_id}", headers=headers).json()
                    if j["status"] in ("completed", "failed", "cancelled"):
                        final_job = j
                        break
                    time.sleep(0.25)

                self.assertIsNotNone(final_job)
                assert final_job is not None
                self.assertEqual(final_job["status"], "completed", msg=final_job.get("error_message"))
                self.assertEqual(final_job["progress"], 100.0)

                # 4. Clips gallery, streaming video, export, duplicate, restyle
                clips = client.get("/api/clips", headers=headers).json()
                self.assertGreaterEqual(len(clips), 1)
                clip_id = clips[0]["id"]

                vid = client.get(f"/api/clips/{clip_id}/video?token=m4-test-token")
                self.assertEqual(vid.status_code, 200)
                self.assertGreater(len(vid.content), 1000)

                exp = client.post(f"/api/clips/{clip_id}/export", headers=headers)
                self.assertEqual(exp.status_code, 200)
                self.assertTrue(Path(exp.json()["exported_path"]).is_file())

                dup = client.post(f"/api/clips/{clip_id}/duplicate", headers=headers)
                self.assertEqual(dup.status_code, 200)

                restyle = client.post(
                    f"/api/clips/{clip_id}/restyle",
                    headers=headers,
                    json={"caption_preset": "bold_boxed"},
                )
                self.assertEqual(restyle.status_code, 200)

                # 5. YouTube Studio metadata
                yt = client.post("/api/studio/youtube-metadata", headers=headers)
                self.assertEqual(yt.status_code, 200)
                yt_body = yt.json()
                self.assertEqual(len(yt_body["seo_titles"]), 3)
                self.assertIn("Chapters:", yt_body["description"])

    def test_mcp_server_protocol_handshake_and_tools_list(self) -> None:
        mcp = ClipForgeMCPServer("http://127.0.0.1:9999", "tok")
        init_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "clipforge-mcp")

        tools_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertEqual(
            names,
            {"trigger_clip_job", "list_clips", "restyle_clip_captions", "get_hardware_profile"},
        )

    def test_youtube_studio_helper_formatting(self) -> None:
        pkg = generate_youtube_studio_package(
            "Building Local AI Apps",
            [{"title": "Why Local Wins", "start_time": 65.0, "virality_score": 91, "suggested_tags": ["ai", "dev"]}],
        )
        self.assertIn("01:05 Why Local Wins", pkg["chapters"])
        self.assertIn("#ai", pkg["description"])


if __name__ == "__main__":
    unittest.main()
