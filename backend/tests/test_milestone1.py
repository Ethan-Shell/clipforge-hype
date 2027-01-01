"""Automated verification tests for ClipForge Milestone 1."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx

from backend.config import load_runtime_config
from backend.db import check_db_health, init_db
from backend.pipeline.hardware import probe_hardware
from backend.security import safe_resolve_path, sanitize_filename, validate_subprocess_args


class TestMilestone1(unittest.TestCase):
    def test_rejects_non_localhost_bind(self) -> None:
        with self.assertRaises(ValueError):
            load_runtime_config(host="0.0.0.0", port=0)

    def test_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "media"
            root.mkdir()
            valid = root / "video.mp4"
            valid.write_bytes(b"ok")
            self.assertEqual(safe_resolve_path(valid, [root]), valid.resolve())

            with self.assertRaises(ValueError):
                safe_resolve_path(root / ".." / "secret.txt", [root])
            with self.assertRaises(ValueError):
                safe_resolve_path("/etc/passwd", [root])
            with self.assertRaises(ValueError):
                safe_resolve_path("bad\x00path", [root])

    def test_sanitize_filename_and_args(self) -> None:
        self.assertEqual(sanitize_filename("../../evil file?.mp4"), "evil_file_.mp4")
        self.assertEqual(validate_subprocess_args(["ffmpeg", "-version"]), ["ffmpeg", "-version"])
        with self.assertRaises(ValueError):
            validate_subprocess_args([])
        with self.assertRaises(ValueError):
            validate_subprocess_args(["ffmpeg", "bad\x00arg"])

    def test_sqlite_schema_init(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "clipforge.db"
            init_db(db_path)
            status = check_db_health(db_path)
            self.assertTrue(status["ok"])
            self.assertEqual(
                set(status["counts"].keys()),
                {"projects", "jobs", "scenes", "clips", "settings"},
            )

    def test_hardware_probe_selects_working_encoder(self) -> None:
        cfg = load_runtime_config()
        hw = probe_hardware(cfg.ffmpeg_bin)
        self.assertGreaterEqual(hw.cpu_cores, 1)
        self.assertGreater(hw.ram_total_gb, 0)
        self.assertIn(hw.selected_encoder, hw.available_encoders)
        self.assertIn("libx264", hw.available_encoders)

    def test_sidecar_spawn_ephemeral_port_and_token_auth(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        token = "test-session-token-998877"
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env["CLIPFORGE_DATA_DIR"] = tmp
            env["CLIPFORGE_SESSION_TOKEN"] = token

            proc = subprocess.Popen(
                [sys.executable, "-m", "backend.main", "--host", "127.0.0.1", "--port", "0"],
                cwd=str(repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                ready_line = proc.stdout.readline().strip()
                ready = json.loads(ready_line)
                self.assertEqual(ready["event"], "ready")
                self.assertEqual(ready["host"], "127.0.0.1")
                port = int(ready["port"])
                self.assertGreater(port, 0)

                base_url = f"http://127.0.0.1:{port}"
                # Wait briefly for uvicorn socket accept
                deadline = time.time() + 5.0
                last_err: Exception | None = None
                while time.time() < deadline:
                    try:
                        unauth = httpx.get(f"{base_url}/api/health", timeout=2.0)
                        break
                    except Exception as exc:
                        last_err = exc
                        time.sleep(0.1)
                else:
                    raise AssertionError(f"Sidecar did not respond in time: {last_err}")

                # 1. Missing token -> 401
                self.assertEqual(unauth.status_code, 401)

                # 2. Wrong token -> 401
                wrong = httpx.get(
                    f"{base_url}/api/health",
                    headers={"X-ClipForge-Token": "wrong"},
                    timeout=2.0,
                )
                self.assertEqual(wrong.status_code, 401)

                # 3. Valid token -> 200 on /api/health
                ok_health = httpx.get(
                    f"{base_url}/api/health",
                    headers={"X-ClipForge-Token": token},
                    timeout=5.0,
                )
                self.assertEqual(ok_health.status_code, 200)
                health_data = ok_health.json()
                self.assertEqual(health_data["status"], "ok")
                self.assertTrue(health_data["database"]["ok"])
                self.assertTrue(health_data["binaries"]["ffmpeg"]["available"])

                # 4. Valid token -> 200 on /api/hardware
                ok_hw = httpx.get(
                    f"{base_url}/api/hardware",
                    headers={"X-ClipForge-Token": token},
                    timeout=5.0,
                )
                self.assertEqual(ok_hw.status_code, 200)
                hw_data = ok_hw.json()
                self.assertEqual(hw_data["selected_encoder"], "libx264")
                self.assertIn("badge_label", hw_data)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
