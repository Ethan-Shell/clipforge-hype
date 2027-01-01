"""Regression tests for Windows/PyInstaller runtime edge cases across the pipeline."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from backend.config import REPO_ROOT, RuntimeConfig, get_bundle_root
from backend.pipeline.ingest import MediaMetadata, ingest_url
from backend.pipeline.reframe import CropBox, CropSegment, ReframePlan, _escape_ffmpeg_path, render_reframed_clip


class TestWindowsRuntimeFixes(unittest.TestCase):
    def test_ingest_url_places_ffmpeg_location_before_double_dash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = RuntimeConfig(
                host="127.0.0.1",
                port=8765,
                session_token="tok",
                data_dir=base,
                db_path=base / "clipforge.db",
                media_dir=base / "media",
                models_dir=base / "models",
                exports_dir=base / "exports",
                cache_dir=base / "cache",
                ffmpeg_bin=r"C:\Users\AnilA\AppData\Local\ClipForge\ffmpeg.exe",
                ffprobe_bin=r"C:\Users\AnilA\AppData\Local\ClipForge\ffprobe.exe",
                ytdlp_bin=r"C:\Users\AnilA\AppData\Local\ClipForge\yt-dlp.exe",
            )
            captured: dict[str, object] = {}

            def fake_popen(cmd, **kwargs):
                captured["cmd"] = list(cmd)
                captured["kwargs"] = kwargs
                # Create a dummy downloaded mp4 so ingest_url proceeds to probe_media
                out_dir = cfg.media_dir / "proj1"
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "source.mp4").write_bytes(b"fake")
                proc = MagicMock()
                proc.stdout = io.StringIO("[download] 100.0% of 1.00MiB\n")
                proc.wait.return_value = 0
                return proc

            fake_meta = MediaMetadata(
                video_path=str(cfg.media_dir / "proj1" / "source.mp4"),
                duration_sec=10.0,
                width=1920,
                height=1080,
                fps=30.0,
                video_codec="h264",
            )

            with (
                patch("backend.pipeline.ingest.subprocess.Popen", side_effect=fake_popen),
                patch("backend.pipeline.ingest.probe_media", return_value=fake_meta),
            ):
                res = ingest_url("https://youtu.be/zDYTE2CxvoE", cfg, project_id="proj1")

            self.assertEqual(res.width, 1920)
            cmd = captured["cmd"]
            assert isinstance(cmd, list)
            self.assertIn("--ffmpeg-location", cmd)
            self.assertIn("--", cmd)
            ff_idx = cmd.index("--ffmpeg-location")
            dd_idx = cmd.index("--")
            url_idx = cmd.index("https://youtu.be/zDYTE2CxvoE")
            self.assertLess(ff_idx, dd_idx)
            self.assertEqual(url_idx, dd_idx + 1)
            self.assertEqual(captured["kwargs"]["encoding"], "utf-8")
            self.assertEqual(captured["kwargs"]["errors"], "replace")

    def test_escape_ffmpeg_path_windows_drive_letter(self) -> None:
        win_path = Path(r"C:\Users\AnilA\AppData\Local\ClipForge\media\abc\clip.ass")
        escaped = _escape_ffmpeg_path(win_path)
        self.assertNotIn("\\U", escaped)
        self.assertIn("C\\:/", escaped)

    def test_get_bundle_root_frozen_vs_dev(self) -> None:
        self.assertEqual(get_bundle_root(), REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "_MEIPASS", tmp, create=True),
            ):
                self.assertEqual(get_bundle_root(), Path(tmp).resolve())

    def test_render_reframed_clip_falls_back_to_libx264(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "in.mp4"
            src.write_bytes(b"0")
            out = base / "out.mp4"
            plan = ReframePlan(
                source_width=1920,
                source_height=1080,
                layout="TRACK",
                segments=[CropSegment(0.0, 5.0, "TRACK", CropBox(0, 0, 608, 1080))],
            )
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                res = MagicMock()
                if "h264_qsv" in cmd:
                    res.returncode = 1
                    res.stderr = "QSV init failed"
                else:
                    res.returncode = 0
                    res.stderr = ""
                return res

            with patch("backend.pipeline.reframe.subprocess.run", side_effect=fake_run):
                render_reframed_clip(src, out, plan, ffmpeg_bin="ffmpeg", encoder="h264_qsv")

            self.assertEqual(len(calls), 2)
            self.assertIn("h264_qsv", calls[0])
            self.assertIn("libx264", calls[1])


    def test_audio_hype_peaks_detects_drop_spike(self) -> None:
        import numpy as np
        from backend.pipeline.moments import detect_audio_hype_peaks

        sr = 8000
        # 20 seconds: quiet build-up then loud beat drop at t=10..13s
        t = np.linspace(0, 20, sr * 20, endpoint=False)
        sig = 0.05 * np.sin(2 * np.pi * 220 * t)
        sig[sr * 10 : sr * 13] = 0.90 * np.sin(2 * np.pi * 110 * t[sr * 10 : sr * 13])
        pcm = (sig * 32767).astype(np.int16).tobytes()

        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp) / "event.mp4"
            vid.write_bytes(b"0")
            fake_res = MagicMock()
            fake_res.returncode = 0
            fake_res.stdout = pcm
            with patch("backend.pipeline.moments.subprocess.run", return_value=fake_res):
                peaks = detect_audio_hype_peaks(vid, ffmpeg_bin="ffmpeg", window_sec=1.0, top_k=3)

        self.assertGreaterEqual(len(peaks), 1)
        self.assertTrue(9.0 <= peaks[0]["time"] <= 13.0, f"Unexpected top peak: {peaks[0]}")


    def test_five_frame_ratio_modes_build_clean_filtergraphs(self) -> None:
        from backend.pipeline.reframe import build_reframe_filtergraph

        modes = ["BLUR_9_16", "BLANK_9_16", "ORIGINAL", "FILL_9_16", "INSTA_FB_4_5"]
        for mode in modes:
            plan = ReframePlan(
                source_width=1920,
                source_height=1080,
                layout=mode,
                segments=[CropSegment(0.0, 10.0, mode, CropBox(0, 0, 1920, 1080))],
            )
            fg = build_reframe_filtergraph(plan, ass_path=None, fonts_dir=None, mask_bottom_subtitles=False)
            self.assertNotIn("ass=", fg)
            self.assertIn("[vout]", fg)
            if mode == "BLANK_9_16":
                self.assertIn("color=black", fg)
            elif mode == "INSTA_FB_4_5":
                self.assertIn("1080:1350", fg)
            elif mode == "ORIGINAL":
                self.assertIn("trunc(iw/2)*2", fg)
            elif mode == "FILL_9_16":
                self.assertIn("crop=1080:1920", fg)
            elif mode == "BLUR_9_16":
                self.assertIn("gblur=", fg)


if __name__ == "__main__":
    unittest.main()
