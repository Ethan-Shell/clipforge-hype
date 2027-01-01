"""Automated unit and end-to-end CLI tests for ClipForge Milestone 2."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from backend.config import load_runtime_config
from backend.pipeline.ingest import probe_media, validate_local_video_path, validate_video_url
from backend.pipeline.moments import detect_moments, parse_and_validate_clips
from backend.pipeline.scenes import SceneBoundary, detect_scenes, snap_to_scene_boundaries
from backend.pipeline.transcribe import TranscriptResult


def _create_multi_scene_sample_video(output_path: Path, ffmpeg_bin: str) -> Path:
    """Generate a real 36-second 16:9 MP4 with 3 distinct visual scenes (cuts at 12s and 24s) + audio."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=640x360:d=12:r=24",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=640x360:d=12:r=24",
        "-f",
        "lavfi",
        "-i",
        "color=c=green:s=640x360:d=12:r=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=36",
        "-filter_complex",
        "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "3:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to synthesize sample video: {res.stderr}")
    return output_path


class TestMilestone2(unittest.TestCase):
    def test_url_and_file_validation(self) -> None:
        self.assertEqual(
            validate_video_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        for bad in ("file:///etc/passwd", "--exec=evil", "ftp://example.com/a.mp4", ""):
            with self.assertRaises(ValueError):
                validate_video_url(bad)

        with tempfile.TemporaryDirectory() as tmp:
            bad_ext = Path(tmp) / "script.sh"
            bad_ext.write_text("echo hi", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_local_video_path(bad_ext)

    def test_moment_json_parsing_repair_and_scene_snap(self) -> None:
        raw_llm = """Here are the top clips:
        ```json
        {
          "clips": [
            {
              "title": "Why 90% of Hooks Fail",
              "hook_text": "Stop doing this in the first 3 seconds",
              "virality_score": 115,
              "reason": "Strong pattern interrupt",
              "start_time": 11.4,
              "end_time": 24.6,
              "suggested_tags": ["#editing", "shorts", "hooks",],
            },
            {
              "title": "Opening Setup",
              "hook_text": "Watch this breakdown",
              "virality_score": 81.6,
              "reason": "Clear premise",
              "start_time": 0.2,
              "end_time": 11.8,
              "suggested_tags": "creator, video"
            }
          ],
        }
        ```"""
        scenes = [
            SceneBoundary(index=0, start_time=0.0, end_time=12.0),
            SceneBoundary(index=1, start_time=12.0, end_time=24.0),
            SceneBoundary(index=2, start_time=24.0, end_time=36.0),
        ]
        clips = parse_and_validate_clips(
            raw_llm, video_duration=36.0, scenes=scenes, min_duration=10.0, max_duration=60.0
        )
        self.assertEqual(len(clips), 2)
        # Sorted by score descending, clamped to 100
        self.assertEqual(clips[0].virality_score, 100)
        # Snapped cleanly to scene boundaries 12.0 -> 24.0
        self.assertEqual(clips[0].start_time, 12.0)
        self.assertEqual(clips[0].end_time, 24.0)
        self.assertEqual(clips[0].suggested_tags, ["editing", "shorts", "hooks"])
        self.assertEqual(clips[1].virality_score, 82)
        self.assertEqual(clips[1].start_time, 0.0)
        self.assertEqual(clips[1].end_time, 12.0)

    def test_silent_video_offline_strict_error(self) -> None:
        empty_tx = TranscriptResult(language="en", duration_sec=30.0, backend_used="silent", segments=[])
        scenes = [SceneBoundary(index=0, start_time=0.0, end_time=30.0)]
        with self.assertRaises(RuntimeError) as ctx:
            detect_moments(
                transcript=empty_tx,
                scenes=scenes,
                video_duration=30.0,
                gemini_api_key="",
                llm_base_url="http://127.0.0.1:11434/v1",
                llm_model="llama3",
                allow_offline_heuristic=False,
            )
        self.assertIn("vision", str(ctx.exception).lower())

    def test_end_to_end_cli_on_sample_video(self) -> None:
        cfg = load_runtime_config()
        assert cfg.ffmpeg_bin is not None
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory() as tmp:
            sample = _create_multi_scene_sample_video(Path(tmp) / "sample.mp4", cfg.ffmpeg_bin)
            out_json = Path(tmp) / "scored_clips.json"

            # Direct probe & scene checks
            meta = probe_media(sample, cfg.ffprobe_bin)
            self.assertEqual(meta.width, 640)
            self.assertEqual(meta.height, 360)
            self.assertAlmostEqual(meta.duration_sec, 36.0, delta=0.5)
            self.assertGreaterEqual(len(meta.audio_tracks), 1)

            scenes = detect_scenes(sample)
            self.assertEqual(len(scenes), 3)
            self.assertAlmostEqual(scenes[0].end_time, 12.0, delta=0.4)
            self.assertAlmostEqual(scenes[1].end_time, 24.0, delta=0.4)

            # End-to-end CLI invocation
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "backend.pipeline.cli",
                    str(sample),
                    "--min-clips",
                    "3",
                    "--min-duration",
                    "10",
                    "--out",
                    str(out_json),
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["media"]["width"], 640)
            self.assertEqual(len(payload["scenes"]), 3)
            clips = payload["moments"]["clips"]
            self.assertGreaterEqual(len(clips), 2)
            for clip in clips:
                for key in (
                    "title",
                    "hook_text",
                    "virality_score",
                    "reason",
                    "start_time",
                    "end_time",
                    "suggested_tags",
                ):
                    self.assertIn(key, clip)
                self.assertGreater(clip["end_time"], clip["start_time"])
                self.assertTrue(0 <= clip["virality_score"] <= 100)


if __name__ == "__main__":
    unittest.main()
