"""Automated unit and FFmpeg render tests for ClipForge Milestone 3."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from backend.config import REPO_ROOT, load_runtime_config
from backend.pipeline.captions import (
    CAPTION_PRESETS,
    CaptionStyle,
    generate_ass_subtitles,
    hex_to_ass_color,
    write_ass_file,
)
from backend.pipeline.editor import (
    SceneEditSpec,
    compute_kept_segments,
    recut_clip_by_transcript,
    remap_words_to_cuts,
    rerender_edited_scenes,
)
from backend.pipeline.ingest import probe_media
from backend.pipeline.layout_picker import VALID_LAYOUTS, pick_layout
from backend.pipeline.reframe import (
    CropBox,
    CropStabilizer,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    analyze_reframe_plan,
    render_reframed_clip,
)
from backend.pipeline.transcribe import WordTimestamp


def _make_16x9_test_video(path: Path, ffmpeg_bin: str, duration: int = 6) -> Path:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=1280x720:rate=24:duration={duration}",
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


class TestMilestone3(unittest.TestCase):
    def test_stabilizer_deadzone_damping_and_cooldown(self) -> None:
        stab = CropStabilizer(
            initial_x=0.5,
            dead_zone=0.06,
            damping=0.2,
            max_step=0.04,
            switch_threshold=0.22,
            cooldown_sec=1.5,
        )
        # Small head nod inside dead zone -> no movement
        self.assertEqual(stab.update(0.54, 0.5), 0.5)
        self.assertEqual(stab.update(0.46, 1.0), 0.5)

        # Large speaker switch at t=2.0 -> allowed, damped & velocity-clamped (+0.04 max)
        x1 = stab.update(0.85, 2.0)
        self.assertAlmostEqual(x1, 0.54, places=3)

        # Immediate ping-pong back to left speaker at t=2.5 (inside 1.5s cooldown) -> blocked
        x2 = stab.update(0.15, 2.5)
        self.assertEqual(x2, x1)

        # After cooldown at t=3.8 -> switch allowed and damped
        x3 = stab.update(0.15, 3.8)
        self.assertLess(x3, x2)
        self.assertAlmostEqual(x2 - x3, 0.04, places=3)

    def test_ass_subtitle_generation_all_presets_and_hook(self) -> None:
        self.assertEqual(hex_to_ass_color("#FACC15", 0), "&H0015CCFA")
        words = [
            WordTimestamp("Hello", 0.2, 0.6),
            WordTimestamp("world{test}", 0.6, 1.1),
            WordTimestamp("from", 1.1, 1.4),
            WordTimestamp("ClipForge!", 1.4, 2.0),
        ]
        for preset in CAPTION_PRESETS:
            ass = generate_ass_subtitles(
                words,
                style=CaptionStyle(preset=preset),
                hook_text="WAIT FOR THE END",
                hook_duration_sec=3.5,
            )
            self.assertIn("PlayResX: 1080", ass)
            self.assertIn("PlayResY: 1920", ass)
            self.assertIn("Style: HookBanner", ass)
            self.assertIn("WAIT FOR THE END", ass)
            # Escaped braces
            self.assertIn(r"WORLD\{TEST\}", ass)

    def test_all_five_layouts_render_1080x1920_with_ass_and_mask(self) -> None:
        cfg = load_runtime_config()
        assert cfg.ffmpeg_bin and cfg.ffprobe_bin
        fonts_dir = REPO_ROOT / "assets" / "fonts"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = _make_16x9_test_video(tmp_dir / "source.mp4", cfg.ffmpeg_bin, duration=4)

            picked = pick_layout(src, start_time=0.0, end_time=4.0, gemini_api_key="")
            self.assertIn(picked["layout"], VALID_LAYOUTS)

            ass_file = write_ass_file(
                tmp_dir / "captions.ass",
                words=[
                    WordTimestamp("Watch", 0.1, 0.6),
                    WordTimestamp("this", 0.6, 1.1),
                    WordTimestamp("clip", 1.1, 1.8),
                ],
                style=CaptionStyle(preset="karaoke"),
                hook_text="TOP HOOK",
            )

            for layout in VALID_LAYOUTS:
                plan = analyze_reframe_plan(src, start_time=0.0, end_time=2.0, layout=layout)
                out = tmp_dir / f"out_{layout.lower()}.mp4"
                render_reframed_clip(
                    video_path=src,
                    output_path=out,
                    plan=plan,
                    ffmpeg_bin=cfg.ffmpeg_bin,
                    encoder="libx264",
                    ass_path=ass_file if layout == "TRACK" else None,
                    fonts_dir=fonts_dir if layout == "TRACK" else None,
                    mask_bottom_subtitles=(layout == "TRACK"),
                )
                meta = probe_media(out, cfg.ffprobe_bin)
                if layout == "ORIGINAL":
                    self.assertEqual(meta.width, 1280, msg=f"Layout {layout} width mismatch")
                    self.assertEqual(meta.height, 720, msg=f"Layout {layout} height mismatch")
                elif layout == "INSTA_FB_4_5":
                    self.assertEqual(meta.width, 1080, msg=f"Layout {layout} width mismatch")
                    self.assertEqual(meta.height, 1350, msg=f"Layout {layout} height mismatch")
                else:
                    self.assertEqual(meta.width, TARGET_WIDTH, msg=f"Layout {layout} width mismatch")
                    self.assertEqual(meta.height, TARGET_HEIGHT, msg=f"Layout {layout} height mismatch")

    def test_editor_transcript_recut_and_dirty_scene_rerender(self) -> None:
        cfg = load_runtime_config()
        assert cfg.ffmpeg_bin and cfg.ffprobe_bin

        words = [
            WordTimestamp("Intro", 0.0, 1.5),
            WordTimestamp("filler", 1.5, 3.0),
            WordTimestamp("punchline", 3.0, 6.0),
        ]
        kept = compute_kept_segments(0.0, 6.0, words, deleted_word_indices=[1], pad_sec=0.0)
        self.assertEqual(kept, [(0.0, 1.5), (3.0, 6.0)])
        remapped = remap_words_to_cuts(words, deleted_word_indices=[1], kept_segments=kept)
        self.assertEqual([w.word for w in remapped], ["Intro", "punchline"])
        self.assertAlmostEqual(remapped[1].start, 1.5, places=2)
        self.assertAlmostEqual(remapped[1].end, 4.5, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = _make_16x9_test_video(tmp_dir / "src.mp4", cfg.ffmpeg_bin, duration=6)

            # Transcript recut -> 4.5s output instead of 6.0s
            recut_out = recut_clip_by_transcript(src, tmp_dir / "recut.mp4", kept, cfg.ffmpeg_bin)
            recut_meta = probe_media(recut_out, cfg.ffprobe_bin)
            self.assertAlmostEqual(recut_meta.duration_sec, 4.5, delta=0.4)

            # Scene-by-scene re-render: pass 1 renders both, pass 2 re-renders ONLY scene 1
            scenes = [
                SceneEditSpec(0, 0.0, 2.0, "TRACK", CropBox(0, 0, 404, 720)),
                SceneEditSpec(1, 2.0, 4.0, "TRACK", CropBox(400, 0, 404, 720)),
            ]
            cache = tmp_dir / "scene_cache"
            r1 = rerender_edited_scenes(src, 1280, 720, scenes, [0, 1], cache, tmp_dir / "v1.mp4", cfg.ffmpeg_bin)
            self.assertEqual(r1["rendered_scenes"], [0, 1])
            self.assertEqual(r1["reused_scenes"], [])

            # Edit only scene 1's crop box
            scenes[1] = SceneEditSpec(1, 2.0, 4.0, "TRACK", CropBox(600, 0, 404, 720))
            r2 = rerender_edited_scenes(src, 1280, 720, scenes, [1], cache, tmp_dir / "v2.mp4", cfg.ffmpeg_bin)
            self.assertEqual(r2["rendered_scenes"], [1])
            self.assertEqual(r2["reused_scenes"], [0])
            v2_meta = probe_media(tmp_dir / "v2.mp4", cfg.ffprobe_bin)
            self.assertEqual(v2_meta.width, TARGET_WIDTH)
            self.assertEqual(v2_meta.height, TARGET_HEIGHT)


if __name__ == "__main__":
    unittest.main()
