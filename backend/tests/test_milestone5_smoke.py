"""Final Milestone 5 packaging, configuration, and script smoke tests."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

from backend.config import REPO_ROOT


class TestMilestone5PackagingSmoke(unittest.TestCase):
    def test_tauri_config_icons_and_loopback_csp(self) -> None:
        conf_path = REPO_ROOT / "src-tauri" / "tauri.conf.json"
        self.assertTrue(conf_path.is_file())
        conf = json.loads(conf_path.read_text(encoding="utf-8"))
        self.assertEqual(conf["productName"], "ClipForge")
        ext_bins = set(conf["bundle"]["externalBin"])
        self.assertEqual(
            ext_bins,
            {
                "binaries/clipforge-backend",
                "binaries/ffmpeg",
                "binaries/ffprobe",
                "binaries/yt-dlp",
            },
        )
        for icon_rel in conf["bundle"]["icon"]:
            icon_file = REPO_ROOT / "src-tauri" / icon_rel
            self.assertTrue(icon_file.is_file(), msg=f"Missing Tauri icon: {icon_file}")

        csp = conf["app"]["security"]["csp"]
        self.assertIn("http://127.0.0.1:*", csp)
        self.assertNotIn("0.0.0.0", csp)

    def test_build_scripts_and_ci_workflow_present_and_valid(self) -> None:
        sh_script = REPO_ROOT / "scripts" / "build_desktop.sh"
        ps_script = REPO_ROOT / "scripts" / "build_desktop.ps1"
        spec_file = REPO_ROOT / "backend" / "clipforge-backend.spec"
        ci_file = REPO_ROOT / ".github" / "workflows" / "release.yml"
        readme = REPO_ROOT / "README.md"
        vite_env = REPO_ROOT / "src" / "vite-env.d.ts"
        gitignore = REPO_ROOT / ".gitignore"

        for p in (sh_script, ps_script, spec_file, ci_file, readme, vite_env, gitignore):
            self.assertTrue(p.is_file(), msg=f"Missing required file: {p}")

        # Ensure .gitignore does NOT ignore *.spec
        self.assertNotIn("*.spec", gitignore.read_text(encoding="utf-8"))

        # Validate bash syntax of build_desktop.sh
        res = subprocess.run(["bash", "-n", str(sh_script)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)

        # Verify --onedir (COLLECT) is used in PyInstaller spec
        spec_text = spec_file.read_text(encoding="utf-8")
        self.assertIn("COLLECT(", spec_text)
        self.assertIn("exclude_binaries=True", spec_text)

        # Verify all 3 active desktop platforms exist in GitHub Actions release matrix
        ci_text = ci_file.read_text(encoding="utf-8")
        for target in ("windows-x64", "macos-arm64", "linux-x64"):
            self.assertIn(target, ci_text)


if __name__ == "__main__":
    unittest.main()
