# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir spec for ClipForge local FastAPI sidecar.

Uses --onedir (COLLECT) rather than --onefile for faster cold-start and fewer
antivirus false positives on Windows/macOS.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parent


def _safe_datas(pkg: str):
    try:
        return collect_data_files(pkg)
    except Exception:
        return []


def _safe_bins(pkg: str):
    try:
        return collect_dynamic_libs(pkg)
    except Exception:
        return []


hidden = (
    collect_submodules("uvicorn")
    + collect_submodules("fastapi")
    + collect_submodules("pydantic")
    + ["backend.main", "backend.jobs", "backend.models_manager"]
)

datas = (
    [(str(ROOT / "assets" / "fonts"), "assets/fonts")]
    + _safe_datas("faster_whisper")
    + _safe_datas("cv2")
    + _safe_datas("certifi")
)

binaries = _safe_bins("ctranslate2") + _safe_bins("onnxruntime")

a = Analysis(
    [str(ROOT / "backend" / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="clipforge-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="clipforge-backend",
)
