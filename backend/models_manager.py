"""On-demand resumable downloader for faster-whisper and ONNX face detection weights."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    kind: str  # "whisper" | "onnx"
    size_mb: int
    description: str
    url: str
    relative_path: str


MODEL_CATALOG: dict[str, ModelSpec] = {
    "whisper-tiny": ModelSpec(
        id="whisper-tiny",
        name="Whisper Tiny (int8)",
        kind="whisper",
        size_mb=75,
        description="Fastest transcription for low-RAM laptops.",
        url="https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/model.bin",
        relative_path="whisper/tiny/model.bin",
    ),
    "whisper-base": ModelSpec(
        id="whisper-base",
        name="Whisper Base (int8)",
        kind="whisper",
        size_mb=145,
        description="Balanced speed and accuracy for 8 GB RAM CPU systems.",
        url="https://huggingface.co/Systran/faster-whisper-base/resolve/main/model.bin",
        relative_path="whisper/base/model.bin",
    ),
    "whisper-small": ModelSpec(
        id="whisper-small",
        name="Whisper Small",
        kind="whisper",
        size_mb=465,
        description="High accuracy multilingual transcription.",
        url="https://huggingface.co/Systran/faster-whisper-small/resolve/main/model.bin",
        relative_path="whisper/small/model.bin",
    ),
    "whisper-large-v3-turbo": ModelSpec(
        id="whisper-large-v3-turbo",
        name="Whisper Large v3 Turbo",
        kind="whisper",
        size_mb=1550,
        description="Studio-grade accuracy for NVIDIA CUDA and Apple Silicon.",
        url="https://huggingface.co/Systran/faster-whisper-large-v3-turbo/resolve/main/model.bin",
        relative_path="whisper/large-v3-turbo/model.bin",
    ),
    "onnx-yunet-face": ModelSpec(
        id="onnx-yunet-face",
        name="YuNet Face Detector (ONNX MIT)",
        kind="onnx",
        size_mb=1,
        description="Lightweight MIT-licensed ONNX face detector for TRACK/STACKED layouts.",
        url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        relative_path="onnx/face_detection_yunet_2023mar.onnx",
    ),
}


class ModelDownloadManager:
    """Manages resumable HTTP Range model downloads and tracks progress per model."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir.resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._progress: dict[str, dict[str, Any]] = {}

    def list_models(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with self._lock:
            progress_snapshot = dict(self._progress)

        for spec in MODEL_CATALOG.values():
            target = self.models_dir / spec.relative_path
            installed = target.is_file() and target.stat().st_size > 0
            prog = progress_snapshot.get(spec.id, {})
            entry = asdict(spec)
            entry.update(
                {
                    "installed": installed,
                    "local_path": str(target) if installed else None,
                    "status": prog.get("status", "installed" if installed else "not_installed"),
                    "progress": 100.0 if installed else float(prog.get("progress", 0.0)),
                    "downloaded_bytes": target.stat().st_size if installed else int(prog.get("downloaded_bytes", 0)),
                    "error": prog.get("error"),
                }
            )
            items.append(entry)
        return items

    def start_download(self, model_id: str) -> dict[str, Any]:
        if model_id not in MODEL_CATALOG:
            raise KeyError(f"Unknown model id: {model_id}")
        spec = MODEL_CATALOG[model_id]
        target = self.models_dir / spec.relative_path
        if target.is_file() and target.stat().st_size > 0:
            return {"model_id": model_id, "status": "installed", "progress": 100.0}

        with self._lock:
            current = self._progress.get(model_id, {})
            if current.get("status") == "downloading":
                return {"model_id": model_id, "status": "downloading", "progress": current.get("progress", 0.0)}
            self._progress[model_id] = {"status": "downloading", "progress": 0.0, "downloaded_bytes": 0}

        t = threading.Thread(target=self._download_worker, args=(spec,), daemon=True)
        t.start()
        return {"model_id": model_id, "status": "downloading", "progress": 0.0}

    def _download_worker(self, spec: ModelSpec) -> None:
        target = self.models_dir / spec.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")

        try:
            existing = partial.stat().st_size if partial.is_file() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            with httpx.stream("GET", spec.url, headers=headers, follow_redirects=True, timeout=60.0) as resp:
                if resp.status_code == 416:
                    partial.replace(target)
                    with self._lock:
                        self._progress[spec.id] = {"status": "installed", "progress": 100.0}
                    return
                resp.raise_for_status()
                resumed = resp.status_code == 206
                mode = "ab" if resumed else "wb"
                downloaded = existing if resumed else 0
                content_len = int(resp.headers.get("content-length") or 0)
                total = (downloaded + content_len) if resumed else content_len

                with open(partial, mode) as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        downloaded += len(chunk)
                        pct = (downloaded / total * 100.0) if total > 0 else 0.0
                        with self._lock:
                            self._progress[spec.id] = {
                                "status": "downloading",
                                "progress": round(min(99.9, pct), 1),
                                "downloaded_bytes": downloaded,
                            }

            partial.replace(target)
            with self._lock:
                self._progress[spec.id] = {
                    "status": "installed",
                    "progress": 100.0,
                    "downloaded_bytes": target.stat().st_size,
                }
        except Exception as exc:
            with self._lock:
                self._progress[spec.id] = {
                    "status": "failed",
                    "progress": 0.0,
                    "error": str(exc),
                }

    def delete_model(self, model_id: str) -> bool:
        if model_id not in MODEL_CATALOG:
            raise KeyError(f"Unknown model id: {model_id}")
        target = self.models_dir / MODEL_CATALOG[model_id].relative_path
        removed = False
        for p in (target, target.with_suffix(target.suffix + ".part")):
            if p.is_file():
                p.unlink()
                removed = True
        with self._lock:
            self._progress.pop(model_id, None)
        return removed
