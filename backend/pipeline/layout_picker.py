"""Smart layout picker: samples up to 12 frames (1024px) and picks the best 9:16 layout."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from backend.pipeline.moments import DEFAULT_GEMINI_MODEL, extract_json_payload


VALID_LAYOUTS = (
    "TRACK",
    "STACKED",
    "SCREEN_PRESENTER",
    "WIDE",
    "FACECAM_INSET",
    "BLUR_9_16",
    "BLANK_9_16",
    "ORIGINAL",
    "FILL_9_16",
    "INSTA_FB_4_5",
)


def _get_haar_face_cascade() -> cv2.CascadeClassifier | None:
    haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if not haar_dir:
        return None
    cascade_path = Path(haar_dir) / "haarcascade_frontalface_default.xml"
    if cascade_path.is_file():
        clf = cv2.CascadeClassifier(str(cascade_path))
        if not clf.empty():
            return clf
    return None


def sample_clip_frames(
    video_path: str | Path,
    start_time: float = 0.0,
    end_time: float | None = None,
    max_frames: int = 12,
    max_width: int = 1024,
) -> list[tuple[float, np.ndarray]]:
    """Sample up to 12 still frames (scaled to <= 1024px wide) across [start_time, end_time]."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return []
        start_f = max(0, int(start_time * fps))
        end_f = min(total - 1, int(end_time * fps)) if end_time else total - 1
        if end_f <= start_f:
            end_f = min(total - 1, start_f + 1)

        count = min(max_frames, max(1, end_f - start_f + 1))
        indices = np.linspace(start_f, end_f, num=count, dtype=int).tolist()
        frames: list[tuple[float, np.ndarray]] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if w > max_width:
                scale = max_width / float(w)
                frame = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
            frames.append((round(idx / fps, 3), frame))
        return frames
    finally:
        cap.release()


def _pick_layout_gemini(
    frames: list[tuple[float, np.ndarray]],
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts: list[dict[str, Any]] = [
        {
            "text": (
                "Choose the single best vertical 9:16 reframing layout for these video frames from: "
                "TRACK (single speaker), STACKED (two speakers side-by-side), "
                "SCREEN_PRESENTER (screen/slides + presenter), WIDE (cinematic/landscape/no speaker), "
                "FACECAM_INSET (gameplay/stream with corner webcam). "
                'Return strict JSON: {"layout": "<ONE_OF_5>", "confidence": 0.0-1.0, "reason": "<short>"}'
            )
        }
    ]
    for ts, frame in frames[:12]:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            parts.append({"text": f"t={ts:.2f}s"})
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(buf.tobytes()).decode("ascii"),
                    }
                }
            )

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    resp = httpx.post(url, params={"key": api_key}, json=payload, timeout=60.0)
    resp.raise_for_status()
    raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    parsed = extract_json_payload(raw)
    layout = str(parsed.get("layout", "TRACK")).upper()
    if layout not in VALID_LAYOUTS:
        layout = "TRACK"
    return {
        "layout": layout,
        "confidence": float(parsed.get("confidence", 0.8)),
        "reason": str(parsed.get("reason", "Selected by Gemini vision")),
        "source": f"gemini:{model}",
    }


def _pick_layout_local_heuristic(frames: list[tuple[float, np.ndarray]]) -> dict[str, Any]:
    """Local OpenCV heuristic when no Gemini vision key is configured."""
    if not frames:
        return {"layout": "WIDE", "confidence": 0.5, "reason": "No frames sampled", "source": "local-heuristic"}

    cascade = _get_haar_face_cascade()
    face_counts: list[int] = []
    two_speaker_hits = 0
    corner_face_hits = 0
    high_ui_edge_hits = 0

    for _, frame in frames:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        edge_density = float(np.mean(edges > 0))
        if edge_density > 0.10:
            high_ui_edge_hits += 1

        faces: list[tuple[int, int, int, int]] = []
        if cascade is not None:
            detected = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
            faces = [(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in detected]

        face_counts.append(len(faces))
        if len(faces) >= 2:
            xs = sorted(x + fw / 2.0 for (x, _, fw, _) in faces)
            if (xs[-1] - xs[0]) > w * 0.30:
                two_speaker_hits += 1
        elif len(faces) == 1:
            x, y, fw, fh = faces[0]
            cx, cy = (x + fw / 2.0) / w, (y + fh / 2.0) / h
            area_ratio = (fw * fh) / float(w * h)
            in_corner = (cx < 0.28 or cx > 0.72) and (cy < 0.35 or cy > 0.65)
            if in_corner and area_ratio < 0.08:
                corner_face_hits += 1

    n = len(frames)
    if two_speaker_hits >= max(1, n // 3):
        return {
            "layout": "STACKED",
            "confidence": 0.78,
            "reason": "Detected two horizontally separated speakers across sampled frames.",
            "source": "local-heuristic",
        }
    if corner_face_hits >= max(1, n // 3):
        layout = "FACECAM_INSET" if high_ui_edge_hits >= n // 2 else "SCREEN_PRESENTER"
        return {
            "layout": layout,
            "confidence": 0.72,
            "reason": "Detected small corner presenter face alongside screen/gameplay content.",
            "source": "local-heuristic",
        }
    if sum(1 for c in face_counts if c >= 1) >= max(1, n // 3):
        return {
            "layout": "TRACK",
            "confidence": 0.8,
            "reason": "Detected single primary speaker across sampled frames.",
            "source": "local-heuristic",
        }
    return {
        "layout": "WIDE",
        "confidence": 0.65,
        "reason": "No prominent speaker faces detected; using blurred wide backdrop.",
        "source": "local-heuristic",
    }


def pick_layout(
    video_path: str | Path,
    start_time: float = 0.0,
    end_time: float | None = None,
    gemini_api_key: str | None = None,
    gemini_model: str | None = None,
    use_vision_api: bool = False,
) -> dict[str, Any]:
    """Sample 4 lightweight frames (512px) and pick the optimal 9:16 layout quickly."""
    frames = sample_clip_frames(video_path, start_time=start_time, end_time=end_time, max_frames=4, max_width=512)
    if use_vision_api:
        key = gemini_api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if key and frames:
            try:
                return _pick_layout_gemini(frames, key, gemini_model or DEFAULT_GEMINI_MODEL)
            except Exception:
                pass
    return _pick_layout_local_heuristic(frames)
