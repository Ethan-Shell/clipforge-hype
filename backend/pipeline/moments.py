"""Music-event hype moment detection & virality scoring via audio energy peaks + Gemini / free AI."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from backend.pipeline.scenes import SceneBoundary, snap_to_scene_boundaries
from backend.pipeline.transcribe import TranscriptResult
from backend.security import subprocess_no_window_kwargs, validate_subprocess_args


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"


class ScoredClip(BaseModel):
    """Validated structure for a single AI-detected hype clip."""

    title: str = Field(..., min_length=2, max_length=140)
    hook_text: str = Field(default="", max_length=160)
    virality_score: int = Field(..., ge=0, le=100)
    reason: str = Field(default="", max_length=400)
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., gt=0.0)
    suggested_tags: list[str] = Field(default_factory=list)

    @field_validator("virality_score", mode="before")
    @classmethod
    def _clamp_score(cls, v: Any) -> int:
        return max(0, min(100, int(round(float(v)))))

    @field_validator("suggested_tags", mode="before")
    @classmethod
    def _clean_tags(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [t.strip().lstrip("#") for t in v.split(",") if t.strip()][:8]
        if isinstance(v, list):
            return [str(t).strip().lstrip("#") for t in v if str(t).strip()][:8]
        return []


class MomentsResponse(BaseModel):
    clips: list[ScoredClip]


def detect_audio_hype_peaks(
    video_path: str | Path | None,
    ffmpeg_bin: str | None = None,
    window_sec: float = 1.0,
    top_k: int = 12,
    min_separation_sec: float = 12.0,
) -> list[dict[str, float]]:
    """Detect music-event hype peaks (beat drops, bass drops, crowd roars) via audio RMS + surge."""
    if not video_path or not ffmpeg_bin:
        return []
    src = Path(video_path)
    if not src.is_file():
        return []

    sample_rate = 8000
    cmd = validate_subprocess_args(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src.resolve()),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            timeout=120,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        if res.returncode != 0 or not res.stdout:
            return []
        samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return []

    win_samples = max(1, int(sample_rate * window_sec))
    num_windows = len(samples) // win_samples
    if num_windows < 2:
        return []

    trimmed = samples[: num_windows * win_samples].reshape(num_windows, win_samples)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)

    # Combine absolute loudness with local energy surge (detects build-up -> beat drop)
    kernel = min(15, max(3, num_windows // 8))
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    padded = np.pad(rms, (pad, pad), mode="edge")
    local_avg = np.convolve(padded, np.ones(kernel, dtype=np.float32) / kernel, mode="valid")[:num_windows]
    surge = np.maximum(0.0, rms - local_avg)

    rms_norm = rms / (float(np.max(rms)) + 1e-9)
    surge_norm = surge / (float(np.max(surge)) + 1e-9)
    hype_score = 0.60 * rms_norm + 0.40 * surge_norm

    order = np.argsort(hype_score)[::-1]
    peaks: list[dict[str, float]] = []
    for idx in order:
        t = round(float(idx) * window_sec, 2)
        if any(abs(t - p["time"]) < min_separation_sec for p in peaks):
            continue
        peaks.append(
            {
                "time": t,
                "energy": round(float(rms_norm[idx]), 3),
                "surge": round(float(surge_norm[idx]), 3),
                "hype": round(float(hype_score[idx]), 3),
            }
        )
        if len(peaks) >= top_k:
            break

    peaks.sort(key=lambda p: p["hype"], reverse=True)
    return peaks

def detect_heatmap_hype_peaks(
    heatmap: list[dict[str, float]],
    video_duration: float,
    max_clips: int = 8,
    min_duration: float = 15.0,
    max_duration: float = 60.0,
    min_separation_sec: float = 60.0,
) -> list[dict[str, Any]]:
    """Rank top hype moments directly from YouTube's Most Replayed heatmap (instant, zero download)."""
    if not heatmap or video_duration <= 0:
        return []

    target_dur = max(min_duration, min(max_duration, 35.0))
    pre_roll = min(8.0, target_dur * 0.25)

    ranked = sorted(
        (h for h in heatmap if float(h.get("value", 0.0)) > 0.0),
        key=lambda h: float(h.get("value", 0.0)),
        reverse=True,
    )
    if not ranked:
        return []

    max_val = max(float(ranked[0].get("value", 1.0)), 1e-6)
    selected: list[dict[str, Any]] = []
    for item in ranked:
        peak_center = (float(item.get("start_time", 0.0)) + float(item.get("end_time", 0.0))) / 2.0
        if any(abs(peak_center - s["_center"]) < min_separation_sec for s in selected):
            continue
        start_t = max(0.0, peak_center - pre_roll)
        end_t = min(video_duration, start_t + target_dur)
        if end_t - start_t < min(min_duration, max(5.0, video_duration * 0.5)):
            start_t = max(0.0, end_t - target_dur)
        if end_t <= start_t + 1.0:
            continue
        score = int(round(65 + 34 * (float(item.get("value", 0.0)) / max_val)))
        mm, ss = divmod(int(round(peak_center)), 60)
        hh, mm = divmod(mm, 60)
        stamp = f"{hh}:{mm:02d}:{ss:02d}" if hh > 0 else f"{mm}:{ss:02d}"
        selected.append(
            {
                "_center": peak_center,
                "title": f"Most Replayed #{len(selected) + 1} ({stamp})",
                "hook_text": "",
                "virality_score": max(0, min(100, score)),
                "reason": f"YouTube Most Replayed peak at {stamp}",
                "start_time": round(start_t, 3),
                "end_time": round(end_t, 3),
                "suggested_tags": ["music", "hype", "live", "shorts"],
            }
        )
        if len(selected) >= max_clips:
            break

    for s in selected:
        s.pop("_center", None)
    selected.sort(key=lambda c: c["virality_score"], reverse=True)
    return selected


def build_clips_from_peaks(
    peaks: list[dict[str, float]],
    video_duration: float,
    max_clips: int = 8,
    min_duration: float = 15.0,
    max_duration: float = 60.0,
) -> list[dict[str, Any]]:
    """Convert audio energy peaks into ready-to-slice clip windows."""
    if not peaks or video_duration <= 0:
        return []
    target_dur = max(min_duration, min(max_duration, 35.0))
    pre_roll = min(8.0, target_dur * 0.25)
    clips: list[dict[str, Any]] = []
    for p in peaks[:max_clips]:
        t = float(p.get("time", 0.0))
        start_t = max(0.0, t - pre_roll)
        end_t = min(video_duration, start_t + target_dur)
        if end_t - start_t < min(min_duration, max(5.0, video_duration * 0.5)):
            start_t = max(0.0, end_t - target_dur)
        if end_t <= start_t + 1.0:
            continue
        hype = float(p.get("hype", 0.5))
        score = int(round(62 + 37 * max(0.0, min(1.0, hype))))
        mm, ss = divmod(int(round(t)), 60)
        hh, mm = divmod(mm, 60)
        stamp = f"{hh}:{mm:02d}:{ss:02d}" if hh > 0 else f"{mm}:{ss:02d}"
        clips.append(
            {
                "title": f"Hype Drop #{len(clips) + 1} ({stamp})",
                "hook_text": "",
                "virality_score": max(0, min(100, score)),
                "reason": f"Audio energy peak at {stamp} (hype={hype:.2f})",
                "start_time": round(start_t, 3),
                "end_time": round(end_t, 3),
                "suggested_tags": ["music", "drop", "hype", "shorts"],
            }
        )
    clips.sort(key=lambda c: c["virality_score"], reverse=True)
    return clips
def extract_json_payload(raw_text: str) -> Any:
    """Extract and repair JSON from an LLM response (handles markdown fences & trailing commas)."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [i for i in (start_obj, start_arr) if i != -1]
    if starts:
        first = min(starts)
        end = text.rfind("}") if text[first] == "{" else text.rfind("]")
        if end > first:
            text = text[first : end + 1]

    repaired = re.sub(r",\s*([}\]])", r"\1", text)
    return json.loads(repaired)


def parse_and_validate_clips(
    raw_text: str,
    video_duration: float,
    scenes: list[SceneBoundary],
    min_duration: float = 15.0,
    max_duration: float = 60.0,
    max_clips: int = 15,
) -> list[ScoredClip]:
    """Parse raw LLM JSON output, validate schema, clamp bounds, and snap to scene cuts."""
    data = extract_json_payload(raw_text)
    if isinstance(data, list):
        data = {"clips": data}
    elif isinstance(data, dict) and "clips" not in data:
        raise ValueError("LLM JSON missing top-level 'clips' array.")

    validated = MomentsResponse.model_validate(data)
    cleaned: list[ScoredClip] = []
    effective_min = min(min_duration, max(3.0, video_duration * 0.5)) if video_duration > 0 else min_duration

    for clip in validated.clips:
        start = max(0.0, min(clip.start_time, max(0.0, video_duration - 1.0))) if video_duration > 0 else clip.start_time
        end = min(clip.end_time, video_duration) if video_duration > 0 else clip.end_time
        if end <= start:
            continue
        if (end - start) > max_duration:
            end = start + max_duration

        snapped_start, snapped_end = snap_to_scene_boundaries(
            start, end, scenes, tolerance_sec=2.0, min_duration=effective_min
        )
        if (snapped_end - snapped_start) < effective_min:
            continue

        cleaned.append(
            clip.model_copy(
                update={
                    "start_time": round(snapped_start, 3),
                    "end_time": round(snapped_end, 3),
                }
            )
        )

    cleaned.sort(key=lambda c: c.virality_score, reverse=True)
    return cleaned[:max_clips]


def _build_moment_prompt(
    transcript_text: str,
    scenes: list[SceneBoundary],
    min_clips: int,
    max_clips: int,
    min_duration: float,
    max_duration: float,
    hype_peaks: list[dict[str, float]] | None = None,
) -> str:
    scene_str = ", ".join(f"{s.start_time:.1f}-{s.end_time:.1f}s" for s in scenes[:80])
    peak_str = (
        ", ".join(f"{p['time']:.1f}s (hype={p['hype']:.2f}, surge={p['surge']:.2f})" for p in hype_peaks[:12])
        if hype_peaks
        else "None detected"
    )
    return (
        "You are an expert music-event & live-concert short-form video clipper. "
        f"Identify the highest-hype vertical clips ({min_clips} to {max_clips} clips, each {min_duration:.0f}-{max_duration:.0f}s long).\n"
        "Prioritize music-event hype moments: beat drops, bass drops, build-up to drop transitions, "
        "crowd roars/cheering, peak-energy vocal hooks/choruses, and high-energy stage moments.\n"
        "Start each clip a few seconds BEFORE the drop or crowd eruption to capture the build-up, "
        "and align start_time and end_time with natural musical phrases and scene boundaries.\n"
        "Return STRICT JSON only with schema:\n"
        '{"clips": [{"title": str, "hook_text": str, "virality_score": 0-100, '
        '"reason": str, "start_time": float, "end_time": float, "suggested_tags": [str]}]}\n\n'
        f"Audio hype energy peaks (loudest drops & crowd surges): {peak_str}\n"
        f"Scene boundaries: {scene_str}\n\n"
        f"Timestamped transcript/lyrics:\n{transcript_text}"
    )


def _sample_video_frames_b64(video_path: Path, max_frames: int = 8) -> list[tuple[float, str]]:
    """Sample evenly spaced JPEG frames (max 768px wide) for music/silent-video Gemini vision analysis."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return []
        indices = [int(i * (total - 1) / max(1, max_frames - 1)) for i in range(min(max_frames, total))]
        frames: list[tuple[float, str]] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if w > 768:
                scale = 768.0 / w
                frame = cv2.resize(frame, (768, int(h * scale)), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_enc:
                frames.append((round(idx / fps, 2), base64.b64encode(buf.tobytes()).decode("ascii")))
        return frames
    finally:
        cap.release()


def _call_gemini(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    vision_frames: list[tuple[float, str]] | None = None,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts: list[dict[str, Any]] = [{"text": prompt}]
    for ts, b64 in vision_frames or []:
        parts.append({"text": f"Frame at {ts:.2f}s:"})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.3,
            "responseMimeType": "application/json",
        },
    }
    resp = httpx.post(url, params={"key": api_key}, json=payload, timeout=90.0)
    resp.raise_for_status()
    body = resp.json()
    return body["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai_compatible(
    prompt: str,
    base_url: str,
    model: str,
    api_key: str | None = None,
) -> str:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return strictly valid JSON matching the requested schema."},
            {"role": "user", "content": prompt},
        ],
    }
    resp = httpx.post(endpoint, headers=headers, json=payload, timeout=120.0)
    resp.raise_for_status()
    body = resp.json()
    return body["choices"][0]["message"]["content"]


def score_moments_offline_heuristic(
    transcript: TranscriptResult,
    scenes: list[SceneBoundary],
    video_duration: float,
    min_clips: int = 3,
    max_clips: int = 8,
    min_duration: float = 15.0,
    max_duration: float = 60.0,
    hype_peaks: list[dict[str, float]] | None = None,
) -> list[ScoredClip]:
    """Audio-hype & scene-aware fallback scorer when running offline without an AI key."""
    if video_duration <= 0:
        return []

    target_dur = min(max_duration, max(min_duration, min(35.0, video_duration / max(1, min_clips))))
    clips: list[ScoredClip] = []

    if hype_peaks:
        used_ranges: list[tuple[float, float]] = []
        for idx, peak in enumerate(hype_peaks, start=1):
            if len(clips) >= max_clips:
                break
            # Start 35% before the drop/surge to capture the build-up
            raw_start = max(0.0, peak["time"] - target_dur * 0.35)
            raw_end = min(video_duration, raw_start + target_dur)
            if raw_end - raw_start < min(min_duration, video_duration * 0.4):
                raw_start = max(0.0, raw_end - target_dur)
            if any(not (raw_end <= us or raw_start >= ue) for us, ue in used_ranges):
                continue
            s_start, s_end = snap_to_scene_boundaries(
                raw_start, raw_end, scenes, tolerance_sec=2.5, min_duration=min(min_duration, video_duration * 0.3)
            )
            used_ranges.append((s_start, s_end))
            seg_words = [w.word for w in transcript.words if s_start <= w.start <= s_end]
            snippet = " ".join(seg_words[:8]).strip()
            title = snippet if snippet else f"Hype Drop #{idx} ({peak['time']:.0f}s)"
            score = max(65, min(98, int(round(68 + peak["hype"] * 28))))
            clips.append(
                ScoredClip(
                    title=title[:120],
                    hook_text=f"Wait for the drop at {peak['time']:.0f}s",
                    virality_score=score,
                    reason="High audio-energy surge / beat drop detected in music event track.",
                    start_time=round(s_start, 3),
                    end_time=round(s_end, 3),
                    suggested_tags=["music", "hype", "live", "shorts"],
                )
            )
        if clips:
            clips.sort(key=lambda c: c.virality_score, reverse=True)
            return clips[:max_clips]

    # Fallback uniform scene-aligned slicing when no audio peaks were extracted
    cursor = 0.0
    idx = 1
    while cursor < video_duration and len(clips) < max_clips:
        end = min(video_duration, cursor + target_dur)
        if end - cursor < min(min_duration, video_duration * 0.4) and clips:
            break
        s_start, s_end = snap_to_scene_boundaries(
            cursor, end, scenes, tolerance_sec=2.5, min_duration=min(min_duration, video_duration * 0.3)
        )
        seg_words = [w.word for w in transcript.words if s_start <= w.start <= s_end]
        snippet = " ".join(seg_words[:8]).strip()
        title = snippet if snippet else f"Hype Moment #{idx}"
        score = max(55, min(92, 72 + (len(seg_words) // 10) + (3 if idx == 1 else 0)))
        clips.append(
            ScoredClip(
                title=title[:120],
                hook_text=f"Hype moment at {s_start:.0f}s",
                virality_score=score,
                reason="Scene-aligned segment selected by local hype heuristic.",
                start_time=round(s_start, 3),
                end_time=round(s_end, 3),
                suggested_tags=["music", "hype", "shorts"],
            )
        )
        cursor = max(s_end, cursor + target_dur * 0.85)
        idx += 1

    return clips


def detect_moments(
    transcript: TranscriptResult,
    scenes: list[SceneBoundary],
    video_duration: float,
    video_path: str | Path | None = None,
    min_clips: int = 3,
    max_clips: int = 10,
    min_duration: float = 15.0,
    max_duration: float = 60.0,
    gemini_api_key: str | None = None,
    gemini_model: str | None = None,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
    allow_offline_heuristic: bool = True,
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    """Detect and score music-event hype moments via audio peaks + Gemini, free OpenAI-compatible AI, or local heuristic."""
    g_key = gemini_api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    g_model = gemini_model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    o_url = llm_base_url or os.environ.get("LLM_BASE_URL", "").strip()
    o_model = llm_model or os.environ.get("LLM_MODEL", "").strip()
    o_key = llm_api_key or os.environ.get("LLM_API_KEY", "").strip()

    hype_peaks = detect_audio_hype_peaks(video_path, ffmpeg_bin=ffmpeg_bin)
    is_silent = transcript.is_silent

    # Pure-music / no-speech video handling
    if is_silent:
        if g_key and video_path:
            try:
                frames = _sample_video_frames_b64(Path(video_path), max_frames=6)
                prompt = _build_moment_prompt(
                    "(Music / non-speech video — use the audio hype energy peaks, visual stage/crowd frames, and scene cuts.)",
                    scenes,
                    min_clips,
                    max_clips,
                    min_duration,
                    max_duration,
                    hype_peaks=hype_peaks,
                )
                raw = _call_gemini(prompt, api_key=g_key, model=g_model, vision_frames=frames)
                clips = parse_and_validate_clips(raw, video_duration, scenes, min_duration, max_duration, max_clips)
                if clips:
                    return {"provider": f"gemini-vision:{g_model}", "silent_video": True, "clips": [c.model_dump() for c in clips]}
            except Exception:
                if not allow_offline_heuristic:
                    raise

        if o_url and o_model and hype_peaks:
            prompt = _build_moment_prompt(
                "(Music / non-speech video — select the top hype moments around the audio energy peaks and scene cuts.)",
                scenes,
                min_clips,
                max_clips,
                min_duration,
                max_duration,
                hype_peaks=hype_peaks,
            )
            raw = _call_openai_compatible(prompt, o_url, o_model, o_key)
            clips = parse_and_validate_clips(raw, video_duration, scenes, min_duration, max_duration, max_clips)
            return {"provider": f"openai-compatible:{o_model}", "silent_video": True, "clips": [c.model_dump() for c in clips]}

        if o_url and not g_key and not allow_offline_heuristic:
            raise RuntimeError(
                "Silent/no-speech video analysis requires a vision-capable model (configure GEMINI_API_KEY)."
            )
        if not allow_offline_heuristic:
            raise RuntimeError(
                "Silent/no-speech video detected and no Gemini vision API key is configured."
            )
        clips = score_moments_offline_heuristic(
            transcript, scenes, video_duration, min_clips, max_clips, min_duration, max_duration, hype_peaks=hype_peaks
        )
        return {
            "provider": "offline-hype-heuristic",
            "silent_video": True,
            "notice": "Generated hype clips from audio energy peaks and scene cuts.",
            "clips": [c.model_dump() for c in clips],
        }

    prompt = _build_moment_prompt(
        transcript.format_timestamped_text(),
        scenes,
        min_clips,
        max_clips,
        min_duration,
        max_duration,
        hype_peaks=hype_peaks,
    )

    last_err: Exception | None = None
    for attempt in range(2):
        try:
            active_prompt = prompt if attempt == 0 else (
                prompt + "\n\nIMPORTANT: Your previous response failed JSON validation. Return ONLY valid JSON."
            )
            if o_url and o_model:
                raw = _call_openai_compatible(active_prompt, o_url, o_model, o_key)
                provider = f"openai-compatible:{o_model}"
            elif g_key:
                raw = _call_gemini(active_prompt, g_key, g_model)
                provider = f"gemini:{g_model}"
            else:
                if not allow_offline_heuristic:
                    raise RuntimeError("No GEMINI_API_KEY or LLM_BASE_URL configured.")
                clips = score_moments_offline_heuristic(
                    transcript, scenes, video_duration, min_clips, max_clips, min_duration, max_duration, hype_peaks=hype_peaks
                )
                return {"provider": "offline-hype-heuristic", "silent_video": False, "clips": [c.model_dump() for c in clips]}

            clips = parse_and_validate_clips(raw, video_duration, scenes, min_duration, max_duration, max_clips)
            return {"provider": provider, "silent_video": False, "clips": [c.model_dump() for c in clips]}
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_err = exc
        except Exception as exc:
            last_err = exc
            if allow_offline_heuristic:
                clips = score_moments_offline_heuristic(
                    transcript, scenes, video_duration, min_clips, max_clips, min_duration, max_duration, hype_peaks=hype_peaks
                )
                return {
                    "provider": "offline-hype-heuristic",
                    "silent_video": False,
                    "notice": f"AI provider unavailable ({exc}); used local audio-hype scoring.",
                    "clips": [c.model_dump() for c in clips],
                }
            raise

    if allow_offline_heuristic:
        clips = score_moments_offline_heuristic(
            transcript, scenes, video_duration, min_clips, max_clips, min_duration, max_duration, hype_peaks=hype_peaks
        )
        return {
            "provider": "offline-hype-heuristic",
            "silent_video": False,
            "notice": f"AI JSON validation failed ({last_err}); used local audio-hype scoring.",
            "clips": [c.model_dump() for c in clips],
        }
    raise RuntimeError(f"Moment detection failed after JSON repair retry: {last_err}")
