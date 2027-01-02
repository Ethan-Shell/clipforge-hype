"""ClipForge local FastAPI sidecar entrypoint with full REST + SSE API."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import shutil
import signal
import socket
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend import __version__
from backend.config import RuntimeConfig, get_bundle_root, load_runtime_config
from backend.db import check_db_health, get_db, init_db
from backend.integrations.elevenlabs import SUPPORTED_DUB_LANGUAGES, submit_elevenlabs_dub
from backend.integrations.fal_ai import generate_ai_short
from backend.integrations.test_connection import test_provider_connection
from backend.integrations.upload_post import export_clip_locally, publish_via_upload_post
from backend.integrations.youtube_studio import (
    extract_thumbnail_snapshots,
    generate_youtube_studio_package,
)
from backend.jobs import JobManager
from backend.models_manager import ModelDownloadManager
from backend.pipeline.captions import CaptionStyle, write_ass_file
from backend.pipeline.editor import (
    SceneEditSpec,
    compute_kept_segments,
    recut_clip_by_transcript,
    rerender_edited_scenes,
)
from backend.pipeline.hardware import HardwareProfile, probe_hardware
from backend.pipeline.ingest import update_ytdlp
from backend.pipeline.reframe import CropBox, analyze_reframe_plan, render_reframed_clip
from backend.pipeline.transcribe import WordTimestamp
from backend.security import SecretStore, safe_resolve_path, verify_session_token


class CreateJobRequest(BaseModel):
    source_type: str = Field(default="file", pattern="^(file|url)$")
    source_uri: str = Field(..., min_length=1)
    title: str | None = None
    min_clips: int = Field(default=3, ge=1, le=15)
    max_clips: int = Field(default=8, ge=1, le=15)
    min_duration: float = Field(default=15.0, ge=5.0, le=180.0)
    max_duration: float = Field(default=60.0, ge=10.0, le=180.0)
    language: str | None = None
    whisper_model: str | None = None
    caption_preset: str = Field(default="karaoke")
    layout_override: str | None = None
    mask_bottom_subtitles: bool = False
    skip_transcription: bool = False
    gemini_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None


class RestyleRequest(BaseModel):
    caption_preset: str = "karaoke"
    font_name: str = "Liberation Sans"
    font_size: int = 72
    primary_color: str = "#FFFFFF"
    highlight_color: str = "#FACC15"
    hook_text: str | None = None
    mask_bottom_subtitles: bool = False


class RecutRequest(BaseModel):
    start_time: float
    end_time: float
    deleted_word_indices: list[int] = Field(default_factory=list)


class SceneBoxPayload(BaseModel):
    scene_index: int
    start_time: float
    end_time: float
    layout: str = "TRACK"
    x: int
    y: int
    w: int
    h: int
    x2: int | None = None
    y2: int | None = None
    w2: int | None = None
    h2: int | None = None


class ReframeScenesRequest(BaseModel):
    scenes: list[SceneBoxPayload]
    dirty_scene_indices: list[int]


class RenderEditRequest(BaseModel):
    frame_mode: str = "BLUR_9_16"
    start_time: float = Field(..., ge=0.0)
    end_time: float = Field(..., gt=0.0)


class SettingsUpdateRequest(BaseModel):
    values: dict[str, Any]


class TestConnectionRequest(BaseModel):
    provider: str
    api_key: str = ""
    base_url: str = ""


class DubRequest(BaseModel):
    clip_id: str
    target_language: str
    api_key: str | None = None


class AiShortRequest(BaseModel):
    prompt: str
    api_key: str | None = None
    aspect_ratio: str = "9:16"
    duration: str = "5"


class PublishRequest(BaseModel):
    clip_id: str
    platforms: list[str]
    title: str | None = None
    api_key: str | None = None
    profile_username: str = "default"


def _verify_query_or_header_token(request: Request, token: str | None = Query(default=None)) -> str:
    """Allow token via header OR query param (needed for browser EventSource & <video src>)."""
    expected: str = request.app.state.config.session_token
    provided = token or request.headers.get("X-ClipForge-Token")
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing session token.")
    return provided


def create_app(config: RuntimeConfig | None = None) -> FastAPI:
    """Create and configure the ClipForge FastAPI application."""
    cfg = config or load_runtime_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db(cfg.db_path)
        app.state.started_at = time.time()
        hw = probe_hardware(cfg.ffmpeg_bin)
        app.state.hardware = hw
        app.state.secrets = SecretStore()
        app.state.models = ModelDownloadManager(cfg.models_dir)
        app.state.jobs = JobManager(cfg, hw)
        yield

    app = FastAPI(
        title="ClipForge Local Sidecar API",
        version=__version__,
        docs_url="/docs",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.started_at = time.time()
    app.state.hardware: HardwareProfile | None = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
            "http://localhost:1420",
            "http://127.0.0.1:1420",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _hw() -> HardwareProfile:
        if app.state.hardware is None:
            app.state.hardware = probe_hardware(cfg.ffmpeg_bin)
        return app.state.hardware

    def _jobs() -> JobManager:
        if not hasattr(app.state, "jobs"):
            app.state.jobs = JobManager(cfg, _hw())
        return app.state.jobs

    def _models() -> ModelDownloadManager:
        if not hasattr(app.state, "models"):
            app.state.models = ModelDownloadManager(cfg.models_dir)
        return app.state.models

    # --- System & Hardware ---
    @app.get("/api/health", dependencies=[Depends(verify_session_token)])
    def get_health() -> dict[str, Any]:
        db_status = check_db_health(cfg.db_path)
        hw = _hw()
        return {
            "status": "ok",
            "version": __version__,
            "uptime_sec": round(time.time() - app.state.started_at, 2),
            "host": cfg.host,
            "data_dir": str(cfg.data_dir),
            "database": db_status,
            "binaries": {
                "ffmpeg": {"available": cfg.ffmpeg_bin is not None, "path": cfg.ffmpeg_bin},
                "ffprobe": {"available": cfg.ffprobe_bin is not None, "path": cfg.ffprobe_bin},
                "yt_dlp": {"available": cfg.ytdlp_bin is not None, "path": cfg.ytdlp_bin},
            },
            "keychain_available": bool(getattr(app.state, "secrets", SecretStore()).available),
            "hardware_badge": hw.badge_label,
        }

    @app.get("/api/hardware", dependencies=[Depends(verify_session_token)])
    def get_hardware(refresh: bool = Query(default=False)) -> dict[str, Any]:
        if refresh or app.state.hardware is None:
            app.state.hardware = probe_hardware(cfg.ffmpeg_bin)
        return app.state.hardware.to_dict()

    @app.post("/api/shutdown", dependencies=[Depends(verify_session_token)])
    def trigger_shutdown() -> dict[str, str]:
        def _stop() -> None:
            time.sleep(0.15)
            os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=_stop, daemon=True).start()
        return {"status": "shutting_down"}

    # --- Jobs & SSE ---
    @app.post("/api/jobs", dependencies=[Depends(verify_session_token)])
    def create_job(req: CreateJobRequest) -> dict[str, Any]:
        return _jobs().create_and_start_job(req.model_dump())

    @app.get("/api/jobs", dependencies=[Depends(verify_session_token)])
    def list_jobs() -> list[dict[str, Any]]:
        return _jobs().list_jobs()

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(verify_session_token)])
    def get_job(job_id: str) -> dict[str, Any]:
        job = _jobs().get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(verify_session_token)])
    def cancel_job(job_id: str) -> dict[str, Any]:
        return {"cancelled": _jobs().cancel_job(job_id)}

    @app.get("/api/jobs/{job_id}/events", dependencies=[Depends(_verify_query_or_header_token)])
    async def job_events(job_id: str) -> StreamingResponse:
        return StreamingResponse(
            _jobs().subscribe(job_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # --- Clips & Interactive Editor ---
    @app.get("/api/clips", dependencies=[Depends(verify_session_token)])
   @app.get("/api/clips", dependencies=[Depends(verify_session_token)])
    def list_clips(project_id: str | None = None) -> list[dict[str, Any]]:
        with get_db(cfg.db_path) as conn:
            if project_id:
                rows = conn.execute(
                    """SELECT c.*, p.source_type, p.source_uri
                       FROM clips c JOIN projects p ON p.id = c.project_id
                       WHERE c.project_id=? ORDER BY c.virality_score DESC""",
                    (project_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT c.*, p.source_type, p.source_uri
                       FROM clips c JOIN projects p ON p.id = c.project_id
                       ORDER BY c.created_at DESC LIMIT 100"""
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "project_id": r["project_id"],
                    "job_id": r["job_id"],
                    "title": r["title"],
                    "hook_text": r["hook_text"],
                    "virality_score": r["virality_score"],
                    "reason": r["reason"],
                    "start_time": r["start_time"],
                    "end_time": r["end_time"],
                    "suggested_tags": json.loads(r["suggested_tags_json"] or "[]"),
                    "layout": r["layout"],
                    "caption_preset": r["caption_preset"],
                    "output_path": r["output_path"],
                    "status": r["status"],
                    "source_type": r["source_type"],
                    "source_uri": r["source_uri"],
                }
                for r in rows
            ]

    @app.get("/api/clips/{clip_id}", dependencies=[Depends(verify_session_token)])
    def get_clip_detail(clip_id: str) -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            clip = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not clip:
                raise HTTPException(status_code=404, detail="Clip not found")
            proj = conn.execute("SELECT * FROM projects WHERE id=?", (clip["project_id"],)).fetchone()
            scenes = conn.execute(
                "SELECT * FROM scenes WHERE project_id=? ORDER BY scene_index ASC",
                (clip["project_id"],),
            ).fetchall()
        transcript = json.loads(proj["transcript_json"] or "{}") if proj and proj["transcript_json"] else {}
        words = [
            w
            for seg in transcript.get("segments", [])
            for w in seg.get("words", [])
            if clip["start_time"] <= w.get("end", 0) and w.get("start", 0) <= clip["end_time"]
        ]
        return {
            "id": clip["id"],
            "project_id": clip["project_id"],
            "title": clip["title"],
            "hook_text": clip["hook_text"],
            "virality_score": clip["virality_score"],
            "start_time": clip["start_time"],
            "end_time": clip["end_time"],
            "layout": clip["layout"],
            "caption_preset": clip["caption_preset"],
            "output_path": clip["output_path"],
            "source_width": proj["width"] if proj else 1920,
            "source_height": proj["height"] if proj else 1080,
            "video_duration": float(proj["duration_sec"] or 0.0) if proj else 0.0,
            "words": words,
            "scenes": [
                {
                    "scene_index": s["scene_index"],
                    "start_time": s["start_time"],
                    "end_time": s["end_time"],
                    "layout": s["layout"],
                }
                for s in scenes
            ],
        }

    @app.get("/api/clips/{clip_id}/video", dependencies=[Depends(_verify_query_or_header_token)])
    def stream_clip_video(clip_id: str) -> FileResponse:
        with get_db(cfg.db_path) as conn:
            row = conn.execute("SELECT output_path FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row or not row["output_path"]:
            raise HTTPException(status_code=404, detail="Clip video not found")
        resolved = safe_resolve_path(row["output_path"], [cfg.media_dir, cfg.exports_dir])
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail="Clip file missing on disk")
        return FileResponse(resolved, media_type="video/mp4")

    @app.post("/api/clips/{clip_id}/export", dependencies=[Depends(verify_session_token)])
    def export_clip(clip_id: str) -> dict[str, str]:
        with get_db(cfg.db_path) as conn:
            row = conn.execute("SELECT title, output_path FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row or not row["output_path"]:
            raise HTTPException(status_code=404, detail="Clip not found")
        dest = export_clip_locally(row["output_path"], cfg.exports_dir, row["title"])
        return {"exported_path": str(dest)}

    @app.post("/api/clips/{clip_id}/duplicate", dependencies=[Depends(verify_session_token)])
    def duplicate_clip(clip_id: str) -> dict[str, Any]:
        new_id = uuid.uuid4().hex[:12]
        with get_db(cfg.db_path) as conn:
            row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Clip not found")
            new_path = row["output_path"]
            if new_path and Path(new_path).is_file():
                copy_dest = Path(new_path).with_name(f"{new_id}.mp4")
                shutil.copy2(new_path, copy_dest)
                new_path = str(copy_dest)
            conn.execute(
                """INSERT INTO clips (id, project_id, job_id, title, hook_text, virality_score, reason,
                   start_time, end_time, suggested_tags_json, layout, caption_preset, output_path, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    new_id,
                    row["project_id"],
                    row["job_id"],
                    f"{row['title']} (Copy)",
                    row["hook_text"],
                    row["virality_score"],
                    row["reason"],
                    row["start_time"],
                    row["end_time"],
                    row["suggested_tags_json"],
                    row["layout"],
                    row["caption_preset"],
                    new_path,
                    row["status"],
                ),
            )
        return {"id": new_id}

    @app.post("/api/clips/{clip_id}/restyle", dependencies=[Depends(verify_session_token)])
    def restyle_clip(clip_id: str, req: RestyleRequest) -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            clip = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not clip:
                raise HTTPException(status_code=404, detail="Clip not found")
            proj = conn.execute("SELECT * FROM projects WHERE id=?", (clip["project_id"],)).fetchone()
        if not proj or not proj["local_video_path"] or not cfg.ffmpeg_bin:
            raise HTTPException(status_code=400, detail="Source video or ffmpeg unavailable")

        transcript = json.loads(proj["transcript_json"] or "{}") if proj["transcript_json"] else {}
        words = [
            WordTimestamp(**w)
            for seg in transcript.get("segments", [])
            for w in seg.get("words", [])
            if clip["start_time"] <= w["end"] and w["start"] <= clip["end_time"]
        ]
        out_path = Path(clip["output_path"])
        ass_path = write_ass_file(
            out_path.with_suffix(".ass"),
            words=words,
            style=CaptionStyle(
                preset=req.caption_preset,
                font_name=req.font_name,
                font_size=req.font_size,
                primary_color=req.primary_color,
                highlight_color=req.highlight_color,
            ),
            clip_start_offset=float(clip["start_time"]),
            hook_text=req.hook_text if req.hook_text is not None else clip["hook_text"],
        )
        plan = analyze_reframe_plan(proj["local_video_path"], float(clip["start_time"]), float(clip["end_time"]), layout=clip["layout"])
        render_reframed_clip(
            proj["local_video_path"],
            out_path,
            plan,
            ffmpeg_bin=cfg.ffmpeg_bin,
            encoder=_hw().selected_encoder,
            ass_path=ass_path,
            fonts_dir=get_bundle_root() / "assets" / "fonts",
            mask_bottom_subtitles=req.mask_bottom_subtitles,
        )
        with get_db(cfg.db_path) as conn:
            conn.execute("UPDATE clips SET caption_preset=? WHERE id=?", (req.caption_preset, clip_id))
        return {"id": clip_id, "caption_preset": req.caption_preset, "output_path": str(out_path)}

    @app.post("/api/clips/{clip_id}/recut", dependencies=[Depends(verify_session_token)])
    def recut_clip(clip_id: str, req: RecutRequest) -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            clip = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not clip:
                raise HTTPException(status_code=404, detail="Clip not found")
            proj = conn.execute("SELECT * FROM projects WHERE id=?", (clip["project_id"],)).fetchone()
        if not proj or not proj["local_video_path"] or not cfg.ffmpeg_bin:
            raise HTTPException(status_code=400, detail="Source video or ffmpeg unavailable")

        transcript = json.loads(proj["transcript_json"] or "{}") if proj["transcript_json"] else {}
        words = [
            WordTimestamp(**w)
            for seg in transcript.get("segments", [])
            for w in seg.get("words", [])
        ]
        kept = compute_kept_segments(req.start_time, req.end_time, words, req.deleted_word_indices)
        out_path = Path(clip["output_path"])
        recut_clip_by_transcript(
            proj["local_video_path"],
            out_path,
            kept,
            ffmpeg_bin=cfg.ffmpeg_bin,
            encoder=_hw().selected_encoder,
        )
        with get_db(cfg.db_path) as conn:
            conn.execute(
                "UPDATE clips SET start_time=?, end_time=? WHERE id=?",
                (req.start_time, req.end_time, clip_id),
            )
        return {"id": clip_id, "kept_segments": kept, "output_path": str(out_path)}

    @app.post("/api/clips/{clip_id}/materialize", dependencies=[Depends(verify_session_token)])
    def materialize_clip(clip_id: str) -> dict[str, Any]:
        """Download ONLY this clip's fast slice (+/-10s buffer) and render it on demand."""
        with get_db(cfg.db_path) as conn:
            clip = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not clip:
                raise HTTPException(status_code=404, detail="Clip not found")
            proj = conn.execute("SELECT * FROM projects WHERE id=?", (clip["project_id"],)).fetchone()
        if not proj or not cfg.ffmpeg_bin:
            raise HTTPException(status_code=400, detail="Project or ffmpeg unavailable")

        start_t = float(clip["start_time"])
        end_t = float(clip["end_time"])
        max_dur = float(proj["duration_sec"] or 0.0)
        mode = str(clip["layout"] or "BLUR_9_16").upper().strip()

        clip_dir = cfg.media_dir / clip["project_id"] / "clips"
        clip_dir.mkdir(parents=True, exist_ok=True)
        out_path = Path(clip["output_path"]) if clip["output_path"] else (clip_dir / f"{clip_id}.mp4")
        raw_slice = clip_dir / f"{clip_id}_raw.mp4"

        edits_meta = json.loads(clip["edits_json"] or "{}") if clip["edits_json"] else {}
        if proj["source_type"] == "url":
            from backend.pipeline.ingest import download_url_section
            buffer_sec = 10.0
            slice_start = max(0.0, start_t - buffer_sec)
            slice_end = min(max_dur, end_t + buffer_sec) if max_dur > 0 else (end_t + buffer_sec)
            download_url_section(proj["source_uri"], cfg, raw_slice, slice_start, slice_end)
            src_video = str(raw_slice)
            render_start = max(0.0, start_t - slice_start)
            render_end = max(render_start + 0.5, end_t - slice_start)
            edits_meta.update({
                "fast_url_slice": True,
                "source_url": proj["source_uri"],
                "raw_slice_path": str(raw_slice),
                "slice_offset_sec": round(slice_start, 3),
                "slice_end_sec": round(slice_end, 3),
            })
        else:
            src_video = proj["local_video_path"]
            if not src_video:
                raise HTTPException(status_code=400, detail="Source video unavailable")
            render_start, render_end = start_t, end_t

        plan = analyze_reframe_plan(src_video, render_start, render_end, layout=mode)
        render_reframed_clip(
            src_video,
            out_path,
            plan,
            ffmpeg_bin=cfg.ffmpeg_bin,
            encoder=_hw().selected_encoder,
            ass_path=None,
            fonts_dir=None,
            mask_bottom_subtitles=False,
        )
        with get_db(cfg.db_path) as conn:
            conn.execute(
                "UPDATE clips SET output_path=?, edits_json=?, status='ready' WHERE id=?",
                (str(out_path), json.dumps(edits_meta), clip_id),
            )
        return {"id": clip_id, "status": "ready", "output_path": str(out_path)}

    @app.post("/api/clips/{clip_id}/render-edit", dependencies=[Depends(verify_session_token)])
    def render_edit_clip(clip_id: str, req: RenderEditRequest) -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            clip = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not clip:
                raise HTTPException(status_code=404, detail="Clip not found")
            proj = conn.execute("SELECT * FROM projects WHERE id=?", (clip["project_id"],)).fetchone()
        if not proj or not cfg.ffmpeg_bin:
            raise HTTPException(status_code=400, detail="Project or ffmpeg unavailable")

        max_dur = float(proj["duration_sec"] or 0.0)
        start_t = max(0.0, float(req.start_time))
        end_t = min(max_dur, float(req.end_time)) if max_dur > 0 else float(req.end_time)
        if end_t <= start_t + 0.5:
            raise HTTPException(status_code=400, detail="End time must be at least 0.5s after start time.")

        edit_state = json.loads(clip["edits_json"] or "{}") if clip["edits_json"] else {}
        src_video = proj["local_video_path"]
        render_start = start_t
        render_end = end_t

        if edit_state.get("fast_url_slice") and proj["source_type"] == "url":
            raw_slice = Path(str(edit_state.get("raw_slice_path") or ""))
            s_off = float(edit_state.get("slice_offset_sec") or 0.0)
            s_end = float(edit_state.get("slice_end_sec") or 0.0)
            if not raw_slice.is_file() or start_t < s_off or end_t > s_end:
                from backend.pipeline.ingest import download_url_section
                new_off = max(0.0, start_t - 15.0)
                new_end = min(max_dur, end_t + 15.0) if max_dur > 0 else (end_t + 15.0)
                if not raw_slice.name:
                    raw_slice = cfg.media_dir / clip["project_id"] / "clips" / f"{clip_id}_raw.mp4"
                download_url_section(proj["source_uri"], cfg, raw_slice, new_off, new_end)
                s_off, s_end = new_off, new_end
                edit_state.update({
                    "raw_slice_path": str(raw_slice),
                    "slice_offset_sec": round(s_off, 3),
                    "slice_end_sec": round(s_end, 3),
                })
            src_video = str(raw_slice)
            render_start = max(0.0, start_t - s_off)
            render_end = max(render_start + 0.5, end_t - s_off)
        elif not src_video:
            raise HTTPException(status_code=400, detail="Source video unavailable")

        mode = req.frame_mode.upper().strip()
        try:
            plan = analyze_reframe_plan(src_video, render_start, render_end, layout=mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        clip_dir = cfg.media_dir / clip["project_id"] / "clips"
        clip_dir.mkdir(parents=True, exist_ok=True)
        out_path = Path(clip["output_path"]) if clip["output_path"] else (clip_dir / f"{clip_id}.mp4")
        render_reframed_clip(
            src_video,
            out_path,
            plan,
            ffmpeg_bin=cfg.ffmpeg_bin,
            encoder=_hw().selected_encoder,
            ass_path=None,
            fonts_dir=None,
            mask_bottom_subtitles=False,
        )
        with get_db(cfg.db_path) as conn:
            conn.execute(
                "UPDATE clips SET start_time=?, end_time=?, layout=?, caption_preset='none', hook_text='', edits_json=?, output_path=?, status='ready' WHERE id=?",
                (round(start_t, 3), round(end_t, 3), mode, json.dumps(edit_state), str(out_path), clip_id),
            )
        return {
            "id": clip_id,
            "frame_mode": mode,
            "start_time": round(start_t, 3),
            "end_time": round(end_t, 3),
            "output_path": str(out_path),
        }

    @app.post("/api/clips/{clip_id}/reframe-scenes", dependencies=[Depends(verify_session_token)])
    def reframe_clip_scenes(clip_id: str, req: ReframeScenesRequest) -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            clip = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if not clip:
                raise HTTPException(status_code=404, detail="Clip not found")
            proj = conn.execute("SELECT * FROM projects WHERE id=?", (clip["project_id"],)).fetchone()
        if not proj or not proj["local_video_path"] or not cfg.ffmpeg_bin:
            raise HTTPException(status_code=400, detail="Source video or ffmpeg unavailable")

        specs = [
            SceneEditSpec(
                scene_index=s.scene_index,
                start_time=s.start_time,
                end_time=s.end_time,
                layout=s.layout,
                primary_box=CropBox(s.x, s.y, s.w, s.h),
                secondary_box=CropBox(s.x2, s.y2, s.w2, s.h2)
                if None not in (s.x2, s.y2, s.w2, s.h2)
                else None,
            )
            for s in req.scenes
        ]
        return rerender_edited_scenes(
            source_video=proj["local_video_path"],
            source_width=int(proj["width"] or 1920),
            source_height=int(proj["height"] or 1080),
            scenes=specs,
            dirty_scene_indices=req.dirty_scene_indices,
            scene_cache_dir=cfg.cache_dir / f"scenes_{clip_id}",
            output_path=clip["output_path"],
            ffmpeg_bin=cfg.ffmpeg_bin,
            encoder=_hw().selected_encoder,
        )

    # --- Models Downloader ---
    @app.get("/api/models", dependencies=[Depends(verify_session_token)])
    def list_models() -> list[dict[str, Any]]:
        return _models().list_models()

    @app.post("/api/models/{model_id}/download", dependencies=[Depends(verify_session_token)])
    def download_model(model_id: str) -> dict[str, Any]:
        try:
            return _models().start_download(model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/models/{model_id}", dependencies=[Depends(verify_session_token)])
    def delete_model(model_id: str) -> dict[str, Any]:
        try:
            return {"deleted": _models().delete_model(model_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # --- Settings & Maintenance ---
    @app.get("/api/settings", dependencies=[Depends(verify_session_token)])
    def get_settings() -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
        data = {r["key"]: json.loads(r["value_json"]) for r in rows}
        data["storage_dir"] = str(cfg.data_dir)
        data["supported_dub_languages"] = SUPPORTED_DUB_LANGUAGES
        return data

    @app.put("/api/settings", dependencies=[Depends(verify_session_token)])
    def update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            for k, v in req.values.items():
                if "api_key" in k.lower():
                    # Store API keys in OS keychain instead of SQLite
                    getattr(app.state, "secrets", SecretStore()).set_secret(k, str(v))
                    continue
                conn.execute(
                    """INSERT INTO settings (key, value_json) VALUES (?, ?)
                       ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,
                       updated_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now')""",
                    (k, json.dumps(v)),
                )
        return {"ok": True}

    @app.post("/api/settings/test-connection", dependencies=[Depends(verify_session_token)])
    def api_test_connection(req: TestConnectionRequest) -> dict[str, Any]:
        return test_provider_connection(req.provider, api_key=req.api_key, base_url=req.base_url)

    @app.post("/api/settings/cache/clear", dependencies=[Depends(verify_session_token)])
    def clear_cache() -> dict[str, Any]:
        removed = 0
        for item in cfg.cache_dir.iterdir():
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
            removed += 1
        return {"cleared_items": removed}

    @app.post("/api/settings/ytdlp/update", dependencies=[Depends(verify_session_token)])
    def api_update_ytdlp() -> dict[str, Any]:
        return update_ytdlp(cfg.ytdlp_bin)

    # --- Studio & BYOK Integrations ---
    @app.post("/api/studio/youtube-metadata", dependencies=[Depends(verify_session_token)])
    def youtube_metadata(project_id: str | None = None) -> dict[str, Any]:
        clips = list_clips(project_id=project_id)
        title = clips[0]["title"] if clips else "ClipForge Project"
        pkg = generate_youtube_studio_package(title, clips)
        if project_id and cfg.ffmpeg_bin:
            with get_db(cfg.db_path) as conn:
                proj = conn.execute("SELECT local_video_path FROM projects WHERE id=?", (project_id,)).fetchone()
            if proj and proj["local_video_path"]:
                ts = [float(c["start_time"]) + 1.0 for c in clips[:3]] or [1.0]
                pkg["thumbnails"] = extract_thumbnail_snapshots(
                    proj["local_video_path"], cfg.cache_dir / f"thumbs_{project_id}", ts, cfg.ffmpeg_bin
                )
        return pkg

    @app.post("/api/studio/dub", dependencies=[Depends(verify_session_token)])
    def api_dub_clip(req: DubRequest) -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            row = conn.execute("SELECT output_path FROM clips WHERE id=?", (req.clip_id,)).fetchone()
        if not row or not row["output_path"]:
            raise HTTPException(status_code=404, detail="Clip not found")
        try:
            return submit_elevenlabs_dub(row["output_path"], req.target_language, api_key=req.api_key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/studio/ai-short", dependencies=[Depends(verify_session_token)])
    def api_ai_short(req: AiShortRequest) -> dict[str, Any]:
        try:
            return generate_ai_short(
                req.prompt, api_key=req.api_key, aspect_ratio=req.aspect_ratio, duration=req.duration
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/studio/publish", dependencies=[Depends(verify_session_token)])
    def api_publish_clip(req: PublishRequest) -> dict[str, Any]:
        with get_db(cfg.db_path) as conn:
            row = conn.execute("SELECT title, output_path FROM clips WHERE id=?", (req.clip_id,)).fetchone()
        if not row or not row["output_path"]:
            raise HTTPException(status_code=404, detail="Clip not found")
        try:
            return publish_via_upload_post(
                row["output_path"],
                title=req.title or row["title"],
                platforms=req.platforms,
                api_key=req.api_key,
                profile_username=req.profile_username,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def _bind_ephemeral_socket(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(128)
    return sock


def main(argv: list[str] | None = None) -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    parser = argparse.ArgumentParser(description="ClipForge local FastAPI sidecar")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind host (127.0.0.1 only)")
    parser.add_argument("--port", type=int, default=0, help="Port to listen on (0 = ephemeral)")
    args = parser.parse_args(argv)

    cfg = load_runtime_config(host=args.host, port=args.port)
    sock = _bind_ephemeral_socket(cfg.host, cfg.port)
    actual_port = sock.getsockname()[1]

    app = create_app(cfg)
    uvicorn_config = uvicorn.Config(
        app=app,
        host=cfg.host,
        port=actual_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(uvicorn_config)

    sys.stdout.write(json.dumps({"event": "ready", "host": cfg.host, "port": actual_port}) + "\n")
    sys.stdout.flush()

    server.run(sockets=[sock])


if __name__ == "__main__":
    main()
