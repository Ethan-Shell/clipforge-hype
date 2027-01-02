"""Background job queue with 6-stage pipeline execution and SSE progress streaming."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator

from backend.config import RuntimeConfig, get_bundle_root
from backend.db import get_db
from backend.pipeline.captions import CaptionStyle, write_ass_file
from backend.pipeline.hardware import HardwareProfile
from backend.pipeline.ingest import (
    MediaMetadata,
    download_url_audio_only,
    download_url_section,
    fetch_url_metadata,
    ingest_local_file,
    ingest_url,
)
from backend.pipeline.layout_picker import pick_layout
from backend.pipeline.moments import (
    build_clips_from_peaks,
    detect_audio_hype_peaks,
    detect_heatmap_hype_peaks,
    detect_moments,
)
from backend.pipeline.reframe import analyze_reframe_plan, render_reframed_clip
from backend.pipeline.scenes import detect_scenes
from backend.pipeline.transcribe import transcribe_video


STAGES = ("ingest", "transcribe", "scenes", "moments", "reframe", "captions")


class JobManager:
    """Runs heavy video pipeline jobs in worker threads and broadcasts SSE updates."""

    def __init__(self, config: RuntimeConfig, hardware: HardwareProfile) -> None:
        self.config = config
        self.hardware = hardware
        self._cancel_flags: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

    def _emit(self, job_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception:
                pass

    async def subscribe(self, job_id: str) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, queue))
        try:
            snapshot = self.get_job(job_id)
            if snapshot:
                yield f"data: {json.dumps(snapshot)}\n\n"
                if snapshot["status"] in ("completed", "failed", "cancelled"):
                    return
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                    if ev.get("status") in ("completed", "failed", "cancelled"):
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            with self._lock:
                subs = self._subscribers.get(job_id, [])
                self._subscribers[job_id] = [(l, q) for (l, q) in subs if q is not queue]

    def _update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        eta_sec: float | None = None,
        log_line: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        with get_db(self.config.db_path) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return {}
            logs = json.loads(row["logs_json"] or "[]")
            if log_line:
                logs.append(f"[{time.strftime('%H:%M:%S')}] {log_line}")
                logs = logs[-200:]

            new_status = status or row["status"]
            new_stage = stage or row["stage"]
            new_progress = round(progress if progress is not None else float(row["progress"]), 1)
            new_eta = eta_sec if eta_sec is not None else row["eta_sec"]
            new_err = error_message if error_message is not None else row["error_message"]

            conn.execute(
                """UPDATE jobs
                   SET status=?, stage=?, progress=?, eta_sec=?, logs_json=?, error_message=?,
                       updated_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                   WHERE id=?""",
                (new_status, new_stage, new_progress, new_eta, json.dumps(logs), new_err, job_id),
            )
        payload = self.get_job(job_id) or {}
        self._emit(job_id, payload)
        return payload

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with get_db(self.config.db_path) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "project_id": row["project_id"],
                "status": row["status"],
                "stage": row["stage"],
                "progress": float(row["progress"]),
                "eta_sec": row["eta_sec"],
                "config": json.loads(row["config_json"] or "{}"),
                "logs": json.loads(row["logs_json"] or "[]"),
                "error_message": row["error_message"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with get_db(self.config.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "project_id": r["project_id"],
                    "status": r["status"],
                    "stage": r["stage"],
                    "progress": float(r["progress"]),
                    "eta_sec": r["eta_sec"],
                    "config": json.loads(r["config_json"] or "{}"),
                    "logs": json.loads(r["logs_json"] or "[]"),
                    "error_message": r["error_message"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]

    def cancel_job(self, job_id: str) -> bool:
        flag = self._cancel_flags.get(job_id)
        if flag:
            flag.set()
            self._update_job(job_id, status="cancelled", log_line="Cancellation requested by user.")
            return True
        return False

    def create_and_start_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        project_id = uuid.uuid4().hex[:12]
        job_id = uuid.uuid4().hex[:12]
        source_type = payload.get("source_type", "file")
        source_uri = str(payload.get("source_uri", "")).strip()
        title = str(payload.get("title") or Path(source_uri).stem or "Untitled Project")[:120]

        with get_db(self.config.db_path) as conn:
            conn.execute(
                "INSERT INTO projects (id, title, source_type, source_uri) VALUES (?, ?, ?, ?)",
                (project_id, title, source_type, source_uri),
            )
            conn.execute(
                "INSERT INTO jobs (id, project_id, status, stage, progress, config_json) VALUES (?, ?, 'queued', 'ingest', 0.0, ?)",
                (job_id, project_id, json.dumps(payload)),
            )

        cancel_flag = threading.Event()
        self._cancel_flags[job_id] = cancel_flag
        worker = threading.Thread(
            target=self._run_pipeline,
            args=(job_id, project_id, payload, cancel_flag),
            daemon=True,
        )
        worker.start()
        return self.get_job(job_id) or {"id": job_id, "project_id": project_id, "status": "queued"}

    def _run_fast_url_pipeline(
        self,
        job_id: str,
        project_id: str,
        opts: dict[str, Any],
        started: float,
        _check_cancel: Any,
    ) -> bool:
        """Fast URL Mode: find hype peaks via YouTube heatmap or tiny audio-only scan, then download ONLY winning slices."""
        url = str(opts["source_uri"])
        max_clips = int(opts.get("max_clips", 8))
        min_duration = float(opts.get("min_duration", 15.0))
        max_duration = float(opts.get("max_duration", 60.0))
        default_frame_mode = str(opts.get("layout_override") or "BLUR_9_16")
        buffer_sec = 30.0

        self._update_job(
            job_id,
            status="running",
            stage="ingest",
            progress=6.0,
            log_line="Fast URL Mode: reading video metadata & replay heatmap (no HD download)...",
        )
        try:
            info = fetch_url_metadata(url, self.config)
        except Exception as exc:
            self._update_job(
                job_id,
                stage="ingest",
                progress=8.0,
                log_line=f"Fast metadata lookup unavailable ({exc}); falling back to standard download.",
            )
            return False

        duration_sec = float(info.get("duration_sec") or 0.0)
        if duration_sec <= 0:
            return False

        with get_db(self.config.db_path) as conn:
            conn.execute(
                """UPDATE projects SET title=?, duration_sec=?, width=?, height=?, fps=?,
                   updated_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id=?""",
                (
                    str(info.get("title") or "Untitled Video")[:120],
                    duration_sec,
                    int(info.get("width") or 1920),
                    int(info.get("height") or 1080),
                    float(info.get("fps") or 30.0),
                    project_id,
                ),
            )
        _check_cancel()

        # Step 1: Discover hype timestamps without downloading full HD video
        scored_clips = detect_heatmap_hype_peaks(
            info.get("heatmap") or [],
            video_duration=duration_sec,
            max_clips=max_clips,
            min_duration=min_duration,
            max_duration=max_duration,
            min_separation_sec=max(45.0, min(180.0, duration_sec / max(max_clips * 3, 1))),
        )
        if scored_clips:
            self._update_job(
                job_id,
                stage="moments",
                progress=32.0,
                log_line=f"Found {len(scored_clips)} hype peaks instantly from YouTube Most Replayed heatmap.",
            )
        else:
            self._update_job(
                job_id,
                stage="ingest",
                progress=12.0,
                log_line="No heatmap found — downloading tiny audio-only stream for hype detection...",
            )

            def _on_audio_pct(pct: float, msg: str) -> None:
                mapped = round(12.0 + (min(100.0, pct) / 100.0) * 18.0, 1)
                self._update_job(job_id, stage="ingest", progress=mapped, log_line=msg)

            try:
                audio_path = download_url_audio_only(url, self.config, project_id=project_id, on_progress=_on_audio_pct)
            except Exception as exc:
                self._update_job(
                    job_id,
                    stage="ingest",
                    progress=14.0,
                    log_line=f"Audio-only scan unavailable ({exc}); falling back to standard download.",
                )
                return False
            _check_cancel()

            self._update_job(job_id, stage="moments", progress=34.0, log_line="Scanning audio track for beat drops & crowd surges...")
            peaks = detect_audio_hype_peaks(
                audio_path,
                ffmpeg_bin=self.config.ffmpeg_bin,
                window_sec=2.0 if duration_sec > 3600 else 1.0,
                top_k=max_clips,
                min_separation_sec=max(30.0, min(120.0, duration_sec / max(max_clips * 3, 1))),
            )
            scored_clips = build_clips_from_peaks(
                peaks,
                video_duration=duration_sec,
                max_clips=max_clips,
                min_duration=min_duration,
                max_duration=max_duration,
            )
            try:
                audio_path.unlink(missing_ok=True)
            except Exception:
                pass

        if not scored_clips:
            self._update_job(job_id, stage="moments", progress=38.0, log_line="No hype peaks found via fast scan; falling back to standard download.")
            return False

        _check_cancel()
        clip_dir = self.config.media_dir / project_id / "clips"
        clip_dir.mkdir(parents=True, exist_ok=True)
        total_clips = len(scored_clips)

        # Step 2: Download ONLY winning clip slices (with +/-30s buffer) and render directly
        for idx, c in enumerate(scored_clips):
            _check_cancel()
            clip_id = uuid.uuid4().hex[:12]
            slice_start = max(0.0, float(c["start_time"]) - buffer_sec)
            slice_end = min(duration_sec, float(c["end_time"]) + buffer_sec)
            base_pct = 40.0 + (idx / total_clips) * 55.0
            elapsed = time.time() - started
            eta = round((elapsed / max(0.05, base_pct / 100.0)) - elapsed, 1)

            self._update_job(
                job_id,
                stage="reframe",
                progress=base_pct,
                eta_sec=max(0.0, eta),
                log_line=f"Downloading slice {idx + 1}/{total_clips}: {c['title']}",
            )
            raw_slice = clip_dir / f"{clip_id}_raw.mp4"
            download_url_section(url, self.config, raw_slice, slice_start, slice_end)
            _check_cancel()

            local_start = max(0.0, float(c["start_time"]) - slice_start)
            local_end = max(local_start + 1.0, float(c["end_time"]) - slice_start)
            plan = analyze_reframe_plan(raw_slice, local_start, local_end, layout=default_frame_mode)
            out_mp4 = clip_dir / f"{clip_id}.mp4"
            assert self.config.ffmpeg_bin is not None

            self._update_job(
                job_id,
                stage="reframe",
                progress=base_pct + (25.0 / total_clips),
                log_line=f"Rendering clip {idx + 1}/{total_clips} ({default_frame_mode}): {c['title']}",
            )
            render_reframed_clip(
                video_path=raw_slice,
                output_path=out_mp4,
                plan=plan,
                ffmpeg_bin=self.config.ffmpeg_bin,
                encoder=self.hardware.selected_encoder,
                ass_path=None,
                fonts_dir=None,
                mask_bottom_subtitles=False,
            )

            edit_state = {
                "fast_url_slice": True,
                "raw_slice_path": str(raw_slice),
                "slice_offset_sec": round(slice_start, 3),
                "slice_end_sec": round(slice_end, 3),
            }
            with get_db(self.config.db_path) as conn:
                conn.execute(
                    """INSERT INTO clips (id, project_id, job_id, title, hook_text, virality_score, reason,
                       start_time, end_time, suggested_tags_json, layout, caption_preset, output_path, edit_state_json, status)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready')""",
                    (
                        clip_id,
                        project_id,
                        job_id,
                        c["title"],
                        "",
                        int(c["virality_score"]),
                        c.get("reason", ""),
                        float(c["start_time"]),
                        float(c["end_time"]),
                        json.dumps(c.get("suggested_tags", [])),
                        default_frame_mode,
                        "none",
                        str(out_mp4),
                        json.dumps(edit_state),
                    ),
                )

        self._update_job(
            job_id,
            status="completed",
            stage="captions",
            progress=100.0,
            eta_sec=0.0,
            log_line=f"Fast URL Mode complete: {len(scored_clips)} clips ready without full video download!",
        )
        return True

    def _run_pipeline(
        self,
        job_id: str,
        project_id: str,
        opts: dict[str, Any],
        cancel_flag: threading.Event,
    ) -> None:
        started = time.time()

        def _check_cancel() -> None:
            if cancel_flag.is_set():
                raise InterruptedError("Job cancelled by user.")

        try:
            # Fast URL Mode: skip full multi-hour video download for URLs
            if opts.get("source_type") == "url" and opts.get("fast_url_mode", True):
                if self._run_fast_url_pipeline(job_id, project_id, opts, started, _check_cancel):
                    return

            # Stage 1: Ingest
            self._update_job(job_id, status="running", stage="ingest", progress=5.0, log_line="Starting ingest...")
            last_ingest_pct = [0.0]

            def _on_ingest_progress(pct: float, msg: str) -> None:
                if pct - last_ingest_pct[0] >= 10.0 or pct >= 100.0:
                    last_ingest_pct[0] = pct
                    mapped = round(5.0 + (min(100.0, pct) / 100.0) * 14.0, 1)
                    self._update_job(job_id, stage="ingest", progress=mapped, log_line=msg)

            if opts.get("source_type") == "url":
                meta = ingest_url(
                    opts["source_uri"],
                    self.config,
                    project_id=project_id,
                    on_progress=_on_ingest_progress,
                )
            else:
                meta = ingest_local_file(opts["source_uri"], self.config, project_id=project_id)

            with get_db(self.config.db_path) as conn:
                conn.execute(
                    """UPDATE projects SET local_video_path=?, duration_sec=?, width=?, height=?, fps=?,
                       audio_tracks_json=?, subtitle_tracks_json=?, updated_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                       WHERE id=?""",
                    (
                        meta.video_path,
                        meta.duration_sec,
                        meta.width,
                        meta.height,
                        meta.fps,
                        json.dumps([asdict(a) for a in meta.audio_tracks]),
                        json.dumps([asdict(s) for s in meta.subtitle_tracks]),
                        project_id,
                    ),
                )
            _check_cancel()

            # Stage 2: Transcribe (or skip in Fast Music-Only mode)
            if opts.get("skip_transcription"):
                self._update_job(
                    job_id,
                    stage="transcribe",
                    progress=38.0,
                    log_line="Fast Music-Only mode: skipping speech transcription.",
                )
                from backend.pipeline.transcribe import TranscriptResult
                transcript = TranscriptResult(
                    language=opts.get("language") or "music",
                    duration_sec=meta.duration_sec,
                    backend_used="skipped-music-mode",
                    segments=[],
                )
            else:
                self._update_job(job_id, stage="transcribe", progress=20.0, log_line="Running fast transcription...")

                def _on_transcribe_progress(pct: float, msg: str) -> None:
                    mapped = round(20.0 + (min(100.0, pct) / 100.0) * 19.0, 1)
                    self._update_job(job_id, stage="transcribe", progress=mapped, log_line=msg)

                transcript = transcribe_video(
                    meta.video_path,
                    self.config,
                    self.hardware,
                    model_size=opts.get("whisper_model"),
                    language=opts.get("language") or None,
                    on_progress=_on_transcribe_progress,
                    should_cancel=cancel_flag.is_set,
                )
            with get_db(self.config.db_path) as conn:
                conn.execute(
                    "UPDATE projects SET transcript_json=? WHERE id=?",
                    (json.dumps(transcript.to_dict()), project_id),
                )
            _check_cancel()

            # Stage 3: Scenes (fast FFmpeg C-native scan)
            self._update_job(job_id, stage="scenes", progress=40.0, log_line="Detecting scene boundaries...")

            def _on_scene_progress(pct: float, msg: str) -> None:
                mapped = round(40.0 + (min(100.0, pct) / 100.0) * 14.0, 1)
                self._update_job(job_id, stage="scenes", progress=mapped, log_line=msg)

            scenes = detect_scenes(
                meta.video_path,
                on_progress=_on_scene_progress,
                ffmpeg_bin=self.config.ffmpeg_bin,
                duration_sec=meta.duration_sec,
                should_cancel=cancel_flag.is_set,
            )
            with get_db(self.config.db_path) as conn:
                for s in scenes:
                    conn.execute(
                        "INSERT INTO scenes (id, project_id, scene_index, start_time, end_time) VALUES (?, ?, ?, ?, ?)",
                        (uuid.uuid4().hex[:12], project_id, s.index, s.start_time, s.end_time),
                    )
            _check_cancel()

            # Stage 4: AI Moment Detection & Scoring
            self._update_job(job_id, stage="moments", progress=55.0, log_line="Scoring viral moments...")
            moments_res = detect_moments(
                transcript=transcript,
                scenes=scenes,
                video_duration=meta.duration_sec,
                video_path=meta.video_path,
                min_clips=int(opts.get("min_clips", 3)),
                max_clips=int(opts.get("max_clips", 8)),
                min_duration=float(opts.get("min_duration", 15.0)),
                max_duration=float(opts.get("max_duration", 60.0)),
                gemini_api_key=opts.get("gemini_api_key"),
                llm_base_url=opts.get("llm_base_url"),
                llm_model=opts.get("llm_model"),
                llm_api_key=opts.get("llm_api_key"),
                ffmpeg_bin=self.config.ffmpeg_bin,
            )
            scored_clips = moments_res["clips"]
            _check_cancel()

            # Stage 5 & 6: Clean Reframing & Render (zero captions, zero hook banners)
            default_frame_mode = str(opts.get("layout_override") or "BLUR_9_16")
            total_clips = max(1, len(scored_clips))

            for idx, c in enumerate(scored_clips):
                _check_cancel()
                clip_id = uuid.uuid4().hex[:12]
                pct = 60.0 + (idx / total_clips) * 35.0
                elapsed = time.time() - started
                eta = round((elapsed / max(0.05, pct / 100.0)) - elapsed, 1)
                layout = default_frame_mode
                self._update_job(
                    job_id,
                    stage="reframe",
                    progress=pct,
                    eta_sec=max(0.0, eta),
                    log_line=f"Rendering clip {idx + 1}/{total_clips} ({layout}): {c['title']}",
                )

                plan = analyze_reframe_plan(meta.video_path, c["start_time"], c["end_time"], layout=layout)
                clip_dir = self.config.media_dir / project_id / "clips"
                clip_dir.mkdir(parents=True, exist_ok=True)
                out_mp4 = clip_dir / f"{clip_id}.mp4"
                assert self.config.ffmpeg_bin is not None
                render_reframed_clip(
                    video_path=meta.video_path,
                    output_path=out_mp4,
                    plan=plan,
                    ffmpeg_bin=self.config.ffmpeg_bin,
                    encoder=self.hardware.selected_encoder,
                    ass_path=None,
                    fonts_dir=None,
                    mask_bottom_subtitles=False,
                )

                with get_db(self.config.db_path) as conn:
                    conn.execute(
                        """INSERT INTO clips (id, project_id, job_id, title, hook_text, virality_score, reason,
                           start_time, end_time, suggested_tags_json, layout, caption_preset, output_path, status)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ready')""",
                        (
                            clip_id,
                            project_id,
                            job_id,
                            c["title"],
                            "",
                            int(c["virality_score"]),
                            c.get("reason", ""),
                            float(c["start_time"]),
                            float(c["end_time"]),
                            json.dumps(c.get("suggested_tags", [])),
                            layout,
                            "none",
                            str(out_mp4),
                        ),
                    )

            self._update_job(
                job_id,
                status="completed",
                stage="captions",
                progress=100.0,
                eta_sec=0.0,
                log_line=f"Finished generating {len(scored_clips)} vertical clips.",
            )
        except InterruptedError:
            self._update_job(job_id, status="cancelled", eta_sec=0.0)
        except Exception as exc:
            self._update_job(
                job_id,
                status="failed",
                eta_sec=0.0,
                error_message=str(exc),
                log_line=f"ERROR: {exc}",
            )
        finally:
            self._cancel_flags.pop(job_id, None)
