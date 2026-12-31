"""
FastAPI Web Application for 3D Eye Gaze Video Analysis.
Handles arbitrary video uploads, background frame-by-frame processing jobs,
live progress polling, streaming playback, and MP4 downloads.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
import uuid
from typing import Any, Dict, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .conversation import analyze_conversation
from .database import SessionStore
from .gaze_engine import GazeConfig, ensure_model
from .intelligence import compute_baseline_deviations
from .object_detector import ensure_object_model
from .video_processor import process_video
from .youtube_service import (
    download_youtube_clip,
    get_youtube_info,
    is_youtube_url,
    stream_youtube_gaze_mjpeg,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}

app = FastAPI(title="3D Eye Gaze Projection Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job registry + SQLite session store
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
SESSION_STORE = SessionStore()


@app.on_event("startup")
def _startup() -> None:
    # Ensure MediaPipe face_landmarker.task is ready before first upload
    ensure_model()


def _run_job(
    job_id: str,
    input_path: str,
    output_path: str,
    config: GazeConfig,
    max_dimension: int,
) -> None:
    def on_progress(current: int, total: int, stage: str) -> None:
        pct = min(99.0, (current / max(1, total)) * 92.0) if stage == "analyzing" else (96.0 if stage == "encoding" else 100.0)
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["frame"] = current
                JOBS[job_id]["total_frames"] = total
                JOBS[job_id]["stage"] = stage
                JOBS[job_id]["progress"] = round(pct, 1)

    try:
        stats = process_video(
            input_path=input_path,
            output_path=output_path,
            config=config,
            max_dimension=max_dimension,
            progress_cb=on_progress,
        )
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["stage"] = "done"
            JOBS[job_id]["progress"] = 100.0
            JOBS[job_id]["stats"] = stats
            JOBS[job_id]["video_url"] = f"/api/jobs/{job_id}/video"
            JOBS[job_id]["download_url"] = f"/api/jobs/{job_id}/download"
            JOBS[job_id]["json_url"] = f"/api/jobs/{job_id}/export/json"
            JOBS[job_id]["csv_url"] = f"/api/jobs/{job_id}/export/csv"
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)


@app.post("/api/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    max_faces: int = Form(10),
    smoothing: float = Form(0.55),
    eye_sensitivity: float = Form(1.15),
    inference_fps: float = Form(20.0),
    glow_intensity: float = Form(0.9),
    max_dimension: int = Form(1280),
    beam_style: str = Form("astra"),
    show_all_faces: bool = Form(True),
    show_eye_inset: bool = Form(True),
    show_hud: bool = Form(True),
    show_depth_rings: bool = Form(True),
    show_reticle: bool = Form(True),
    enable_objects: bool = Form(True),
    show_heatmap: bool = Form(False),
):
    filename = file.filename or "upload.mp4"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    job_id = uuid.uuid4().hex[:12]
    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in os.path.splitext(filename)[0])[:48] or "video"
    input_path = os.path.join(UPLOAD_DIR, f"{job_id}_{safe_stem}{ext}")
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}_{safe_stem}_gaze3d.mp4")

    with open(input_path, "wb") as dst:
        shutil.copyfileobj(file.file, dst)

    cfg = GazeConfig(
        inference_fps=max(0.0, min(60.0, inference_fps)),
        max_faces=max(1, min(12, max_faces)),
        smoothing=max(0.0, min(0.9, smoothing)),
        eye_sensitivity=max(0.3, min(2.0, eye_sensitivity)),
        glow_intensity=max(0.2, min(2.0, glow_intensity)),
        beam_style=beam_style if beam_style in ("astra", "straight", "cone") else "astra",
        show_all_faces=show_all_faces,
        show_eye_inset=show_eye_inset,
        show_hud=show_hud,
        show_depth_rings=show_depth_rings,
        show_reticle=show_reticle,
        enable_objects=enable_objects,
        show_heatmap=show_heatmap,
    )

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": filename,
            "status": "processing",
            "stage": "queued",
            "progress": 0.0,
            "frame": 0,
            "total_frames": 0,
            "input_path": input_path,
            "output_path": output_path,
            "stats": None,
            "error": None,
        }

    worker = threading.Thread(
        target=_run_job,
        args=(job_id, input_path, output_path, cfg, max(480, min(1920, max_dimension))),
        daemon=True,
    )
    worker.start()

    return JSONResponse({"job_id": job_id, "status": "processing"})


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": job["job_id"],
            "filename": job["filename"],
            "status": job["status"],
            "stage": job["stage"],
            "progress": job["progress"],
            "frame": job["frame"],
            "total_frames": job["total_frames"],
            "stats": job["stats"],
            "error": job["error"],
            "video_url": job.get("video_url"),
            "download_url": job.get("download_url"),
            "json_url": job.get("json_url"),
            "csv_url": job.get("csv_url"),
        }


@app.get("/api/jobs/{job_id}/video")
def stream_output_video(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or job["status"] != "completed" or not os.path.isfile(job["output_path"]):
        raise HTTPException(status_code=404, detail="Processed video not ready")
    return FileResponse(job["output_path"], media_type="video/mp4")


@app.get("/api/jobs/{job_id}/download")
def download_output_video(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or job["status"] != "completed" or not os.path.isfile(job["output_path"]):
        raise HTTPException(status_code=404, detail="Processed video not ready")
    out_name = os.path.basename(job["output_path"])
    return FileResponse(
        job["output_path"],
        media_type="video/mp4",
        filename=out_name,
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )


@app.get("/api/youtube/info")
def youtube_info(url: str = Query(..., description="YouTube video URL")):
    try:
        return get_youtube_info(url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not load YouTube video: {exc}")


@app.get("/api/youtube/live")
def youtube_live_stream(
    url: str = Query(...),
    start_sec: float = Query(0.0),
    max_faces: int = Query(10),
    smoothing: float = Query(0.55),
    eye_sensitivity: float = Query(1.15),
    glow_intensity: float = Query(0.9),
    beam_style: str = Query("astra"),
    show_all_faces: bool = Query(True),
    show_eye_inset: bool = Query(True),
    show_hud: bool = Query(True),
    show_depth_rings: bool = Query(False),
    show_reticle: bool = Query(True),
    enable_objects: bool = Query(False),
    show_heatmap: bool = Query(False),
):
    if not is_youtube_url(url):
        raise HTTPException(status_code=400, detail="Invalid YouTube URL.")

    cfg = GazeConfig(
        max_faces=max(1, min(12, max_faces)),
        smoothing=max(0.0, min(0.9, smoothing)),
        eye_sensitivity=max(0.3, min(2.0, eye_sensitivity)),
        glow_intensity=max(0.2, min(2.0, glow_intensity)),
        beam_style=beam_style if beam_style in ("astra", "straight", "cone") else "astra",
        show_all_faces=show_all_faces,
        show_eye_inset=show_eye_inset,
        show_hud=show_hud,
        show_depth_rings=show_depth_rings,
        show_reticle=show_reticle,
        enable_objects=enable_objects,
        show_heatmap=show_heatmap,
    )

    try:
        gen = stream_youtube_gaze_mjpeg(
            url=url,
            config=cfg,
            start_sec=max(0.0, start_sec),
            max_width=854,
            target_fps=15,
        )
        # The generator performs extraction and decoding lazily. Obtain the
        # first frame before sending HTTP headers so failures return JSON.
        first = next(gen)
        def frames():
            try:
                yield first
                yield from gen
            finally:
                gen.close()
        return StreamingResponse(
            frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    except Exception as exc:
        detail = re.sub(r"https?://\S+", "[URL]", str(exc))
        raise HTTPException(status_code=502, detail=f"Live stream failed: {detail[:500]}")


def _run_youtube_job(
    job_id: str,
    url: str,
    start_sec: float,
    duration_sec: Optional[float],
    output_path: str,
    config: GazeConfig,
    max_dimension: int,
) -> None:
    def on_dl_progress(dl_pct: float, _stage: str) -> None:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["stage"] = "downloading"
                JOBS[job_id]["progress"] = round(dl_pct * 0.25, 1)

    def on_proc_progress(current: int, total: int, stage: str) -> None:
        if stage == "analyzing":
            pct = 25.0 + (current / max(1, total)) * 67.0
        elif stage == "encoding":
            pct = 96.0
        else:
            pct = 100.0
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["frame"] = current
                JOBS[job_id]["total_frames"] = total
                JOBS[job_id]["stage"] = stage
                JOBS[job_id]["progress"] = round(min(99.5, pct), 1)

    try:
        dl_target = os.path.join(UPLOAD_DIR, f"{job_id}_youtube.mp4")
        downloaded_path, meta = download_youtube_clip(
            url=url,
            output_path=dl_target,
            start_sec=start_sec,
            duration_sec=duration_sec,
            max_height=min(1080, max(480, max_dimension)),
            progress_cb=on_dl_progress,
        )
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["filename"] = f"{meta.get('title', 'youtube_video')}.mp4"
                JOBS[job_id]["input_path"] = downloaded_path

        stats = process_video(
            input_path=downloaded_path,
            output_path=output_path,
            config=config,
            max_dimension=max_dimension,
            progress_cb=on_proc_progress,
        )
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["stage"] = "done"
            JOBS[job_id]["progress"] = 100.0
            JOBS[job_id]["stats"] = stats
            JOBS[job_id]["video_url"] = f"/api/jobs/{job_id}/video"
            JOBS[job_id]["download_url"] = f"/api/jobs/{job_id}/download"
            JOBS[job_id]["json_url"] = f"/api/jobs/{job_id}/export/json"
            JOBS[job_id]["csv_url"] = f"/api/jobs/{job_id}/export/csv"
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(exc)


@app.post("/api/youtube/analyze")
async def analyze_youtube(
    url: str = Form(...),
    start_sec: float = Form(0.0),
    duration_sec: float = Form(30.0),
    max_faces: int = Form(10),
    smoothing: float = Form(0.55),
    eye_sensitivity: float = Form(1.15),
    inference_fps: float = Form(20.0),
    glow_intensity: float = Form(0.9),
    max_dimension: int = Form(720),
    beam_style: str = Form("astra"),
    show_all_faces: bool = Form(True),
    show_eye_inset: bool = Form(True),
    show_hud: bool = Form(True),
    show_depth_rings: bool = Form(True),
    show_reticle: bool = Form(True),
    enable_objects: bool = Form(True),
    show_heatmap: bool = Form(False),
):
    if not is_youtube_url(url):
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid YouTube URL (youtube.com/watch, youtu.be, or youtube.com/shorts).",
        )

    job_id = uuid.uuid4().hex[:12]
    output_path = os.path.join(OUTPUT_DIR, f"{job_id}_youtube_gaze3d.mp4")

    cfg = GazeConfig(
        inference_fps=max(0.0, min(60.0, inference_fps)),
        max_faces=max(1, min(12, max_faces)),
        smoothing=max(0.0, min(0.9, smoothing)),
        eye_sensitivity=max(0.3, min(2.0, eye_sensitivity)),
        glow_intensity=max(0.2, min(2.0, glow_intensity)),
        beam_style=beam_style if beam_style in ("astra", "straight", "cone") else "astra",
        show_all_faces=show_all_faces,
        show_eye_inset=show_eye_inset,
        show_hud=show_hud,
        show_depth_rings=show_depth_rings,
        show_reticle=show_reticle,
        enable_objects=enable_objects,
        show_heatmap=show_heatmap,
    )

    dur = float(duration_sec) if duration_sec and duration_sec > 0 else None

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": "youtube_video.mp4",
            "status": "processing",
            "stage": "downloading",
            "progress": 1.0,
            "frame": 0,
            "total_frames": 0,
            "input_path": "",
            "output_path": output_path,
            "stats": None,
            "error": None,
        }

    worker = threading.Thread(
        target=_run_youtube_job,
        args=(job_id, url.strip(), max(0.0, start_sec), dur, output_path, cfg, max(480, min(1920, max_dimension))),
        daemon=True,
    )
    worker.start()

    return JSONResponse({"job_id": job_id, "status": "processing"})


@app.get("/api/jobs/{job_id}/export/json")
def export_job_json(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    json_path = job["stats"].get("json_path") if (job and job.get("stats")) else None
    if not json_path or not os.path.isfile(json_path):
        raise HTTPException(status_code=404, detail="JSON report not ready")
    name = os.path.basename(json_path)
    return FileResponse(json_path, media_type="application/json", filename=name)


@app.get("/api/jobs/{job_id}/export/csv")
def export_job_csv(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    csv_path = job["stats"].get("csv_path") if (job and job.get("stats")) else None
    if not csv_path or not os.path.isfile(csv_path):
        raise HTTPException(status_code=404, detail="CSV report not ready")
    name = os.path.basename(csv_path)
    return FileResponse(csv_path, media_type="text/csv", filename=name)


@app.get("/api/model/face_landmarker.task")
def serve_face_landmarker_model():
    model_path = ensure_model()
    return FileResponse(model_path, media_type="application/octet-stream")


@app.get("/api/model/efficientdet_lite0.tflite")
def serve_object_detector_model():
    model_path = ensure_object_model()
    return FileResponse(model_path, media_type="application/octet-stream")


@app.post("/api/intelligence/analyze")
def analyze_multimodal_intelligence(payload: Dict[str, Any] = Body(...)):
    """Run personal baseline deviation + conversation intelligence + A/B/C/D inconsistency research."""
    turns = payload.get("transcript") or []
    visual_events = payload.get("events") or []
    baseline_res = compute_baseline_deviations(visual_events)
    conv_res = analyze_conversation(turns, visual_deviations=baseline_res.get("deviations"))
    return {
        "baseline": baseline_res,
        "conversation": conv_res,
    }


@app.post("/api/sessions")
def save_intelligence_session(payload: Dict[str, Any] = Body(...)):
    """Save an analyzed session to SQLite (strictly requires explicit consent=true)."""
    if not payload.get("consent_given"):
        raise HTTPException(
            status_code=400,
            detail="Explicit user consent (consent_given: true) is required before saving session data.",
        )
    sid = str(payload.get("session_id") or uuid.uuid4().hex[:12])
    saved = SESSION_STORE.save_session(
        session_id=sid,
        title=str(payload.get("title") or "Live Session"),
        source=str(payload.get("source") or "webcam_live"),
        duration_sec=float(payload.get("duration_sec") or 0.0),
        consent_given=True,
        summary=payload.get("summary") or {},
        transcript=payload.get("transcript") or [],
        findings=payload.get("findings") or [],
        events=payload.get("events") or [],
    )
    return saved


@app.get("/api/sessions")
def list_saved_sessions():
    return {"sessions": SESSION_STORE.list_sessions()}


@app.get("/api/sessions/{session_id}")
def get_saved_session(session_id: str):
    session = SESSION_STORE.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@app.delete("/api/sessions/{session_id}")
def delete_saved_session(session_id: str):
    deleted = SESSION_STORE.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True, "session_id": session_id}


@app.get("/api/health")
def health():
    return {"status": "ok"}


app.mount("/assets/vision", StaticFiles(directory=os.path.join(BASE_DIR, "extension", "vendor")), name="vision")
app.mount("/assets/anatomy", StaticFiles(directory=os.path.join(BASE_DIR, "extension", "anatomy")), name="anatomy")

if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
