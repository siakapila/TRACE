"""HTTP routes for TRACE (mounted under /api/v1)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import ValidationError

from app.core.config import ALLOWED_VIDEO_EXTENSIONS, Settings
from app.core.exceptions import ArtifactNotFoundError, InvalidVideoError, TraceError, UploadTooLargeError
from app.models.schemas import (
    AnalyticsResult,
    FrameDebugResult,
    HealthResponse,
    JobRecord,
    LiveStreamConfig,
    LiveStreamStatus,
    ProcessingConfig,
    VideoMetadata,
)
from app.services.debug_frame import inspect_frame
from app.services.jobs import JobManager
from app.services.live_stream import LiveStreamManager
from app.services.tracking import resolve_weights
from app.services.video_io import probe_video

router = APIRouter()

CHUNK = 1024 * 1024
MEDIA_TYPES = {".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json"}


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_jobs(request: Request) -> JobManager:
    return request.app.state.job_manager


def get_live(request: Request) -> LiveStreamManager:
    return request.app.state.live_manager


def _extension(filename: str | None) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise InvalidVideoError(
            f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        )
    return ext


async def _save_upload(file: UploadFile, dest: Path, max_bytes: int) -> None:
    written = 0
    with dest.open("wb") as fh:
        while chunk := await file.read(CHUNK):
            written += len(chunk)
            if written > max_bytes:
                raise UploadTooLargeError(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit")
            fh.write(chunk)
    if written == 0:
        raise InvalidVideoError("The uploaded file is empty.")


def _parse_config(raw: str | None) -> ProcessingConfig:
    if not raw:
        return ProcessingConfig()
    try:
        return ProcessingConfig.model_validate(json.loads(raw))
    except json.JSONDecodeError as exc:
        raise TraceError(f"'config' is not valid JSON: {exc.msg}") from exc
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}" for e in exc.errors())
        exc_ = TraceError(f"Invalid processing config - {details}")
        exc_.status_code = 422
        raise exc_ from exc


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    resolved = resolve_weights(settings.yolo_weights)
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.version,
        device=settings.device,
        weights=Path(resolved).name,
        weights_available=Path(resolved).exists(),
    )


@router.post("/jobs", response_model=JobRecord, status_code=status.HTTP_202_ACCEPTED, tags=["jobs"])
async def create_job(
    file: UploadFile = File(..., description="MP4, AVI or MOV video"),
    config: str | None = Form(None, description="ProcessingConfig as a JSON string"),
    settings: Settings = Depends(get_settings),
    jobs: JobManager = Depends(get_jobs),
) -> JobRecord:
    """Upload a video and start asynchronous analysis. Poll `GET /jobs/{id}` for progress."""
    ext = _extension(file.filename)
    cfg = _parse_config(config)
    job_id, job_dir = jobs.new_job_dir()
    video_path = job_dir / f"input{ext}"
    try:
        await _save_upload(file, video_path, settings.max_upload_bytes)
        metadata = probe_video(video_path, file.filename)
    except Exception:
        jobs.discard(job_id)
        raise
    return jobs.submit(job_id, video_path, file.filename or video_path.name, metadata, cfg)


@router.post("/videos/inspect", response_model=VideoMetadata, tags=["videos"])
async def inspect_video(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    jobs: JobManager = Depends(get_jobs),
) -> VideoMetadata:
    """Validate a video and return its metadata without processing it."""
    ext = _extension(file.filename)
    job_id, job_dir = jobs.new_job_dir()
    try:
        path = job_dir / f"inspect{ext}"
        await _save_upload(file, path, settings.max_upload_bytes)
        return probe_video(path, file.filename)
    finally:
        jobs.discard(job_id)


@router.get("/jobs", response_model=list[JobRecord], tags=["jobs"])
def list_jobs(jobs: JobManager = Depends(get_jobs)) -> list[JobRecord]:
    return jobs.list()


@router.get("/jobs/{job_id}", response_model=JobRecord, tags=["jobs"])
def get_job(job_id: str, jobs: JobManager = Depends(get_jobs)) -> JobRecord:
    return jobs.get(job_id)


@router.get("/jobs/{job_id}/results", response_model=AnalyticsResult, tags=["jobs"])
def get_results(job_id: str, jobs: JobManager = Depends(get_jobs)) -> AnalyticsResult:
    return jobs.results(job_id)


@router.get("/jobs/{job_id}/artifacts/{name}", tags=["jobs"])
def get_artifact(job_id: str, name: str, jobs: JobManager = Depends(get_jobs)) -> FileResponse:
    """Download an artefact: annotated_video, heatmap, trajectories, background, results."""
    path = jobs.artifact_path(job_id, name)
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix, "application/octet-stream"),
                        filename=f"trace_{job_id}_{path.name}")


@router.get("/jobs/{job_id}/debug/frame", response_model=FrameDebugResult, tags=["jobs"])
def debug_job_frame(
    job_id: str,
    time_s: float | None = Query(None, ge=0.0, description="Timestamp in seconds to inspect"),
    frame: int | None = Query(None, ge=0, description="Exact 0-based frame index to inspect"),
    confidence: float | None = Query(None, ge=0.05, le=0.95),
    iou: float | None = Query(None, ge=0.1, le=0.95),
    imgsz: int | None = Query(None, ge=320, le=1280),
    jobs: JobManager = Depends(get_jobs),
) -> FrameDebugResult:
    """Compare raw YOLO person detections vs. active ByteTrack tracks on a specific frame."""
    record = jobs.get(job_id)
    base_cfg = record.config or ProcessingConfig()
    overrides = {}
    if confidence is not None:
        overrides["confidence"] = confidence
    if iou is not None:
        overrides["iou"] = iou
    if imgsz is not None:
        overrides["imgsz"] = imgsz
    cfg = base_cfg.model_copy(update={**overrides, "detection_mode": "person_only"})
    video_path = jobs.input_video_path(job_id)
    return inspect_frame(
        video_path=video_path,
        job_id=job_id,
        tracker_factory=jobs.analyzer.tracker_factory,
        config=cfg,
        frame_index=frame,
        time_s=time_s,
    )


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["jobs"])
def delete_job(job_id: str, jobs: JobManager = Depends(get_jobs)) -> None:
    jobs.delete(job_id)


# --------------------------------------------------------------------------- #
# Live RTSP / Real-time monitoring
# --------------------------------------------------------------------------- #
@router.post("/live/start", response_model=LiveStreamStatus, tags=["live"])
def start_live_stream(
    config: LiveStreamConfig,
    live: LiveStreamManager = Depends(get_live),
) -> LiveStreamStatus:
    """Start real-time YOLO + ByteTrack monitoring on an RTSP URL or simulated feed."""
    return live.start(config)


@router.post("/live/stop", response_model=LiveStreamStatus, tags=["live"])
def stop_live_stream(live: LiveStreamManager = Depends(get_live)) -> LiveStreamStatus:
    """Stop active live stream monitoring."""
    return live.stop()


@router.get("/live/status", response_model=LiveStreamStatus, tags=["live"])
def live_stream_status(live: LiveStreamManager = Depends(get_live)) -> LiveStreamStatus:
    """Return current live counts, FPS, class breakdown, alerts and rolling history."""
    return live.status()


@router.get("/live/frame.jpg", tags=["live"])
def live_stream_frame(live: LiveStreamManager = Depends(get_live)) -> Response:
    """Return the latest annotated JPEG frame from the active live stream."""
    frame = live.latest_frame()
    if frame is None:
        raise ArtifactNotFoundError("No live frame available yet.")
    return Response(content=frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/live/stream.mjpg", tags=["live"])
def live_stream_mjpeg(live: LiveStreamManager = Depends(get_live)) -> StreamingResponse:
    """Continuous MJPEG stream of annotated live frames."""
    return StreamingResponse(live.mjpeg_stream(), media_type="multipart/x-mixed-replace; boundary=frame")
