"""FastAPI application factory.

Run with:  uvicorn app.main:app --app-dir backend --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.exceptions import TraceError
from app.core.logging import configure_logging
from app.models.schemas import ProcessingConfig
from app.services.jobs import JobManager
from app.services.live_stream import LiveStreamManager
from app.services.pipeline import VideoAnalyzer
from app.services.tracking import YoloByteTracker

logger = logging.getLogger(__name__)


def build_job_manager(settings: Settings) -> JobManager:
    def tracker_factory(config: ProcessingConfig, fps: float) -> YoloByteTracker:
        if config.detection_mode == "open_vocab":
            return YoloByteTracker(
                weights=settings.yolo_world_weights,
                confidence=config.confidence,
                iou=config.iou,
                imgsz=config.imgsz,
                device=settings.device,
                tracker_config=settings.tracker_config,
                fps=fps,
                open_vocab_classes=config.active_classes(),
            )
        return YoloByteTracker(
            weights=settings.yolo_weights,
            confidence=config.confidence,
            iou=config.iou,
            imgsz=config.imgsz,
            device=settings.device,
            tracker_config=settings.tracker_config,
            class_ids=config.active_class_ids(),
            fps=fps,
        )

    analyzer = VideoAnalyzer(tracker_factory, device=settings.device)
    return JobManager(settings.jobs_dir, analyzer, max_workers=settings.max_concurrent_jobs)


def create_app(settings: Settings | None = None, job_manager: JobManager | None = None) -> FastAPI:
    configure_logging()
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.job_manager = job_manager or build_job_manager(settings)
        app.state.live_manager = LiveStreamManager(app.state.job_manager.analyzer.tracker_factory)
        logger.info("TRACE API ready (device=%s, data=%s)", settings.device, settings.data_dir)
        yield
        app.state.live_manager.stop()
        app.state.job_manager.shutdown()

    app = FastAPI(
        title="TRACE API",
        version=settings.version,
        description="Intelligent video tracking and spatial analytics: people detection, "
        "ByteTrack tracking, line counting, occupancy zones and heatmaps.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
    )

    @app.exception_handler(TraceError)
    async def _trace_error(_: Request, exc: TraceError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {"app": "TRACE", "docs": "/docs", "api": "/api/v1"}

    app.include_router(router, prefix="/api/v1")
    return app


app = create_app()
