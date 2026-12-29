"""Application configuration.

All settings can be overridden with environment variables prefixed ``TRACE_``
(for example ``TRACE_DEVICE=cuda``) or via a ``.env`` file in the project root.
"""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov")


def _default_data_dir() -> Path:
    """Prefer `<repo>/outputs`, falling back to temp dir on read-only cloud mounts."""
    candidate = PROJECT_ROOT / "outputs"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return candidate
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "trace_outputs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TRACE_",
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )

    app_name: str = "TRACE"
    version: str = "0.1.0"

    # Storage
    data_dir: Path = _default_data_dir()

    # Inference
    yolo_weights: str = str(PROJECT_ROOT / "weights" / "yolo11n.pt")
    yolo_world_weights: str = str(PROJECT_ROOT / "weights" / "yolov8s-worldv2.pt")
    device: str = "cpu"
    tracker_config: str = "bytetrack.yaml"

    # API limits
    max_upload_mb: int = 500
    max_concurrent_jobs: int = 1
    cors_origins: list[str] = ["*"]

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


# Ensure Ultralytics stores config in a writable directory (avoids cloud/sandbox warnings).
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "ultralytics"))


@lru_cache
def get_settings() -> Settings:
    return Settings()
