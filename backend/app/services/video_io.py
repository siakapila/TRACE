"""Video validation, background-plate estimation and H.264 export helpers."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from app.core.config import ALLOWED_VIDEO_EXTENSIONS
from app.core.exceptions import InvalidVideoError
from app.models.schemas import VideoMetadata

logger = logging.getLogger(__name__)

DEFAULT_FPS = 25.0


def _fourcc_to_str(value: float) -> str | None:
    code = int(value)
    if code <= 0:
        return None
    chars = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return chars.strip("\x00 ") or None


def probe_video(path: Path, filename: str | None = None) -> VideoMetadata:
    """Validate that ``path`` is a decodable video and return its metadata.

    Raises :class:`InvalidVideoError` with a human-readable reason otherwise.
    """
    path = Path(path)
    filename = filename or path.name
    if path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
        raise InvalidVideoError(
            f"Unsupported file type '{path.suffix}'. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        )
    if not path.exists() or path.stat().st_size == 0:
        raise InvalidVideoError("The uploaded file is empty.")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise InvalidVideoError("The file could not be opened as a video (corrupt or unsupported codec).")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise InvalidVideoError("No frames could be decoded from the video.")
        height, width = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps_estimated = False
        if not (0.5 < fps < 1000):
            fps, fps_estimated = DEFAULT_FPS, True
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_count = frame_count if frame_count > 0 else None
        codec = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
    finally:
        cap.release()

    return VideoMetadata(
        filename=filename,
        width=width,
        height=height,
        fps=round(fps, 3),
        frame_count=frame_count,
        duration_s=round(frame_count / fps, 3) if frame_count else None,
        codec=codec,
        fps_estimated=fps_estimated,
    )


class BackgroundSampler:
    """Collects evenly spaced frames and returns their per-pixel median.

    Moving people are present in only a few samples at any pixel, so the median
    yields a clean "empty scene" plate for heatmap and trajectory renders.
    """

    def __init__(self, total_frames: int | None, max_samples: int = 25, max_width: int = 640) -> None:
        self.interval = max(1, (total_frames or 750) // max_samples)
        self.max_samples = max_samples
        self.max_width = max_width
        self._frames: list[np.ndarray] = []
        self._size: tuple[int, int] | None = None

    def offer(self, frame_index: int, frame: np.ndarray) -> None:
        if len(self._frames) >= self.max_samples or frame_index % self.interval:
            return
        h, w = frame.shape[:2]
        self._size = (w, h)
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        self._frames.append(frame.copy())

    def plate(self) -> np.ndarray | None:
        if not self._frames or self._size is None:
            return None
        median = np.median(np.stack(self._frames), axis=0).astype(np.uint8)
        return cv2.resize(median, self._size, interpolation=cv2.INTER_LINEAR)


def get_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # pragma: no cover - depends on environment
        return shutil.which("ffmpeg")


def transcode_to_h264(src: Path, dst: Path) -> bool:
    """Re-encode to browser-playable H.264 MP4. Returns False on failure.

    OpenCV's pip wheels can only reliably write MPEG-4 Part 2 ('mp4v'), which
    browsers do not play, so we post-process with ffmpeg when available.
    """
    ffmpeg = get_ffmpeg()
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=3600)
        return dst.exists() and dst.stat().st_size > 0
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("H.264 transcode failed: %s", exc)
        return False
