"""Real-time RTSP / IP camera monitoring service.

Reuses TRACE's exact ``YoloByteTracker``, ``TrajectoryStore`` and ``Annotator``
pipeline on live streams:
  - Any standard RTSP URL (``rtsp://...``, e.g., MediaMTX + FFmpeg simulator or real IP CCTV)
  - Built-in ``simulated`` mode: automatically connects to a local MediaMTX RTSP
    stream at ``rtsp://127.0.0.1:8554/trace`` when running, or falls back cleanly
    to real-time looping playback of ``sample_videos/vtest.avi`` (downloading it
    once if absent) so live monitoring works everywhere including cloud hosts.

All metrics are computed strictly from live YOLO + ByteTrack outputs.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
import urllib.request
from collections import Counter, deque
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from app.core.config import PROJECT_ROOT
from app.core.exceptions import TraceError
from app.models.schemas import (
    AlertEvent,
    LiveHistoryPoint,
    LiveStreamConfig,
    LiveStreamStatus,
    is_alert_class,
)
from app.services.annotator import Annotator
from app.services.pipeline import TrackerFactory
from app.services.tracking import PERSON_CLASS_ID
from app.services.trajectories import TrajectoryStore

logger = logging.getLogger(__name__)

DEFAULT_RTSP_SIM_URL = "rtsp://127.0.0.1:8554/trace"
SAMPLE_VIDEO_PATH = PROJECT_ROOT / "sample_videos" / "vtest.avi"
SAMPLE_VIDEO_URL = "https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi"


def _ensure_sample_video() -> Path:
    if SAMPLE_VIDEO_PATH.exists() and SAMPLE_VIDEO_PATH.stat().st_size > 0:
        return SAMPLE_VIDEO_PATH
    cached = Path(tempfile.gettempdir()) / "trace_vtest.avi"
    if cached.exists() and cached.stat().st_size > 0:
        return cached
    logger.info("Downloading sample pedestrian clip for simulated live feed...")
    with urllib.request.urlopen(SAMPLE_VIDEO_URL, timeout=60) as resp:
        cached.write_bytes(resp.read())
    return cached


def _open_rtsp_capture(url: str) -> cv2.VideoCapture:
    # Prefer TCP transport for reliable RTSP delivery with MediaMTX & IP cameras.
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;4000000")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def _probe_rtsp(url: str, timeout_s: float = 2.5) -> bool:
    """Quick TCP reachability check before handing an RTSP URL to OpenCV."""
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url)
    host = parsed.hostname
    port = parsed.port or 554
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


class LiveStreamManager:
    """Manages a single real-time RTSP / simulated camera monitoring session."""

    def __init__(self, tracker_factory: TrackerFactory) -> None:
        self._tracker_factory = tracker_factory
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
        self._status = LiveStreamStatus(running=False, state="idle")

    def start(self, config: LiveStreamConfig) -> LiveStreamStatus:
        self.stop()
        source_raw = config.source.strip()
        if source_raw.lower() != "simulated" and not source_raw.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise TraceError("Stream source must be 'simulated' or an RTSP / HTTP stream URL (e.g. rtsp://...).")

        self._stop_event.clear()
        with self._lock:
            self._latest_jpeg = None
            self._frame_seq = 0
            self._status = LiveStreamStatus(
                running=True,
                state="connecting",
                source=source_raw,
                detection_mode=config.detection_mode,
                classes=config.to_processing_config().active_classes(),
            )
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(config,),
            name="trace-live-stream",
            daemon=True,
        )
        self._thread.start()
        return self.status()

    def stop(self) -> LiveStreamStatus:
        self._stop_event.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=4.0)
        self._thread = None
        with self._lock:
            self._status = self._status.model_copy(update={"running": False, "state": "idle"})
            return self._status

    def status(self) -> LiveStreamStatus:
        with self._lock:
            return self._status.model_copy(deep=True)

    def latest_frame(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def mjpeg_stream(self) -> Iterator[bytes]:
        """Yield MJPEG frames suitable for FastAPI StreamingResponse."""
        last_seq = -1
        while not self._stop_event.is_set():
            with self._lock:
                seq = self._frame_seq
                frame = self._latest_jpeg
                running = self._status.running
            if not running and frame is None:
                break
            if frame is not None and seq != last_seq:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            else:
                time.sleep(0.05)

    # ------------------------------------------------------------------ worker
    def _resolve_source(self, source_raw: str) -> tuple[str, str, bool]:
        """Return ``(capture_target, source_kind, is_looping_file)``."""
        if source_raw.lower() == "simulated":
            if _probe_rtsp(DEFAULT_RTSP_SIM_URL, timeout_s=0.6):
                return DEFAULT_RTSP_SIM_URL, "rtsp (simulated MediaMTX)", False
            return str(_ensure_sample_video()), "simulated live feed (real-time loop)", True
        return source_raw, "rtsp", False

    def _run_loop(self, config: LiveStreamConfig) -> None:
        proc_cfg = config.to_processing_config()
        try:
            target, kind, is_file = self._resolve_source(config.source.strip())
            with self._lock:
                self._status = self._status.model_copy(update={"source": target, "source_kind": kind})

            if not is_file and target.lower().startswith(("rtsp://", "rtsps://")):
                if not _probe_rtsp(target, timeout_s=4.0):
                    raise RuntimeError(f"Cannot connect to RTSP endpoint '{target}'. Verify the camera or MediaMTX server is running.")

            cap = cv2.VideoCapture(target) if is_file else _open_rtsp_capture(target)
            if not cap.isOpened():
                raise RuntimeError(f"OpenCV could not open live stream '{target}'.")

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not (1.0 <= src_fps <= 120.0):
                src_fps = 15.0

            tracker = self._tracker_factory(proc_cfg, src_fps)
            trajectories = TrajectoryStore()
            total_classes: Counter[str] = Counter()
            recent_alerts: deque[AlertEvent] = deque(maxlen=40)
            history: deque[LiveHistoryPoint] = deque(maxlen=120)
            fps_window: deque[float] = deque(maxlen=15)

            annotator: Annotator | None = None
            started = time.perf_counter()
            frame_idx = 0
            peak_people = 0
            consecutive_failures = 0

            with self._lock:
                self._status = self._status.model_copy(
                    update={"state": "running", "model": getattr(tracker, "name", type(tracker).__name__)}
                )

            try:
                while not self._stop_event.is_set():
                    t_frame_start = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                            if not ok or frame is None:
                                break
                        else:
                            consecutive_failures += 1
                            if consecutive_failures == 1:
                                with self._lock:
                                    self._status = self._status.model_copy(update={"state": "reconnecting"})
                            if consecutive_failures > 20:
                                raise RuntimeError("Lost connection to RTSP stream.")
                            time.sleep(0.2)
                            cap.release()
                            cap = _open_rtsp_capture(target)
                            continue
                    consecutive_failures = 0

                    h, w = frame.shape[:2]
                    if annotator is None or annotator.width != w or annotator.height != h:
                        annotator = Annotator(w, h)

                    elapsed = time.perf_counter() - started
                    detections = tracker.update(frame)
                    raw_people = getattr(tracker, "last_raw_people", None)
                    untracked_people = getattr(tracker, "last_untracked_people", [])

                    person_dets = [d for d in detections if d.class_id == PERSON_CLASS_ID and d.track_id is not None]
                    raw_count = len(raw_people) if raw_people is not None else len(person_dets)
                    trajectories.update(frame_idx, elapsed, person_dets)
                    confirmed_count = len(trajectories.confirmed_ids(proc_cfg.min_track_frames))

                    frame_cls = Counter(d.class_name for d in detections)
                    total_classes.update(frame_cls)
                    peak_people = max(peak_people, len(person_dets))

                    for d in detections:
                        if is_alert_class(d.class_name):
                            recent_alerts.appendleft(
                                AlertEvent(
                                    class_name=d.class_name,
                                    frame=frame_idx,
                                    time_s=round(elapsed, 2),
                                    confidence=round(d.confidence, 3),
                                    bbox=[round(v, 1) for v in d.bbox],
                                )
                            )

                    # Annotate live frame with boxes, class labels, confidence scores & tracking IDs
                    trails = {
                        d.track_id: trajectories.recent_points(d.track_id, proc_cfg.trail_length)
                        for d in person_dets
                        if d.track_id is not None
                    }
                    if proc_cfg.show_raw_detections and untracked_people:
                        annotator.draw_raw_detections(frame, untracked_people)
                    annotator.draw_tracks(frame, detections, trails)

                    dt_frame = max(1e-3, time.perf_counter() - t_frame_start)
                    fps_window.append(1.0 / dt_frame)
                    live_fps = sum(fps_window) / len(fps_window)

                    hud = [
                        ("LIVE", f"{live_fps:4.1f} fps"),
                        ("People", str(len(person_dets))),
                        ("Tracked", str(confirmed_count)),
                    ]
                    if proc_cfg.detection_mode in ("multi_class", "open_vocab"):
                        hud.append(("Other", str(len(detections) - len(person_dets))))
                    annotator.draw_hud(frame, hud)

                    # Encode annotated frame as JPEG for live dashboard display
                    disp = frame
                    if w > 1280:
                        disp = cv2.resize(frame, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_AREA)
                    ok_enc, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if ok_enc:
                        jpeg_bytes = buf.tobytes()
                        history.append(
                            LiveHistoryPoint(time_s=round(elapsed, 1), people=len(person_dets), raw_people=raw_count)
                        )
                        with self._lock:
                            self._latest_jpeg = jpeg_bytes
                            self._frame_seq += 1
                            self._status = LiveStreamStatus(
                                running=True,
                                state="running",
                                source=target,
                                source_kind=kind,
                                model=getattr(tracker, "name", type(tracker).__name__),
                                detection_mode=proc_cfg.detection_mode,
                                classes=proc_cfg.active_classes(),
                                people_in_frame=len(person_dets),
                                raw_people_in_frame=raw_count,
                                confirmed_people=confirmed_count,
                                unique_track_ids=len(trajectories),
                                peak_people=peak_people,
                                fps=round(live_fps, 1),
                                frames_processed=frame_idx + 1,
                                uptime_s=round(elapsed, 1),
                                current_classes=dict(frame_cls),
                                total_class_detections=dict(total_classes),
                                recent_alerts=list(recent_alerts)[:20],
                                history=list(history),
                            )

                    frame_idx += 1
                    # Pace looping demo files to roughly real-time so CPU isn't pegged needlessly
                    if is_file:
                        target_dt = 1.0 / min(src_fps, 12.0)
                        rem = target_dt - (time.perf_counter() - t_frame_start)
                        if rem > 0.005:
                            self._stop_event.wait(rem)
            finally:
                cap.release()
        except Exception as exc:
            logger.exception("Live stream error")
            with self._lock:
                self._status = self._status.model_copy(
                    update={"running": False, "state": "error", "error": str(exc)}
                )
        else:
            with self._lock:
                if self._stop_event.is_set():
                    self._status = self._status.model_copy(update={"running": False, "state": "idle"})
