"""Single-frame raw YOLO vs. ByteTrack debug inspector.

Replays a short warm-up window ending at the requested frame so ByteTrack has
realistic active state, then returns an annotated JPEG showing solid boxes for
active ByteTrack tracks and dashed amber boxes for raw YOLO person detections
that ByteTrack did not activate/output on that frame.
"""

from __future__ import annotations

import base64
from pathlib import Path

import cv2

from app.core.exceptions import InvalidVideoError
from app.models.schemas import DebugDetection, FrameDebugResult, ProcessingConfig
from app.services.annotator import Annotator
from app.services.pipeline import TrackerFactory
from app.services.tracking import PERSON_CLASS_ID
from app.services.video_io import probe_video


def inspect_frame(
    video_path: Path,
    job_id: str,
    tracker_factory: TrackerFactory,
    config: ProcessingConfig,
    frame_index: int | None = None,
    time_s: float | None = None,
    warmup_frames: int = 25,
) -> FrameDebugResult:
    meta = probe_video(video_path)
    fps = meta.fps
    if frame_index is None:
        frame_index = int(round((time_s or 0.0) * fps))
    frame_index = max(0, frame_index)
    if meta.frame_count is not None:
        frame_index = min(frame_index, max(0, meta.frame_count - 1))

    stride = max(1, config.frame_stride)
    start_frame = max(0, frame_index - warmup_frames * stride)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise InvalidVideoError("Could not open stored input video for frame inspection.")

    tracker = tracker_factory(config, fps / stride)
    target_frame = None
    actual_index = start_frame
    last_detections = []
    try:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        idx = start_frame
        while idx <= frame_index:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if (idx - start_frame) % stride == 0 or idx == frame_index:
                last_detections = tracker.update(frame)
                target_frame = frame
                actual_index = idx
            idx += 1
    finally:
        cap.release()

    if target_frame is None:
        raise InvalidVideoError(f"Could not decode frame {frame_index} from video.")

    tracked_people = [d for d in last_detections if d.class_id == PERSON_CLASS_ID and d.track_id is not None]
    raw_people = getattr(tracker, "last_raw_people", None)
    untracked_people = getattr(tracker, "last_untracked_people", [])
    raw_count = len(raw_people) if raw_people is not None else len(tracked_people)

    h, w = target_frame.shape[:2]
    annotator = Annotator(w, h)
    canvas = target_frame.copy()
    if untracked_people:
        annotator.draw_raw_detections(canvas, untracked_people)
    annotator.draw_tracks(canvas, tracked_people, {})
    annotator.draw_hud(
        canvas,
        [
            ("Frame", f"{actual_index} ({actual_index / fps:.2f}s)"),
            ("Tracked", str(len(tracked_people))),
            ("Raw YOLO", str(raw_count)),
            ("Untracked", str(len(untracked_people))),
            ("Params", f"{config.imgsz}px · c={config.confidence:.2f}"),
        ],
    )

    # Downscale very large frames slightly for fast UI transfer while keeping labels crisp
    max_dim = 1280
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise InvalidVideoError("Failed to encode debug inspection frame.")

    debug_dets: list[DebugDetection] = []
    for d in sorted(tracked_people, key=lambda x: -x.confidence):
        debug_dets.append(
            DebugDetection(
                status="tracked",
                track_id=d.track_id,
                class_name=d.class_name,
                confidence=round(d.confidence, 3),
                bbox=[round(v, 1) for v in d.bbox],
            )
        )
    for d in sorted(untracked_people, key=lambda x: -x.confidence):
        debug_dets.append(
            DebugDetection(
                status="raw_only",
                track_id=None,
                class_name=d.class_name,
                confidence=round(d.confidence, 3),
                bbox=[round(v, 1) for v in d.bbox],
            )
        )

    return FrameDebugResult(
        job_id=job_id,
        frame=actual_index,
        time_s=round(actual_index / fps, 3),
        confidence=config.confidence,
        iou=config.iou,
        imgsz=config.imgsz,
        raw_people=raw_count,
        tracked_people=len(tracked_people),
        untracked_people=len(untracked_people),
        detections=debug_dets,
        image_b64=base64.b64encode(encoded.tobytes()).decode("ascii"),
    )
