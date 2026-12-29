"""Person detection + multi-object tracking.

``PersonTracker`` is a tiny interface so that the pipeline does not depend on
Ultralytics directly. Production uses :class:`YoloByteTracker`; tests inject a
scripted fake.

Detection vs. tracking
----------------------
* **YOLO** finds objects independently in each frame (boxes + confidence).
* **ByteTrack** links person boxes across frames into *tracks* with persistent
  integer IDs. It runs a two-stage IoU association:
    1. High-confidence detections (``>= confidence``) match active/lost tracks
       and initialize new tracks.
    2. Low-confidence detections (``0.10 .. confidence``) recover already-active
       tracks through brief partial occlusions without spawning noisy new tracks.

Running a single YOLO ``predict`` pass at ``min(0.10, confidence)`` and feeding
person boxes directly into ``BYTETracker`` gives both true two-stage occlusion
recovery and exact visibility into raw YOLO detections vs. active tracks on
every frame with zero extra inference passes.

A track ID is an anonymous label for "the same moving box", not an identity.
TRACE performs no face or identity recognition.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0  # COCO class index for "person"
LOW_CONF_FLOOR = 0.10


@dataclass(frozen=True)
class Detection:
    track_id: int | None
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int = PERSON_CLASS_ID
    class_name: str = "person"

    @property
    def anchor(self) -> tuple[float, float]:
        """Bottom-centre of the box: approximates where the person stands."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


class PersonTracker(Protocol):
    name: str

    def update(self, frame: np.ndarray) -> list[Detection]:
        """Process one BGR frame and return the tracked people (and optional extra classes)."""
        ...


def resolve_weights(weights: str) -> str:
    """Return a local weights path if it exists, else the bare model name."""
    p = Path(weights)
    return str(p) if p.exists() else p.name


class YoloByteTracker:
    """Ultralytics YOLO detector paired directly with Ultralytics' BYTETracker."""

    def __init__(
        self,
        weights: str,
        confidence: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        device: str = "cpu",
        tracker_config: str = "bytetrack.yaml",
        class_ids: Sequence[int] | None = None,
        fps: float = 30.0,
        open_vocab_classes: Sequence[str] | None = None,
    ) -> None:
        from ultralytics import YOLO, YOLOWorld  # imported lazily: heavy import
        from ultralytics.trackers.byte_tracker import BYTETracker

        resolved = resolve_weights(weights)
        self._confidence = float(confidence)
        # Keep matching threshold slightly below new_track_thresh so newly entering people
        # do not get dropped on a 1-frame confidence flicker during ByteTrack confirmation.
        self._track_high = max(0.15, round(self._confidence * 0.8, 3))
        self._low_thresh = min(LOW_CONF_FLOOR, round(self._confidence * 0.5, 3))
        self._predict_conf = min(self._low_thresh, self._track_high, self._confidence)

        if open_vocab_classes:
            vocab = [c.strip().lower() for c in open_vocab_classes if c.strip()]
            if "person" in vocab:
                vocab.remove("person")
            vocab.insert(0, "person")
            classes = list(range(len(vocab)))
            logger.info(
                "Loading YOLO-World weights %s on %s (vocab=%s, imgsz=%d, conf=%.2f, iou=%.2f)",
                resolved, device, vocab, imgsz, self._confidence, iou,
            )
            self._model = YOLOWorld(resolved)
            self._model.set_classes(vocab)
            self.name = f"{Path(resolved).stem} (Open-Vocab) + ByteTrack"
        else:
            classes = list(class_ids) if class_ids else [PERSON_CLASS_ID]
            if PERSON_CLASS_ID not in classes:
                classes.insert(0, PERSON_CLASS_ID)
            logger.info(
                "Loading YOLO weights %s on %s (classes=%s, imgsz=%d, conf=%.2f, iou=%.2f)",
                resolved, device, classes, imgsz, self._confidence, iou,
            )
            self._model = YOLO(resolved)
            self.name = f"{Path(resolved).stem} + ByteTrack"

        self._classes = classes
        self._predict_kwargs = dict(
            classes=classes,
            conf=self._predict_conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        # Keep ~1 second of lost-track memory, clamped to a practical range.
        buffer_frames = max(15, min(60, int(round(max(fps, 1.0)))))
        tracker_args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=self._track_high,
            track_low_thresh=self._low_thresh,
            new_track_thresh=self._confidence,
            track_buffer=buffer_frames,
            match_thresh=0.8,
            fuse_score=True,
        )
        self._tracker = BYTETracker(tracker_args)

        # Populated on every update() for raw-vs-tracked debugging without extra inference
        self.last_raw_people: list[Detection] = []
        self.last_untracked_people: list[Detection] = []

    def update(self, frame: np.ndarray) -> list[Detection]:
        result = self._model.predict(frame, **self._predict_kwargs)[0]
        boxes = result.boxes
        self.last_raw_people = []
        self.last_untracked_people = []

        if boxes is None or len(boxes) == 0:
            # Advance tracker internal frame clock even on empty frames
            self._advance_empty(frame)
            return []

        boxes_np = boxes.cpu().numpy()
        cls_arr = boxes_np.cls.astype(int)
        conf_arr = boxes_np.conf
        xyxy_arr = boxes_np.xyxy
        names = getattr(result, "names", None) or getattr(self._model, "names", {}) or {}

        person_mask = cls_arr == PERSON_CLASS_ID
        tracked_people: list[Detection] = []

        if person_mask.any():
            person_boxes = boxes_np[person_mask]
            person_xyxy = person_boxes.xyxy
            person_conf = person_boxes.conf
            person_label = str(names.get(PERSON_CLASS_ID, "person")) if isinstance(names, dict) else "person"

            # Raw YOLO person detections at or above the user's configured confidence threshold
            raw_indices = [i for i, c in enumerate(person_conf) if float(c) >= self._confidence]
            self.last_raw_people = [
                Detection(
                    track_id=None,
                    bbox=tuple(float(v) for v in person_xyxy[i]),
                    confidence=float(person_conf[i]),
                    class_id=PERSON_CLASS_ID,
                    class_name=person_label,
                )
                for i in raw_indices
            ]

            tracks = self._tracker.update(person_boxes, frame)
            matched_indices: set[int] = set()
            if len(tracks) > 0:
                for row in tracks:
                    x1, y1, x2, y2, tid, score, _, det_idx = row[:8]
                    matched_indices.add(int(det_idx))
                    tracked_people.append(
                        Detection(
                            track_id=int(tid),
                            bbox=(float(x1), float(y1), float(x2), float(y2)),
                            confidence=float(score),
                            class_id=PERSON_CLASS_ID,
                            class_name=person_label,
                        )
                    )

            self.last_untracked_people = [
                Detection(
                    track_id=None,
                    bbox=tuple(float(v) for v in person_xyxy[i]),
                    confidence=float(person_conf[i]),
                    class_id=PERSON_CLASS_ID,
                    class_name=person_label,
                )
                for i in raw_indices
                if i not in matched_indices
            ]
        else:
            self._advance_empty(frame)

        # Non-person detections (multi-class mode) filtered strictly at the user's confidence threshold
        other_dets: list[Detection] = []
        for idx in np.flatnonzero(~person_mask):
            c = float(conf_arr[idx])
            if c < self._confidence:
                continue
            cid = int(cls_arr[idx])
            label = str(names.get(cid, cid)) if isinstance(names, dict) else str(names[cid])
            other_dets.append(
                Detection(
                    track_id=None,
                    bbox=tuple(float(v) for v in xyxy_arr[idx]),
                    confidence=c,
                    class_id=cid,
                    class_name=label,
                )
            )

        return tracked_people + other_dets

    def _advance_empty(self, frame: np.ndarray) -> None:
        """Advance ByteTrack state on frames with zero person detections."""
        self._tracker.update(_EmptyBoxes(), frame)


class _EmptyBoxes:
    conf = np.empty((0,), dtype=np.float32)
    xywh = np.empty((0, 4), dtype=np.float32)
    xyxy = np.empty((0, 4), dtype=np.float32)
    cls = np.empty((0,), dtype=np.float32)

    def __len__(self) -> int:
        return 0

    def __getitem__(self, _mask) -> "_EmptyBoxes":
        return self
