"""Shared test fixtures: synthetic videos and a scripted tracker.

The scripted tracker lets us test the whole analytics pipeline
deterministically and quickly, without downloading YOLO weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.tracking import Detection  # noqa: E402

W, H, FPS = 320, 240, 10.0


def make_video(path: Path, frames: int = 30, width: int = W, height: int = H, fps: float = FPS) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "OpenCV could not create the test video"
    for i in range(frames):
        img = np.full((height, width, 3), 40, dtype=np.uint8)
        cv2.rectangle(img, (10 + i * 5, 150), (30 + i * 5, 200), (200, 200, 200), -1)
        writer.write(img)
    writer.release()
    return path


class ScriptedTracker:
    """Fake tracker emitting two synthetic people.

    * Track 1 walks left -> right along y=200, from x=20 to x=300.
    * Track 2 stands still with its feet at (80, 120).
    """

    name = "scripted"

    def __init__(self, frames: int = 30) -> None:
        self.frames = frames
        self.calls = 0

    def update(self, frame: np.ndarray) -> list[Detection]:
        i = self.calls
        self.calls += 1
        x = 20 + (280 * i / max(1, self.frames - 1))
        return [
            Detection(track_id=1, bbox=(x - 10, 150.0, x + 10, 200.0), confidence=0.9),
            Detection(track_id=2, bbox=(70.0, 60.0, 90.0, 120.0), confidence=0.8),
        ]


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    return make_video(tmp_path / "people.mp4", frames=30)


@pytest.fixture
def scripted_factory():
    def factory(config, fps):
        return ScriptedTracker(frames=30)

    return factory
