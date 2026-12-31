"""End-to-end checks with the real YOLO11n + ByteTrack model on a real video.

Tests both person-only and multi-class detection modes. Skipped automatically
unless the weights and the sample video are present. Marked ``slow``.
"""

from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT
from app.models.schemas import ProcessingConfig
from app.services.pipeline import VideoAnalyzer
from app.services.tracking import YoloByteTracker

WEIGHTS = PROJECT_ROOT / "weights" / "yolo11n.pt"
SAMPLE = PROJECT_ROOT / "sample_videos" / "vtest.avi"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (WEIGHTS.exists() and SAMPLE.exists()), reason="weights/sample video not downloaded"),
]


def _factory(cfg: ProcessingConfig, fps: float) -> YoloByteTracker:
    return YoloByteTracker(
        str(WEIGHTS),
        cfg.confidence,
        cfg.iou,
        cfg.imgsz,
        "cpu",
        class_ids=cfg.active_class_ids(),
    )


def test_real_model_person_only_tracks_people(tmp_path: Path):
    result = VideoAnalyzer(_factory).run(
        SAMPLE,
        ProcessingConfig(detection_mode="person_only", max_frames=40, imgsz=480, export_video=False),
        tmp_path,
        "000000000001",
    )
    assert result.processing.frames_processed == 40
    assert result.processing.detection_mode == "person_only"
    assert result.summary.peak_people >= 1
    assert result.summary.unique_track_ids >= result.summary.confirmed_people >= 1
    assert [c.class_name for c in result.class_counts] == ["person"]


def test_real_model_multiclass_detects_people_and_vehicles(tmp_path: Path):
    result = VideoAnalyzer(_factory).run(
        SAMPLE,
        ProcessingConfig(
            detection_mode="multi_class",
            classes=["person", "car", "bicycle", "motorcycle"],
            max_frames=40,
            imgsz=480,
            export_video=True,
        ),
        tmp_path,
        "000000000002",
    )
    assert result.processing.frames_processed == 40
    assert result.processing.detection_mode == "multi_class"
    assert result.summary.confirmed_people >= 1
    detected = {c.class_name: c for c in result.class_counts}
    assert "person" in detected
    # vtest.avi genuinely contains parked cars in the upper-right parking area
    assert "car" in detected and detected["car"].total_detections > 0
    assert (tmp_path / "annotated.mp4").exists()


WORLD_WEIGHTS = PROJECT_ROOT / "weights" / "yolov8s-worldv2.pt"


@pytest.mark.skipif(not WORLD_WEIGHTS.exists(), reason="YOLO-World weights not downloaded")
def test_real_yolo_world_open_vocab_mode(tmp_path: Path):
    def world_factory(cfg: ProcessingConfig, fps: float) -> YoloByteTracker:
        return YoloByteTracker(
            str(WORLD_WEIGHTS),
            cfg.confidence,
            cfg.iou,
            cfg.imgsz,
            "cpu",
            fps=fps,
            open_vocab_classes=cfg.active_classes(),
        )

    result = VideoAnalyzer(world_factory).run(
        SAMPLE,
        ProcessingConfig(
            detection_mode="open_vocab",
            custom_classes=["person", "knife", "gun", "nail cutter", "car"],
            max_frames=5,
            imgsz=480,
            min_track_frames=2,
            export_video=False,
        ),
        tmp_path,
        "000000000003",
    )
    assert result.processing.frames_processed == 5
    assert result.processing.detection_mode == "open_vocab"
    assert result.summary.peak_people >= 1
    assert "person" in {c.class_name for c in result.class_counts}


KNIFE_SAMPLE = PROJECT_ROOT / "sample_videos" / "knife_cutting.mp4"
SCISSORS_SAMPLE = PROJECT_ROOT / "sample_videos" / "scissors_cutting.mp4"


@pytest.mark.skipif(not (WORLD_WEIGHTS.exists() and KNIFE_SAMPLE.exists()), reason="knife sample not downloaded")
def test_real_yolo_world_detects_knife_alert(tmp_path: Path):
    def world_factory(cfg: ProcessingConfig, fps: float) -> YoloByteTracker:
        return YoloByteTracker(
            str(WORLD_WEIGHTS),
            cfg.confidence,
            cfg.iou,
            cfg.imgsz,
            "cpu",
            fps=fps,
            open_vocab_classes=cfg.active_classes(),
        )

    result = VideoAnalyzer(world_factory).run(
        KNIFE_SAMPLE,
        ProcessingConfig(
            detection_mode="open_vocab",
            custom_classes=["person", "knife", "gun", "scissors", "blade"],
            confidence=0.25,
            frame_stride=10,
            max_frames=10,
            imgsz=640,
            export_video=False,
        ),
        tmp_path,
        "000000000004",
    )
    assert any(e.class_name == "knife" for e in result.alert_events)


@pytest.mark.skipif(not SCISSORS_SAMPLE.exists(), reason="scissors sample not downloaded")
def test_real_yolo11n_detects_scissors_alert(tmp_path: Path):
    result = VideoAnalyzer(_factory).run(
        SCISSORS_SAMPLE,
        ProcessingConfig(
            detection_mode="multi_class",
            classes=["person", "scissors", "knife"],
            confidence=0.25,
            frame_stride=10,
            max_frames=12,
            imgsz=640,
            export_video=False,
        ),
        tmp_path,
        "000000000005",
    )
    assert any(e.class_name == "scissors" for e in result.alert_events)
