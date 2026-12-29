import json

import cv2
import pytest
from conftest import ScriptedTracker

from app.models.schemas import LineConfig, ProcessingConfig, ZoneConfig
from app.services.pipeline import VideoAnalyzer, load_result

LINE = LineConfig(name="Door", start=(0.5, 0.05), end=(0.5, 0.95))  # top -> bottom
ZONE = ZoneConfig(name="Desk", points=[(0, 0), (0.4, 0), (0.4, 0.6), (0, 0.6)])


def run(tmp_path, video_path, factory, **cfg):
    analyzer = VideoAnalyzer(factory)
    progress = []
    result = analyzer.run(
        video_path, ProcessingConfig(**cfg), tmp_path / "out", "abc123abc123",
        progress=lambda f, m: progress.append(f),
    )
    return result, progress


def test_full_pipeline_metrics_match_ground_truth(tmp_path, video_path, scripted_factory):
    result, progress = run(tmp_path, video_path, scripted_factory, line=LINE, zones=[ZONE], min_track_frames=3)

    s = result.summary
    assert s.unique_track_ids == 2 and s.confirmed_people == 2
    assert s.peak_people == 2 and s.avg_people == 2
    assert result.processing.frames_processed == 30

    # Track 1 walks left->right across a top->bottom line: one OUT crossing.
    assert (result.line.entries, result.line.exits, result.line.net) == (0, 1, -1)
    assert result.line.events[0].track_id == 1

    # Only the standing person (track 2) is inside the zone, for all 30 frames at 10 FPS.
    zone = result.zones[0]
    assert (zone.peak_occupancy, zone.unique_visitors) == (1, 1)
    assert zone.max_dwell_s == pytest.approx(3.0)
    assert all(p.zones["Desk"] == 1 for p in result.timeseries)

    assert len(result.tracks) == 2
    assert result.tracks[0].path_length_px == pytest.approx(280, abs=1)
    assert progress[-1] == 1.0 and progress == sorted(progress)


def test_artifacts_are_written_and_reloadable(tmp_path, video_path, scripted_factory):
    result, _ = run(tmp_path, video_path, scripted_factory, line=LINE)
    out = tmp_path / "out"
    for name in ("annotated.mp4", "heatmap.png", "trajectories.png", "background.jpg", "results.json"):
        assert (out / name).exists(), name
    assert not (out / "annotated_raw.mp4").exists()
    cap = cv2.VideoCapture(str(out / "annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    cap.release()
    reloaded = load_result(out / "results.json")
    assert reloaded.summary == result.summary
    assert json.loads((out / "results.json").read_text())["job_id"] == "abc123abc123"


def test_frame_stride_and_max_frames(tmp_path, video_path, scripted_factory):
    result, _ = run(tmp_path, video_path, scripted_factory, frame_stride=3, max_frames=4, export_video=False)
    assert result.processing.frames_processed == 4
    assert [p.frame for p in result.timeseries] == [0, 3, 6, 9]
    assert [p.time_s for p in result.timeseries] == [0.0, 0.3, 0.6, 0.9]
    assert "annotated_video" not in result.artifacts


def test_min_track_frames_filters_short_tracks(tmp_path, video_path):
    class Flicker(ScriptedTracker):
        def update(self, frame):
            dets = super().update(frame)
            return dets if self.calls > 1 else dets + [dets[0].__class__(99, (0, 0, 5, 5), 0.3)]

    result, _ = run(tmp_path, video_path, lambda c, f: Flicker(30), min_track_frames=5)
    assert result.summary.unique_track_ids == 3
    assert result.summary.confirmed_people == 2


def test_video_with_nobody_reports_zeros(tmp_path, video_path):
    class Empty:
        name = "empty"

        def update(self, frame):
            return []

    result, _ = run(tmp_path, video_path, lambda c, f: Empty(), zones=[ZONE])
    assert result.summary.confirmed_people == 0
    assert result.summary.peak_people == 0 and result.summary.peak_people_time_s is None
    assert result.zones[0].unique_visitors == 0
    assert result.heatmap_grid == []


def test_multiclass_mode_preserves_person_analytics_and_records_classes(tmp_path, video_path):
    from app.services.annotator import format_detection_label
    from app.services.tracking import Detection

    class MultiTracker(ScriptedTracker):
        def update(self, frame):
            people = super().update(frame)
            car = Detection(track_id=None, bbox=(150.0, 20.0, 230.0, 80.0), confidence=0.84, class_id=2, class_name="car")
            bike = Detection(track_id=None, bbox=(10.0, 10.0, 45.0, 50.0), confidence=0.76, class_id=1, class_name="bicycle")
            return people + [car, bike]

    result, _ = run(
        tmp_path,
        video_path,
        lambda c, f: MultiTracker(30),
        detection_mode="multi_class",
        classes=["car", "bicycle", "motorcycle"],
        line=LINE,
        zones=[ZONE],
        min_track_frames=3,
    )
    # Person metrics remain completely unaffected by car/bicycle detections
    assert result.summary.confirmed_people == 2
    assert result.summary.peak_people == 2
    assert result.line.exits == 1
    assert result.zones[0].unique_visitors == 1

    # Multi-class metadata and actual computed class counts are recorded
    assert result.processing.detection_mode == "multi_class"
    assert result.processing.classes == ["person", "car", "bicycle", "motorcycle"]
    by_class = {c.class_name: c for c in result.class_counts}
    assert by_class["person"].total_detections == 60
    assert by_class["car"].total_detections == 30 and by_class["car"].peak_in_frame == 1
    assert by_class["bicycle"].total_detections == 30 and by_class["bicycle"].peak_in_frame == 1
    assert "motorcycle" not in by_class  # never fabricated when not detected

    # Labels show track IDs for people and class + confidence for all detections
    p_det = Detection(track_id=4, bbox=(0, 0, 10, 20), confidence=0.885, class_id=0, class_name="person")
    c_det = Detection(track_id=None, bbox=(0, 0, 10, 20), confidence=0.842, class_id=2, class_name="car")
    assert format_detection_label(p_det) == "person #4 0.89"
    assert format_detection_label(c_det) == "car 0.84"


def test_raw_vs_tracked_metrics_and_debug_overlay(tmp_path, video_path):
    from app.services.tracking import Detection

    class RawGapTracker(ScriptedTracker):
        def __init__(self, frames: int = 30) -> None:
            super().__init__(frames)
            self.last_raw_people = []
            self.last_untracked_people = []

        def update(self, frame):
            tracked = super().update(frame)
            extra_raw = Detection(track_id=None, bbox=(120.0, 50.0, 150.0, 110.0), confidence=0.48)
            self.last_raw_people = list(tracked) + [extra_raw]
            self.last_untracked_people = [extra_raw]
            return tracked

    result, _ = run(tmp_path, video_path, lambda c, f: RawGapTracker(30), show_raw_detections=True)
    assert result.summary.peak_people == 2
    assert result.summary.peak_raw_people == 3
    assert result.summary.avg_raw_people == 3.0
    assert all(p.raw_people == 3 and p.people == 2 for p in result.timeseries)


def test_open_vocab_weapon_alerts_and_labels(tmp_path, video_path):
    from app.models.schemas import is_alert_class
    from app.services.annotator import format_detection_label
    from app.services.tracking import Detection

    assert is_alert_class("knife") and is_alert_class("gun") and is_alert_class("nail cutter")
    assert not is_alert_class("person") and not is_alert_class("car")

    class WeaponTracker(ScriptedTracker):
        def update(self, frame):
            people = super().update(frame)
            if self.calls == 5:
                people.append(Detection(None, (100.0, 100.0, 130.0, 120.0), 0.72, class_id=1, class_name="knife"))
                people.append(Detection(None, (140.0, 100.0, 165.0, 115.0), 0.61, class_id=5, class_name="nail cutter"))
            return people

    result, _ = run(
        tmp_path,
        video_path,
        lambda c, f: WeaponTracker(30),
        detection_mode="open_vocab",
        custom_classes=["knife", "gun", "nail cutter"],
    )
    assert result.processing.detection_mode == "open_vocab"
    assert result.processing.classes == ["person", "knife", "gun", "nail cutter"]
    assert result.summary.confirmed_people == 2
    assert len(result.alert_events) == 2
    assert {e.class_name for e in result.alert_events} == {"knife", "nail cutter"}
    assert format_detection_label(Detection(None, (0, 0, 10, 10), 0.72, 1, "knife")) == "[!] knife 0.72"
