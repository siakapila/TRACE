import pytest
from conftest import make_video
from pydantic import ValidationError

from app.core.exceptions import InvalidVideoError
from app.models.schemas import LineConfig, ProcessingConfig, ZoneConfig
from app.services.video_io import BackgroundSampler, probe_video


@pytest.mark.parametrize("suffix", [".mp4", ".avi"])
def test_probe_valid_video(tmp_path, suffix):
    path = make_video(tmp_path / f"clip{suffix}", frames=20)
    meta = probe_video(path)
    assert (meta.width, meta.height) == (320, 240)
    assert meta.fps == pytest.approx(10.0)
    assert meta.frame_count == 20
    assert meta.duration_s == pytest.approx(2.0)


def test_probe_rejects_unsupported_extension(tmp_path):
    p = tmp_path / "clip.gif"
    p.write_bytes(b"GIF89a")
    with pytest.raises(InvalidVideoError, match="Unsupported"):
        probe_video(p)


def test_probe_rejects_empty_and_corrupt_files(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(InvalidVideoError, match="empty"):
        probe_video(empty)
    corrupt = tmp_path / "corrupt.mov"
    corrupt.write_bytes(b"this is not a video" * 100)
    with pytest.raises(InvalidVideoError):
        probe_video(corrupt)


def test_background_sampler_removes_moving_object():
    import numpy as np

    sampler = BackgroundSampler(total_frames=10, max_samples=10)
    for i in range(10):
        frame = np.full((20, 20, 3), 50, np.uint8)
        frame[:, i * 2:(i * 2) + 2] = 255  # moving bright bar
        sampler.offer(i, frame)
    plate = sampler.plate()
    assert plate.shape == (20, 20, 3)
    assert plate.max() == 50


def test_config_validation():
    with pytest.raises(ValidationError):
        LineConfig(start=(0.5, 0.5), end=(0.5, 0.501))
    with pytest.raises(ValidationError):
        LineConfig(start=(0, 0), end=(1.5, 1))
    with pytest.raises(ValidationError):
        ZoneConfig(name="flat", points=[(0, 0), (0.5, 0.5), (1, 1)])
    with pytest.raises(ValidationError):
        ProcessingConfig(imgsz=500)
    zone = {"name": "A", "points": [(0, 0), (1, 0), (1, 1)]}
    with pytest.raises(ValidationError, match="unique"):
        ProcessingConfig(zones=[zone, zone])
    with pytest.raises(ValidationError, match="Unsupported class"):
        ProcessingConfig(detection_mode="multi_class", classes=["spaceship"])
    mc = ProcessingConfig(detection_mode="multi_class", classes=["car", "bicycle"])
    assert mc.active_classes() == ["person", "car", "bicycle"]
    assert mc.active_class_ids() == [0, 2, 1]
    assert ProcessingConfig().active_classes() == ["person"]
    assert ProcessingConfig().frame_stride == 1
