import numpy as np
import pytest

from app.services.heatmap import HeatmapAccumulator
from app.services.tracking import Detection
from app.services.trajectories import TrajectoryStore
from app.services.zones import ZoneMonitor

SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]


def test_zone_occupancy_visitors_and_dwell():
    z = ZoneMonitor("Desk", SQUARE, [(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)])
    z.update(0.0, {1: (50, 50), 2: (150, 50)})
    z.update(0.5, {1: (60, 50), 2: (80, 80)})
    z.update(1.0, {1: (200, 200)})
    assert z.occupancy == [1, 2, 0]
    s = z.summary(seconds_per_processed_frame=0.5, confirmed_ids={1, 2})
    assert s.peak_occupancy == 2 and s.peak_time_s == 0.5
    assert s.avg_occupancy == pytest.approx(1.0)
    assert s.unique_visitors == 2
    assert s.max_dwell_s == 1.0  # track 1: 2 frames x 0.5 s
    assert s.avg_dwell_s == 0.75


def test_zone_summary_excludes_unconfirmed_tracks():
    z = ZoneMonitor("Z", SQUARE, [(0, 0), (1, 0), (1, 1)])
    z.update(0.0, {7: (10, 10)})
    assert z.summary(1.0, confirmed_ids=set()).unique_visitors == 0
    assert z.summary(1.0, confirmed_ids=set()).peak_occupancy == 1  # occupancy is still real


def test_empty_zone_summary():
    s = ZoneMonitor("Z", SQUARE, [(0, 0), (1, 0), (1, 1)]).summary(1.0, set())
    assert (s.peak_occupancy, s.peak_time_s, s.unique_visitors, s.avg_dwell_s) == (0, None, 0, 0.0)


def _det(tid, x, y):
    return Detection(track_id=tid, bbox=(x - 5, y - 20, x + 5, y), confidence=0.5)


def test_trajectory_summaries_and_confirmation():
    store = TrajectoryStore()
    for f in range(5):
        store.update(f, f * 0.1, [_det(1, f * 10.0, 50.0)])
    store.update(4, 0.4, [_det(2, 0, 0)])
    assert store.confirmed_ids(min_frames=3) == {1}
    s1, s2 = store.summaries(min_frames=3)
    assert s1.track_id == 1 and s1.confirmed and not s2.confirmed
    assert s1.path_length_px == pytest.approx(40)
    assert s1.duration_s == pytest.approx(0.4)
    assert s1.avg_speed_px_s == pytest.approx(100)
    assert s1.points[0] == (0.0, 50.0) and s1.points[-1] == (40.0, 50.0)
    assert store.recent_points(1, 2) == [(30.0, 50.0), (40.0, 50.0)]


def test_heatmap_peaks_where_people_dwell():
    hm = HeatmapAccumulator(200, 100, scale=0.5)
    for _ in range(50):
        hm.add([(150, 50)])
    hm.add([(20, 20)])
    dens = hm.density()
    assert dens.max() == pytest.approx(1.0)
    gy, gx = np.unravel_index(dens.argmax(), dens.shape)
    assert (gx, gy) == (75, 25)
    grid = hm.coarse_grid(cols=20)
    assert len(grid) == 10 and len(grid[0]) == 20
    out = hm.render(np.zeros((100, 200, 3), np.uint8))
    assert out.shape == (100, 200, 3)


def test_empty_heatmap_is_all_zero():
    hm = HeatmapAccumulator(64, 48)
    assert hm.density().max() == 0
