"""Polygon occupancy zones: per-frame occupancy, unique visitors and dwell time."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Container, Mapping, Sequence

from app.models.schemas import Point, ZoneResult
from app.services.geometry import PointF, point_in_polygon


class ZoneMonitor:
    def __init__(self, name: str, polygon_px: Sequence[PointF], normalised_points: Sequence[Point]) -> None:
        if len(polygon_px) < 3:
            raise ValueError("A zone needs at least 3 points")
        self.name = name
        self.polygon = list(polygon_px)
        self.normalised_points = list(normalised_points)
        self.occupancy: list[int] = []
        self.times: list[float] = []
        self.frames_inside: dict[int, int] = defaultdict(int)

    def update(self, time_s: float, anchors: Mapping[int, PointF]) -> int:
        inside = [tid for tid, p in anchors.items() if point_in_polygon(p, self.polygon)]
        for tid in inside:
            self.frames_inside[tid] += 1
        self.occupancy.append(len(inside))
        self.times.append(time_s)
        return len(inside)

    def summary(self, seconds_per_processed_frame: float, confirmed_ids: Container[int]) -> ZoneResult:
        visitors = {tid: n for tid, n in self.frames_inside.items() if tid in confirmed_ids}
        dwell = [n * seconds_per_processed_frame for n in visitors.values()]
        if self.occupancy:
            peak = max(self.occupancy)
            peak_time = self.times[self.occupancy.index(peak)] if peak > 0 else None
            avg = sum(self.occupancy) / len(self.occupancy)
        else:
            peak, peak_time, avg = 0, None, 0.0
        return ZoneResult(
            name=self.name,
            points=self.normalised_points,
            peak_occupancy=peak,
            peak_time_s=peak_time,
            avg_occupancy=round(avg, 3),
            unique_visitors=len(visitors),
            avg_dwell_s=round(sum(dwell) / len(dwell), 2) if dwell else 0.0,
            max_dwell_s=round(max(dwell), 2) if dwell else 0.0,
        )
