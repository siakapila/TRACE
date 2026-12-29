"""Directional entry/exit counting across a virtual line.

How it works
------------
For every track we remember which *side* of the line its anchor point was last
seen on. When the anchor appears on the opposite side **and** the movement
segment actually intersects the drawn line segment (not just its infinite
extension), a crossing event is recorded.

To avoid double counting from bounding-box jitter while someone stands on the
line, a hysteresis band of ``margin_px`` is used: positions closer to the line
than the margin never update the remembered side.
"""

from __future__ import annotations

from collections.abc import Mapping

from app.models.schemas import CrossingEvent
from app.services.geometry import PointF, segments_intersect, signed_distance


class LineCounter:
    def __init__(self, start: PointF, end: PointF, name: str = "Line", margin_px: float = 4.0) -> None:
        if start == end:
            raise ValueError("Line start and end must differ")
        self.name = name
        self.start = start
        self.end = end
        self.margin_px = margin_px
        # track_id -> (side (+1/-1), position where that side was registered)
        self._state: dict[int, tuple[int, PointF]] = {}
        self.events: list[CrossingEvent] = []

    @property
    def entries(self) -> int:
        return sum(1 for e in self.events if e.direction == "in")

    @property
    def exits(self) -> int:
        return sum(1 for e in self.events if e.direction == "out")

    def update(self, frame: int, time_s: float, anchors: Mapping[int, PointF]) -> list[CrossingEvent]:
        new_events: list[CrossingEvent] = []
        for track_id, pos in anchors.items():
            dist = signed_distance(self.start, self.end, pos)
            if abs(dist) <= self.margin_px:
                continue  # inside hysteresis band: undecided
            side = 1 if dist > 0 else -1
            prev = self._state.get(track_id)
            self._state[track_id] = (side, pos)
            if prev is None or prev[0] == side:
                continue
            if not segments_intersect(prev[1], pos, self.start, self.end):
                continue  # passed around the end of the line, not through it
            event = CrossingEvent(
                track_id=track_id,
                direction="in" if side > 0 else "out",
                frame=frame,
                time_s=round(time_s, 3),
            )
            self.events.append(event)
            new_events.append(event)
        return new_events
