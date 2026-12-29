"""Per-track trajectory storage and summary statistics."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from app.models.schemas import TrackSummary
from app.services.geometry import PointF, path_length
from app.services.tracking import Detection


@dataclass
class _Track:
    frames: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    points: list[PointF] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)


class TrajectoryStore:
    def __init__(self) -> None:
        self._tracks: dict[int, _Track] = {}

    def __len__(self) -> int:
        return len(self._tracks)

    @property
    def track_ids(self) -> list[int]:
        return list(self._tracks)

    def update(self, frame: int, time_s: float, detections: Iterable[Detection]) -> None:
        for det in detections:
            tr = self._tracks.setdefault(det.track_id, _Track())
            tr.frames.append(frame)
            tr.times.append(time_s)
            tr.points.append(det.anchor)
            tr.confidences.append(det.confidence)

    def observations(self, track_id: int) -> int:
        tr = self._tracks.get(track_id)
        return len(tr.frames) if tr else 0

    def recent_points(self, track_id: int, n: int) -> list[PointF]:
        tr = self._tracks.get(track_id)
        if not tr or n <= 0:
            return []
        return tr.points[-n:]

    def confirmed_ids(self, min_frames: int) -> set[int]:
        return {tid for tid, tr in self._tracks.items() if len(tr.frames) >= min_frames}

    def paths(self, min_frames: int = 1) -> dict[int, list[PointF]]:
        return {tid: tr.points for tid, tr in self._tracks.items() if len(tr.frames) >= min_frames}

    def summaries(self, min_frames: int, max_points: int = 80) -> list[TrackSummary]:
        out: list[TrackSummary] = []
        for tid, tr in sorted(self._tracks.items()):
            duration = tr.times[-1] - tr.times[0]
            length = path_length(tr.points)
            step = max(1, len(tr.points) // max_points)
            sampled = tr.points[::step]
            if sampled[-1] != tr.points[-1]:
                sampled.append(tr.points[-1])
            out.append(
                TrackSummary(
                    track_id=tid,
                    first_frame=tr.frames[0],
                    last_frame=tr.frames[-1],
                    first_time_s=round(tr.times[0], 3),
                    last_time_s=round(tr.times[-1], 3),
                    duration_s=round(duration, 3),
                    frames_observed=len(tr.frames),
                    mean_confidence=round(sum(tr.confidences) / len(tr.confidences), 3),
                    path_length_px=round(length, 1),
                    avg_speed_px_s=round(length / duration, 1) if duration > 0 else 0.0,
                    confirmed=len(tr.frames) >= min_frames,
                    points=[(round(x, 1), round(y, 1)) for x, y in sampled],
                )
            )
        return out
