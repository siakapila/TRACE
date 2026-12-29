"""Pure geometry helpers (no OpenCV dependency, fully unit-testable)."""

from __future__ import annotations

from collections.abc import Sequence

PointF = tuple[float, float]


def to_pixels(points: Sequence[PointF], width: int, height: int) -> list[PointF]:
    """Convert normalised [0, 1] coordinates to pixel coordinates."""
    return [(x * width, y * height) for x, y in points]


def cross(a: PointF, b: PointF, p: PointF) -> float:
    """2D cross product (b - a) x (p - a).

    In image coordinates (y grows downwards) a **positive** value means ``p`` is
    on the right-hand side of the directed line a -> b as seen on screen.
    """
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def signed_distance(a: PointF, b: PointF, p: PointF) -> float:
    """Signed perpendicular distance from ``p`` to the infinite line a-b."""
    length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
    if length == 0:
        raise ValueError("Degenerate line")
    return cross(a, b, p) / length


def _on_segment(a: PointF, b: PointF, p: PointF) -> bool:
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def segments_intersect(p1: PointF, p2: PointF, q1: PointF, q2: PointF) -> bool:
    """True if segment p1-p2 intersects segment q1-q2 (touching counts)."""
    d1 = cross(q1, q2, p1)
    d2 = cross(q1, q2, p2)
    d3 = cross(p1, p2, q1)
    d4 = cross(p1, p2, q2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    if d1 == 0 and _on_segment(q1, q2, p1):
        return True
    if d2 == 0 and _on_segment(q1, q2, p2):
        return True
    if d3 == 0 and _on_segment(p1, p2, q1):
        return True
    if d4 == 0 and _on_segment(p1, p2, q2):
        return True
    return False


def point_in_polygon(p: PointF, polygon: Sequence[PointF]) -> bool:
    """Ray-casting point-in-polygon test. Points on an edge count as inside."""
    x, y = p
    n = len(polygon)
    inside = False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # Edge check
        if cross((x1, y1), (x2, y2), p) == 0 and _on_segment((x1, y1), (x2, y2), p):
            return True
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside


def polygon_area(polygon: Sequence[PointF]) -> float:
    area = 0.0
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def path_length(points: Sequence[PointF]) -> float:
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        total += ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    return total
