"""Frame annotation for the exported video and static renders.

Draws high-contrast YOLO-style bounding boxes, class labels, confidence scores,
persistent ByteTrack IDs for people, motion trails, virtual counting lines,
polygon occupancy zones and a compact control-room HUD overlay.
"""

from __future__ import annotations

import colorsys
from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from app.models.schemas import is_alert_class
from app.services.geometry import PointF
from app.services.tracking import PERSON_CLASS_ID, Detection

# Warm editorial BGR palette (deep espresso + burnt orange / amber + crisp class colours)
CHARCOAL = (22, 26, 36)       # Warm espresso #241A16
TEAL = (28, 108, 214)         # Burnt orange accent #D66C1C
CYAN = (50, 152, 232)         # Warm amber #E89832
TEXT = (242, 247, 252)        # Soft cream #FCF7F2
MUTED = (165, 182, 202)       # Warm taupe
IN_COLOUR = (98, 168, 82)     # Sage green
OUT_COLOUR = (56, 66, 224)    # Terracotta red

# Distinct, high-contrast BGR colours per class
ALERT_RED = (48, 52, 232)  # High-contrast crimson for weapon / sharp-object detections
CLASS_COLOURS: dict[str, tuple[int, int, int]] = {
    "person": (46, 150, 235),      # Warm golden amber (#EB962E)
    "car": (205, 155, 50),         # Slate azure (#329BCD)
    "bicycle": (102, 178, 84),     # Editorial sage green (#54B266)
    "motorcycle": (38, 96, 218),   # Burnt terracotta (#DA6026)
    "bus": (188, 118, 172),        # Muted plum
    "truck": (196, 146, 92),       # Warm steel
    "backpack": (160, 178, 128),   # Olive mist
    "handbag": (175, 140, 188),    # Dusty mauve
    "suitcase": (140, 162, 180),   # Sand taupe
}

ZONE_COLOURS = [
    (46, 150, 235),
    (38, 96, 218),
    (102, 178, 84),
    (205, 155, 50),
    (188, 118, 172),
    (140, 162, 180),
]

FONT = cv2.FONT_HERSHEY_SIMPLEX


def class_colour(class_name: str) -> tuple[int, int, int]:
    """Return a consistent high-contrast BGR colour for a YOLO class name."""
    key = class_name.strip().lower()
    if is_alert_class(key):
        return ALERT_RED
    if key in CLASS_COLOURS:
        return CLASS_COLOURS[key]
    hue = (sum(ord(c) for c in key) * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def track_colour(track_id: int) -> tuple[int, int, int]:
    """Stable, well-separated colour per track ID for trajectory paths."""
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.60, 0.96)
    return int(b * 255), int(g * 255), int(r * 255)


def format_detection_label(det: Detection) -> str:
    """Format a readable YOLO detection label with class, track ID (people) and confidence."""
    if det.class_id == PERSON_CLASS_ID and det.track_id is not None:
        return f"{det.class_name} #{det.track_id} {det.confidence:.2f}"
    if is_alert_class(det.class_name):
        return f"[!] {det.class_name} {det.confidence:.2f}"
    return f"{det.class_name} {det.confidence:.2f}"


def _ipt(p: PointF) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def _label(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    colour: tuple[int, int, int],
    scale: float,
    thickness: int = 1,
) -> None:
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    h_img, w_img = img.shape[:2]
    pad_x, pad_y = 5, 4
    box_w = tw + pad_x * 2
    box_h = th + base + pad_y
    x = max(0, min(org[0], w_img - box_w))
    # Place above the box when there is room, otherwise tuck cleanly inside the top edge.
    y_bottom = org[1] if org[1] >= box_h else min(h_img, org[1] + box_h + 2)
    y_top = max(0, y_bottom - box_h)
    cv2.rectangle(img, (x, y_top), (x + box_w, y_bottom), colour, -1)
    cv2.putText(
        img,
        text,
        (x + pad_x, y_bottom - base - 1),
        FONT,
        scale,
        (14, 18, 22),
        thickness,
        cv2.LINE_AA,
    )


def _corner_ticks(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    colour: tuple[int, int, int],
    thickness: int,
) -> None:
    """Subtle corner accents for crisp control-room bounding boxes."""
    length = max(6, min(16, (x2 - x1) // 5, (y2 - y1) // 5))
    t = thickness + 1
    for (cx, cy), (dx, dy) in [
        ((x1, y1), (length, length)),
        ((x2, y1), (-length, length)),
        ((x1, y2), (length, -length)),
        ((x2, y2), (-length, -length)),
    ]:
        cv2.line(img, (cx, cy), (cx + dx, cy), colour, t, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy), colour, t, cv2.LINE_AA)


def _dashed_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    colour: tuple[int, int, int],
    thickness: int,
    dash: int = 8,
) -> None:
    """Draw a dashed rectangle to visually distinguish raw/untracked detections."""
    for (p1, p2) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        dist = int((dx * dx + dy * dy) ** 0.5)
        if dist == 0:
            continue
        for start in range(0, dist, dash * 2):
            end = min(dist, start + dash)
            sx = int(p1[0] + dx * start / dist)
            sy = int(p1[1] + dy * start / dist)
            ex = int(p1[0] + dx * end / dist)
            ey = int(p1[1] + dy * end / dist)
            cv2.line(img, (sx, sy), (ex, ey), colour, thickness, cv2.LINE_AA)


def line_normal_arrow(start: PointF, end: PointF, length: float) -> tuple[PointF, PointF]:
    """Arrow from the line midpoint pointing towards the IN side."""
    mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    dx, dy = end[0] - start[0], end[1] - start[1]
    norm = (dx * dx + dy * dy) ** 0.5 or 1.0
    nx, ny = -dy / norm, dx / norm  # right-hand normal in image coordinates
    return (mx, my), (mx + nx * length, my + ny * length)


class Annotator:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.scale = max(0.45, min(1.15, height / 860))
        self.thick = max(2, int(round(2 * self.scale)))

    def draw_zones(
        self,
        img: np.ndarray,
        zones: Sequence[tuple[str, Sequence[PointF]]],
        counts: Mapping[str, int] | None = None,
    ) -> None:
        overlay = img.copy()
        for i, (_, poly) in enumerate(zones):
            pts = np.array([_ipt(p) for p in poly], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], ZONE_COLOURS[i % len(ZONE_COLOURS)])
        cv2.addWeighted(overlay, 0.14, img, 0.86, 0, dst=img)
        for i, (name, poly) in enumerate(zones):
            colour = ZONE_COLOURS[i % len(ZONE_COLOURS)]
            pts = np.array([_ipt(p) for p in poly], dtype=np.int32)
            cv2.polylines(img, [pts], True, colour, self.thick, cv2.LINE_AA)
            text = name if counts is None else f"{name}: {counts.get(name, 0)}"
            top = min(pts, key=lambda p: p[1])
            _label(img, text, (int(top[0]), int(top[1]) - 4), colour, 0.48 * self.scale + 0.08)

    def draw_line(
        self,
        img: np.ndarray,
        start: PointF,
        end: PointF,
        name: str,
        entries: int | None = None,
        exits: int | None = None,
    ) -> None:
        cv2.line(img, _ipt(start), _ipt(end), CYAN, self.thick, cv2.LINE_AA)
        for p in (start, end):
            cv2.circle(img, _ipt(p), self.thick + 2, CYAN, -1, cv2.LINE_AA)
        a, b = line_normal_arrow(start, end, 38 * self.scale + 10)
        cv2.arrowedLine(img, _ipt(a), _ipt(b), IN_COLOUR, self.thick, cv2.LINE_AA, tipLength=0.35)
        text = name if entries is None else f"{name}  IN {entries}  OUT {exits}"
        _label(img, text, (_ipt(start)[0], _ipt(start)[1] - 8), CYAN, 0.48 * self.scale + 0.08)

    def draw_tracks(
        self,
        img: np.ndarray,
        detections: Sequence[Detection],
        trails: Mapping[int, Sequence[PointF]],
    ) -> None:
        font_scale = 0.44 * self.scale + 0.12
        text_thick = max(1, int(round(self.scale * 1.4)))

        # Draw motion trails first so bounding boxes and labels always stay crisp on top.
        for det in detections:
            if det.class_id == PERSON_CLASS_ID and det.track_id is not None:
                trail = trails.get(det.track_id, [])
                if len(trail) > 1:
                    pts = np.array([_ipt(p) for p in trail], dtype=np.int32)
                    cv2.polylines(img, [pts], False, track_colour(det.track_id), max(1, self.thick - 1), cv2.LINE_AA)

        # Draw non-person boxes first, then tracked people on top.
        ordered = sorted(detections, key=lambda d: d.class_id == PERSON_CLASS_ID)
        for det in ordered:
            colour = class_colour(det.class_name)
            x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, self.thick, cv2.LINE_AA)
            _corner_ticks(img, x1, y1, x2, y2, colour, self.thick)
            if det.class_id == PERSON_CLASS_ID:
                cv2.circle(img, _ipt(det.anchor), self.thick + 1, colour, -1, cv2.LINE_AA)
            label = format_detection_label(det)
            _label(img, label, (x1, y1), colour, font_scale, thickness=text_thick)

    def draw_raw_detections(self, img: np.ndarray, detections: Sequence[Detection]) -> None:
        """Draw dashed amber boxes for raw YOLO person detections not currently tracked by ByteTrack."""
        colour = (40, 165, 250)  # High-contrast amber (BGR)
        font_scale = 0.42 * self.scale + 0.10
        for det in detections:
            x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
            _dashed_rect(img, x1, y1, x2, y2, colour, max(1, self.thick - 1))
            _label(img, f"raw {det.class_name} {det.confidence:.2f}", (x1, y1), colour, font_scale, thickness=1)

    def draw_hud(self, img: np.ndarray, stats: Sequence[tuple[str, str]]) -> None:
        pad = int(10 * self.scale) + 4
        fs = 0.46 * self.scale + 0.14
        line_h = int(24 * self.scale) + 8
        width = int(235 * self.scale) + 64
        height = pad * 2 + line_h * (len(stats) + 1)
        overlay = img.copy()
        cv2.rectangle(overlay, (pad, pad), (pad + width, pad + height), CHARCOAL, -1)
        cv2.addWeighted(overlay, 0.82, img, 0.18, 0, dst=img)
        cv2.rectangle(img, (pad, pad), (pad + 3, pad + height), TEAL, -1)
        y = pad * 2 + line_h - 8
        cv2.putText(img, "TRACE", (pad * 2 + 4, y), FONT, fs + 0.08, TEAL, max(1, self.thick - 1), cv2.LINE_AA)
        for key, value in stats:
            y += line_h
            cv2.putText(img, key, (pad * 2 + 4, y), FONT, fs, MUTED, 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(value, FONT, fs, 1)
            cv2.putText(img, value, (pad + width - tw - pad, y), FONT, fs, TEXT, 1, cv2.LINE_AA)

    def render_trajectories(self, background: np.ndarray, paths: Mapping[int, Sequence[PointF]]) -> np.ndarray:
        img = (background.astype(np.float32) * 0.48).astype(np.uint8)
        for tid, path in paths.items():
            if len(path) < 2:
                continue
            colour = track_colour(tid)
            pts = np.array([_ipt(p) for p in path], dtype=np.int32)
            cv2.polylines(img, [pts], False, colour, self.thick, cv2.LINE_AA)
            cv2.circle(img, _ipt(path[0]), self.thick + 2, colour, -1, cv2.LINE_AA)
            cv2.circle(img, _ipt(path[-1]), self.thick + 2, (255, 255, 255), 1, cv2.LINE_AA)
        return img
