"""Formatting and image helpers for the dashboard."""

from __future__ import annotations

import base64
import os
import tempfile

import cv2
import numpy as np


def fmt_seconds(s: float | None) -> str:
    if s is None:
        return "—"
    if s < 60:
        return f"{s:.1f}s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{int(m)}:{sec:04.1f}"
    h, m = divmod(m, 60)
    return f"{int(h)}:{int(m):02d}:{int(sec):02d}"


def fmt_num(v: float, digits: int = 1) -> str:
    return f"{v:,.{digits}f}" if isinstance(v, float) and not float(v).is_integer() else f"{int(v):,}"


def first_frame(data: bytes, suffix: str) -> tuple[np.ndarray | None, dict]:
    """Decode the first frame (RGB) and basic metadata from raw video bytes."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        info = {
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        }
        cap.release()
        if not ok or frame is None:
            return None, info
        info["height"], info["width"] = frame.shape[:2]
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), info
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def rgb_to_data_uri(rgb: np.ndarray, max_width: int = 1100) -> tuple[str, int, int]:
    """Encode an RGB array as a JPEG data URI (downscaled), returning (uri, width, height)."""
    h, w = rgb.shape[:2]
    if w > max_width:
        rgb = cv2.resize(rgb, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Could not encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(), rgb.shape[1], rgb.shape[0]


def bytes_to_rgb(data: bytes) -> np.ndarray | None:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def parse_points(text: str) -> list[tuple[float, float]]:
    """Parse 'x,y; x,y; ...' (percent, 0-100) into normalised [0,1] tuples."""
    pts = []
    for chunk in str(text).replace("\n", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.replace(" ", ",").split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"'{chunk}' is not an 'x,y' pair")
        x, y = float(parts[0]), float(parts[1])
        if not (0 <= x <= 100 and 0 <= y <= 100):
            raise ValueError(f"({x:g}, {y:g}) is outside 0–100%")
        pts.append((x / 100.0, y / 100.0))
    if len(pts) < 3:
        raise ValueError("a zone needs at least 3 points")
    return pts
