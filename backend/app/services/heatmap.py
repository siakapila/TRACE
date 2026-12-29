"""Presence heatmaps.

Every processed frame, each tracked person's anchor point adds +1 to a
down-scaled accumulation grid. The result measures *person-frames* per
location - i.e. where people spend time, not just where they pass. The grid is
blurred, normalised and colour-mapped for display.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from app.services.geometry import PointF


class HeatmapAccumulator:
    def __init__(self, width: int, height: int, scale: float = 0.25) -> None:
        self.width = width
        self.height = height
        self.scale = scale
        self._gw = max(1, int(round(width * scale)))
        self._gh = max(1, int(round(height * scale)))
        self.grid = np.zeros((self._gh, self._gw), dtype=np.float32)
        self.samples = 0

    def add(self, points: Iterable[PointF]) -> None:
        for x, y in points:
            gx = min(self._gw - 1, max(0, int(x * self.scale)))
            gy = min(self._gh - 1, max(0, int(y * self.scale)))
            self.grid[gy, gx] += 1.0
            self.samples += 1

    def density(self) -> np.ndarray:
        """Blurred density normalised to [0, 1] at grid resolution."""
        if self.samples == 0:
            return np.zeros_like(self.grid)
        sigma = max(2.0, 0.02 * max(self._gw, self._gh))
        blurred = cv2.GaussianBlur(self.grid, (0, 0), sigmaX=sigma, sigmaY=sigma)
        peak = float(blurred.max())
        return blurred / peak if peak > 0 else blurred

    def coarse_grid(self, cols: int = 64) -> list[list[float]]:
        """A small grid suitable for JSON / interactive plotting."""
        dens = self.density()
        rows = max(1, int(round(cols * self.height / self.width)))
        small = cv2.resize(dens, (cols, rows), interpolation=cv2.INTER_AREA)
        if small.max() > 0:
            small = small / small.max()
        return np.round(small, 3).tolist()

    def render(self, background: np.ndarray, alpha: float = 0.6) -> np.ndarray:
        """Overlay the colour-mapped density on a BGR background image."""
        dens = cv2.resize(self.density(), (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        colour = cv2.applyColorMap((dens * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        base = (background.astype(np.float32) * 0.55).astype(np.uint8)  # darken backdrop
        weight = np.clip(dens * 1.6, 0, 1)[..., None] * alpha
        out = base.astype(np.float32) * (1 - weight) + colour.astype(np.float32) * weight
        return out.astype(np.uint8)
