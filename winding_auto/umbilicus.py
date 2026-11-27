"""Umbilicus curve in the fit frame (same JSON as villa/spiral-fitting: control_points with x,y,z)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Umbilicus:
    """Piecewise-linear umbilicus x(z), y(z) with linear extrapolation outside the control range."""

    def __init__(self, control_points_zyx: np.ndarray):
        pts = np.asarray(control_points_zyx, dtype=np.float64)
        order = np.argsort(pts[:, 0])
        self.zyx = pts[order]

    @classmethod
    def load(cls, path: str | Path, scale: float = 1.0) -> "Umbilicus":
        doc = json.loads(Path(path).read_text())
        cps = doc["control_points"] if isinstance(doc, dict) else doc
        pts = np.array([[c["z"], c["y"], c["x"]] for c in cps], dtype=np.float64) * scale
        return cls(pts)

    def scaled(self, factor: float) -> "Umbilicus":
        return Umbilicus(self.zyx * factor)

    def at(self, z: np.ndarray | float) -> np.ndarray:
        """Return (..., 2) array of (y, x) at the given z values."""
        z = np.asarray(z, dtype=np.float64)
        zs = self.zyx[:, 0]
        y = np.interp(z, zs, self.zyx[:, 1])
        x = np.interp(z, zs, self.zyx[:, 2])
        # linear extrapolation beyond the ends
        if zs.size >= 2:
            lo = z < zs[0]
            hi = z > zs[-1]
            if np.any(lo):
                sy = (self.zyx[1, 1] - self.zyx[0, 1]) / (zs[1] - zs[0])
                sx = (self.zyx[1, 2] - self.zyx[0, 2]) / (zs[1] - zs[0])
                y = np.where(lo, self.zyx[0, 1] + sy * (z - zs[0]), y)
                x = np.where(lo, self.zyx[0, 2] + sx * (z - zs[0]), x)
            if np.any(hi):
                sy = (self.zyx[-1, 1] - self.zyx[-2, 1]) / (zs[-1] - zs[-2])
                sx = (self.zyx[-1, 2] - self.zyx[-2, 2]) / (zs[-1] - zs[-2])
                y = np.where(hi, self.zyx[-1, 1] + sy * (z - zs[-1]), y)
                x = np.where(hi, self.zyx[-1, 2] + sx * (z - zs[-1]), x)
        return np.stack([y, x], axis=-1)
