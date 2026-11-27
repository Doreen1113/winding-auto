"""Per-constraint confidence from local properties of the solved field.

Features are computed per solved slice (Gaussian-averaged over valid pixels, sigma = 8 work voxels)
and read at the two endpoints of a constraint pair.  A logistic model calibrated on a development
band (experiments/fit_confidence.py, configs/confidence_paris4.json) maps them to the probability
that the pair agrees with a human annotation (|error| <= 0.25 winding for same-winding pairs,
<= 0.5 for relative pairs).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .features import structure_tensor_normals, wrap

FEATURES = ["valid_frac", "grad_ratio", "grad_ratio_dev", "drift", "misfit", "spacing", "radius", "length", "mask_frac", "coh"]
_MIN_AT_ENDPOINTS = {"valid_frac", "mask_frac", "coh"}


def slice_feature_maps(field, k: int, mask: np.ndarray, sigma: float = 8.0) -> dict[str, np.ndarray]:
    nx, ny, coh = structure_tensor_normals(mask, 1.5, 10.0)
    u = np.asarray(field.u[k], dtype=np.float32)
    th = field.theta_slice(k)
    v = np.asarray(field.valid[k]).astype(np.float32)
    gy = np.zeros_like(u); gx = np.zeros_like(u)
    gy[1:-1] = (u[2:] - u[:-2]) / 2 + field.sense * wrap(th[2:] - th[:-2]) / (4 * np.pi)
    gx[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / 2 + field.sense * wrap(th[:, 2:] - th[:, :-2]) / (4 * np.pi)
    sp = np.asarray(field.spacing[k], dtype=np.float32)
    S = lambda a: ndi.gaussian_filter(a, sigma)
    den = np.maximum(S(v), 1e-3)
    gn = np.abs(gx * nx + gy * ny) * sp
    return {
        "valid_frac": S(v),
        "grad_ratio": S(gn * v) / den,
        "grad_ratio_dev": S(np.abs(gn - 1) * v) / den,
        "drift": S(np.abs(gx * ny - gy * nx) * v) / den,
        "misfit": S(np.asarray(field.residual[k], dtype=np.float32) * v) / den,
        "spacing": sp,
        "mask_frac": S((mask > 0.5).astype(np.float32)),
        "coh": S(coh),
    }


def pair_features(maps: dict[str, np.ndarray], umb_yx: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(n, len(FEATURES)) features for pairs with endpoints A, B given as (n, 2) (y, x) band indices."""
    M = 0.5 * (A + B)
    cols = []
    for name in FEATURES:
        if name == "radius":
            cols.append(np.hypot(M[:, 0] - umb_yx[0], M[:, 1] - umb_yx[1]))
        elif name == "length":
            cols.append(np.linalg.norm(B - A, axis=1))
        else:
            fa = ndi.map_coordinates(maps[name], [A[:, 0], A[:, 1]], order=1, mode="nearest")
            fb = ndi.map_coordinates(maps[name], [B[:, 0], B[:, 1]], order=1, mode="nearest")
            cols.append(np.minimum(fa, fb) if name in _MIN_AT_ENDPOINTS else np.maximum(fa, fb))
    return np.stack(cols, 1)


class ConfidenceModel:
    def __init__(self, path: str | Path | None):
        self.m = json.loads(Path(path).read_text()) if path and Path(path).exists() else None

    def __call__(self, kind: str, F: np.ndarray) -> np.ndarray:
        if self.m is None or kind not in self.m:
            return np.ones(len(F))
        m = self.m[kind]
        idx = [FEATURES.index(n) for n in m["features"]]
        X = F[:, idx].astype(np.float64)
        for j, n in enumerate(m["features"]):
            if n in m.get("log_features", []):
                X[:, j] = np.log1p(X[:, j])
        z = (X - np.array(m["mean"])) / np.array(m["std"])
        return 1.0 / (1.0 + np.exp(-(z @ np.array(m["coef"]) + m["intercept"])))
