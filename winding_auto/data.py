"""Band loading: the sheet mask, Lasagna orientation fields and (optionally) the CT for a z band.

Everything is cached as uint8 zarr arrays at the native resolution of each store and decoded per
slice on access, so memory stays bounded whatever the band size.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from scipy import ndimage as ndi
from tqdm import tqdm

from .config import band_geometry
from .remote import cached_region, read_multiscale_scales
from .umbilicus import Umbilicus


def _level_url(root: str, level) -> str:
    return f"{root.rstrip('/')}/{level}"


def _resample_slice(arr: np.ndarray, shape: tuple[int, int], order: int = 1) -> np.ndarray:
    if tuple(arr.shape) == tuple(shape):
        return arr
    zoom = [t / s for t, s in zip(shape, arr.shape)]
    return ndi.zoom(arr, zoom, order=order, mode="nearest", grid_mode=True)


class Band:
    """All inputs for one z band at the work level; per-slice accessors return float32 (y, x) arrays."""

    def __init__(self, cfg: dict[str, Any], workers: int = 32, verbose: bool = True):
        self.cfg = cfg
        self.geom = band_geometry(cfg)
        self.work_level = int(cfg["work_level"])
        self.fit_level = int(cfg["scroll"]["fit_level"])
        self.factor = self.geom["factor"]
        self.workers = workers
        self.verbose = verbose
        self.cache = Path(cfg["cache_dir"]) / cfg["scroll"]["name"] / f"L{self.work_level}"
        w = self.geom["work"]
        self.shape = (w["z1"] - w["z0"], w["y1"] - w["y0"], w["x1"] - w["x0"])
        self.origin = np.array([w["z0"], w["y0"], w["x0"]], dtype=np.float64)  # work-frame origin
        self.umbilicus_fit = Umbilicus.load(cfg["scroll"]["umbilicus"])
        self._stores: dict[str, tuple[zarr.Array, float]] = {}

    # -- coordinate helpers -------------------------------------------------------------------
    def fit_to_work(self, pts_zyx: np.ndarray) -> np.ndarray:
        """Fit-frame voxel coordinates -> band array indices (float), pixel-centre convention."""
        p = np.asarray(pts_zyx, dtype=np.float64)
        return (p + 0.5) / self.factor - 0.5 - self.origin

    def work_to_fit(self, idx_zyx: np.ndarray) -> np.ndarray:
        p = np.asarray(idx_zyx, dtype=np.float64)
        return (p + self.origin + 0.5) * self.factor - 0.5

    def umbilicus_yx(self, z_work: float) -> np.ndarray:
        """Umbilicus position (y, x) in band array indices at a work-frame slice index."""
        z_fit = self.work_to_fit(np.array([z_work, 0, 0]))[0]
        yx_fit = self.umbilicus_fit.at(z_fit)
        return self.fit_to_work(np.array([z_fit, yx_fit[0], yx_fit[1]]))[1:]

    # -- stores ---------------------------------------------------------------------------------
    def _progress(self, it, total):
        return tqdm(it, total=total, disable=not self.verbose, leave=False)

    def _fetch(self, name: str, url: str, scale_vs_fit: float) -> zarr.Array:
        """Cache the band from a store whose voxels are `scale_vs_fit` fit-voxels wide."""
        g = self.geom["fit"]
        s = float(scale_vs_fit)
        sl = [slice(int(g["z0"] / s), int(np.ceil(g["z1"] / s))),
              slice(int(g["y0"] / s), int(np.ceil(g["y1"] / s))),
              slice(int(g["x0"] / s), int(np.ceil(g["x1"] / s)))]
        return cached_region(self.cache, name, url, sl, workers=self.workers, progress=self._progress)

    def store(self, key: str) -> tuple[zarr.Array, float]:
        """Cached uint8 array for `key` in (surface, nx, ny, cos, grad_mag, ct) and its scale vs work."""
        if key in self._stores:
            return self._stores[key]
        sc = self.cfg["scroll"]
        if key == "surface":
            base = 1.0 if sc.get("surface_level0_is_fit_level", True) else 2.0 ** (-self.fit_level)
            scales = read_multiscale_scales(sc["surface_url"])
            want = float(self.factor) / base
            cands = [(s, p) for p, s in scales.items() if s <= want + 1e-6]
            s, lvl = max(cands)
            arr = self._fetch(f"surface_L{lvl}", _level_url(sc["surface_url"], lvl), s * base)
            rel = (s * base) / self.factor
        elif key == "ct":
            arr = self._fetch(f"ct_L{self.work_level}", _level_url(sc["volume_url"], self.work_level), float(self.factor))
            rel = 1.0
        else:
            grp = int(sc["lasagna_groups"][key])
            url = f"{sc['lasagna_root'].rstrip('/')}/{sc['lasagna_prefix']}_{key}.ome.zarr/{grp}"
            s = 2.0 ** grp / 2.0 ** self.fit_level  # Lasagna store level 0 is the scan level 0
            arr = self._fetch(f"lasagna_{key}_g{grp}", url, s)
            rel = s / self.factor
        self._stores[key] = (arr, rel)
        return self._stores[key]

    def prefetch(self, keys=("surface", "nx", "ny", "cos", "grad_mag")) -> None:
        for k in keys:
            arr, rel = self.store(k)
            if self.verbose:
                print(f"cached {k}: shape {arr.shape} scale-vs-work {rel}", flush=True)

    # -- per-slice access -------------------------------------------------------------------------
    def _raw_slice(self, key: str, z_work: int) -> np.ndarray:
        arr, rel = self.store(key)
        zi = int(round((z_work + 0.5) / rel - 0.5))
        zi = min(max(zi, 0), arr.shape[0] - 1)
        return arr[zi]

    def slice(self, z_work: int, keys=("surface", "nx", "ny", "cos")) -> dict[str, np.ndarray]:
        """Decoded float32 (y, x) arrays at the work level for one slice of the band."""
        out: dict[str, np.ndarray] = {}
        shape = self.shape[1:]
        for key in keys:
            raw = self._raw_slice(key, z_work)
            if key == "surface":
                f = raw.astype(np.float32) / 255.0
                f = _resample_slice(f, shape, order=1)
            elif key in ("nx", "ny"):
                f = (raw.astype(np.float32) - 128.0) / 127.0
                f[raw == 0] = 0.0
                f = _resample_slice(f, shape, order=1)
            elif key == "cos":
                f = _resample_slice(raw.astype(np.float32) / 255.0, shape, order=1)
            elif key == "grad_mag":
                f = _resample_slice(raw.astype(np.float32) / 1000.0, shape, order=1)
            elif key == "ct":
                f = _resample_slice(raw.astype(np.float32), shape, order=1)
            else:
                raise KeyError(key)
            out[key] = f
        out["umbilicus_yx"] = self.umbilicus_yx(z_work)
        return out
