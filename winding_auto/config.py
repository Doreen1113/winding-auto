from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text())
    if overrides:
        for key, value in overrides.items():
            node = cfg
            parts = key.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = value
    return cfg


def parse_override(s: str) -> tuple[str, Any]:
    key, _, raw = s.partition("=")
    return key.strip(), yaml.safe_load(raw)


def band_geometry(cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve the band in fit-frame and work-frame voxel coordinates (chunk aligned at work level)."""
    from .umbilicus import Umbilicus

    sc = cfg["scroll"]
    f = 2 ** (cfg["work_level"] - sc["fit_level"])  # fit voxels per work voxel
    band = copy.deepcopy(cfg["band"])
    z0, z1 = int(band["z_begin"]), int(band["z_end"])
    if band.get("xy_bbox"):
        y0, y1, x0, x1 = band["xy_bbox"]
    else:
        um = Umbilicus.load(sc["umbilicus"])
        yx = um.at(np.arange(z0, z1, 25))
        r = float(band.get("radius", 3400))
        y0, x0 = yx.min(0) - r
        y1, x1 = yx.max(0) + r
    align = 64 * f
    def lo(v):
        return int(max(0, (v // align) * align))
    def hi(v):
        return int(((v + align - 1) // align) * align)
    fit = dict(z0=lo(z0), z1=hi(z1), y0=lo(y0), y1=hi(y1), x0=lo(x0), x1=hi(x1))
    work = {k: v // f for k, v in fit.items()}
    return {"factor": f, "fit": fit, "work": work}

