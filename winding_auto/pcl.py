"""Point collections in the VC3D / spiral-fitting JSON format.

Schema (volume-cartographer PointCollections.cpp, spiral-fitting/point_collection.py)::

    {"vc_pointcollections_json_version": "1",
     "collections": {"<id>": {"name": str, "color": [r,g,b], "metadata": {"winding_is_absolute": bool},
                              "autoFillMode": int, "autoFillConstant": float,
                              "points": {"<id>": {"p": [x, y, z], "wind_a": float|null, "creation_time": int}}}}}

Points are stored as ``p = [x, y, z]`` in fit-frame voxels.  Larger ``wind_a`` means further from the
umbilicus.  A collection without ``wind_a`` is a same-winding collection.  Extra keys are ignored by
both readers, so we add a per-collection ``metadata.confidence`` and a per-point ``confidence``.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Collection:
    name: str
    points_zyx: np.ndarray            # (n, 3) fit-frame voxels, z,y,x
    wind: np.ndarray | None = None    # (n,) relative winding annotations or None (same winding)
    confidence: float = 1.0
    point_confidence: np.ndarray | None = None
    color: tuple[float, float, float] = (0.2, 0.7, 0.9)
    extra: dict = field(default_factory=dict)

    @property
    def is_relative(self) -> bool:
        return self.wind is not None and np.isfinite(self.wind).any()


def read_collections(path: str | Path) -> dict[str, Collection]:
    doc = json.loads(Path(path).read_text())
    if str(doc.get("vc_pointcollections_json_version")) != "1":
        raise ValueError(f"{path}: unsupported point collection version {doc.get('vc_pointcollections_json_version')!r}")
    out: dict[str, Collection] = {}
    for cid, c in doc["collections"].items():
        pts = sorted(c.get("points", {}).items(), key=lambda kv: int(kv[0]))
        if not pts:
            continue
        p = np.array([[pt["p"][2], pt["p"][1], pt["p"][0]] for _, pt in pts], dtype=np.float64)
        w = np.array([np.nan if pt.get("wind_a") is None else float(pt["wind_a"]) for _, pt in pts])
        conf = np.array([float(pt.get("confidence", 1.0)) for _, pt in pts])
        out[str(cid)] = Collection(
            name=c.get("name", str(cid)), points_zyx=p, wind=None if np.all(np.isnan(w)) else w,
            confidence=float(c.get("metadata", {}).get("confidence", 1.0)), point_confidence=conf,
            color=tuple(c.get("color", (0.2, 0.7, 0.9))), extra={"metadata": c.get("metadata", {})})
    return out


def write_collections(path: str | Path, cols: list[Collection], absolute: bool = False, source: str = "winding-auto") -> None:
    now = int(time.time() * 1000)
    doc = {"vc_pointcollections_json_version": "1", "collections": {}}
    pid = 1
    for i, c in enumerate(cols, start=1):
        pts = {}
        for j, zyx in enumerate(c.points_zyx):
            entry = {"p": [float(zyx[2]), float(zyx[1]), float(zyx[0])], "creation_time": now,
                     "wind_a": None if c.wind is None or not np.isfinite(c.wind[j]) else float(c.wind[j])}
            if c.point_confidence is not None:
                entry["confidence"] = float(c.point_confidence[j])
            pts[str(pid)] = entry
            pid += 1
        meta = {"winding_is_absolute": bool(absolute), "confidence": float(c.confidence), "source": source}
        meta.update({k: v for k, v in c.extra.items() if k != "metadata"})
        doc["collections"][str(i)] = {
            "name": c.name, "color": [float(v) for v in c.color], "metadata": meta,
            "autoFillMode": 0, "autoFillConstant": 0.0, "points": pts}
    Path(path).write_text(json.dumps(doc, indent=1))


def filter_band(cols: dict[str, Collection], z0: float, z1: float, min_points: int = 1) -> dict[str, Collection]:
    """Keep the points of each collection that fall into [z0, z1); drop collections that become too small."""
    out = {}
    for k, c in cols.items():
        m = (c.points_zyx[:, 0] >= z0) & (c.points_zyx[:, 0] < z1)
        if m.sum() < min_points:
            continue
        out[k] = Collection(c.name, c.points_zyx[m], None if c.wind is None else c.wind[m], c.confidence,
                            None if c.point_confidence is None else c.point_confidence[m], c.color, c.extra)
    return out
