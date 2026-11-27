"""Agreement of a dense winding field with human same-/relative-winding point collections."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from .data import Band
from .field import WindingField
from .pcl import Collection


@dataclass
class PairResult:
    collection: str
    kind: str              # "relative" | "same"
    truth: float           # annotated winding difference between consecutive points
    pred: float            # field winding difference
    conf: float            # min confidence of the two points
    spacing: float         # local sheet spacing (work voxels) at the pair
    z_fit: float


def _band_points(band: Band, c: Collection) -> np.ndarray:
    return band.fit_to_work(c.points_zyx)


def _in_band(band: Band, q: np.ndarray, zs: np.ndarray) -> np.ndarray:
    H, W = band.shape[1:]
    return (q[:, 0] >= zs.min() - 0.5) & (q[:, 0] <= zs.max() + 0.5) & (q[:, 1] >= 0) & (q[:, 1] < H - 1) & (q[:, 2] >= 0) & (q[:, 2] < W - 1)


def pair_results(band: Band, field: WindingField, cols: dict[str, Collection], kind: str, conf_model=None) -> list[PairResult]:
    """Consecutive annotated pairs vs. the field.  With conf_model the confidence of each pair is the
    calibrated probability of agreement (features from the nearest solved slice)."""
    from .confidence import pair_features, slice_feature_maps
    jobs = []
    for cid, c in cols.items():
        q = _band_points(band, c)
        ok = _in_band(band, q, field.zs)
        w = c.wind if kind == "relative" else np.zeros(len(q))
        keep = ok & np.isfinite(w)
        idx = np.flatnonzero(keep)
        if len(idx) < 2:
            continue
        for a, b in zip(idx[:-1], idx[1:]):
            jobs.append((cid, q[a], q[b], float(w[b] - w[a]), float(c.points_zyx[a, 0])))
    if not jobs:
        return []
    A = np.array([j[1] for j in jobs]); B = np.array([j[2] for j in jobs])
    pred = field.winding_difference(A, B)
    sp = field._interp(field.spacing, 0.5 * (A + B))
    conf = np.minimum(field.confidence_at(A), field.confidence_at(B))
    if conf_model is not None:
        ks = np.array([int(np.argmin(np.abs(field.zs - a[0]))) for a in A])
        for k in np.unique(ks):
            m = ks == k
            surf = band.slice(int(field.zs[k]), keys=("surface",))["surface"]
            maps = slice_feature_maps(field, int(k), surf)
            conf[m] = conf_model(kind, pair_features(maps, field.umb_yx[k], A[m][:, 1:], B[m][:, 1:]))
    return [PairResult(j[0], kind, j[3], float(pred[i]), float(conf[i]), float(sp[i]), j[4]) for i, j in enumerate(jobs)]


def summarize(pairs: list[PairResult], conf_threshold: float = 0.0) -> dict:
    sel = [p for p in pairs if p.conf >= conf_threshold]
    if not sel:
        return {"n_pairs": 0}
    err = np.array([p.pred - p.truth for p in sel])
    rounded_ok = np.abs(np.round([p.pred for p in sel]) - np.array([p.truth for p in sel])) < 0.5
    res = {
        "n_pairs": len(sel),
        "n_pairs_total": len(pairs),
        "coverage": len(sel) / max(len(pairs), 1),
        "agreement_rounded": float(rounded_ok.mean()),
        "within_0.25": float((np.abs(err) < 0.25).mean()),
        "within_0.5": float((np.abs(err) < 0.5).mean()),
        "mae": float(np.abs(err).mean()),
        "median_abs_err": float(np.median(np.abs(err))),
        "bias": float(err.mean()),
        "hist_edges": [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5],
        "hist": np.histogram(err, bins=[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]).tolist()[0] if False else np.histogram(np.clip(err, -2.4, 2.4), bins=[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])[0].tolist(),
    }
    # by local spacing (compressed vs normal)
    sp = np.array([p.spacing for p in sel])
    for name, m in (("compressed(<0.7 median spacing)", sp < 0.7 * np.median(sp)), ("normal", sp >= 0.7 * np.median(sp))):
        if m.any():
            res[f"agreement_{name}"] = float(rounded_ok[m].mean())
            res[f"n_{name}"] = int(m.sum())
    return res


def collection_level(pairs: list[PairResult]) -> dict:
    """Per-collection cumulative error (sum of consecutive differences) for same-winding chains."""
    by = {}
    for p in pairs:
        by.setdefault(p.collection, []).append(p)
    spread_ok = []
    for cid, ps in by.items():
        cum = np.cumsum([q.pred - q.truth for q in ps])
        spread_ok.append(float(np.ptp(np.append(cum, 0.0)) < 0.5))
    return {"n_collections": len(by), "fraction_consistent_collections": float(np.mean(spread_ok)) if spread_ok else float("nan")}


def dump(pairs: list[PairResult], path: str) -> None:
    with open(path, "w") as f:
        json.dump([asdict(p) for p in pairs], f)
