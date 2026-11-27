"""Turn a dense winding field into same-winding and relative-winding point collections.

Relative-winding collections: along rays from the umbilicus, one point per sheet crossing (where the
field crosses an integer), numbered 1, 2, 3, ... outward.  Same-winding collections: points sampled
along the zero level set of ``sin(2 pi w)`` (the sheets) within one slice, and vertical chains that
follow one sheet across the solved slices.  Every point and collection carries a confidence in [0, 1].
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from .data import Band
from .field import WindingField
from .pcl import Collection


def _frac_field(field: WindingField, k: int) -> tuple[np.ndarray, np.ndarray]:
    w = field.w_slice(k)
    return np.sin(2 * np.pi * w), np.cos(2 * np.pi * w)


def _conf_slice(field: WindingField, k: int, surface: np.ndarray, p: dict) -> np.ndarray:
    """Per-voxel confidence for one solved slice: valid, low residual, and papyrus nearby."""
    res = np.asarray(field.residual[k], dtype=np.float32)
    c = np.exp(-res / p.get("residual_scale", 0.05))
    near = ndi.maximum_filter(surface, size=int(p.get("surface_search", 5)) * 2 + 1)
    c = c * np.clip(near, 0, 1) * field.valid[k]
    return c.astype(np.float32)


def _score_chain(conf_model, kind, maps, umb, pts_yx):
    """Per-pair confidences of a chain (pairs i, i+1) and the chain confidence (minimum)."""
    from .confidence import pair_features
    if conf_model is None or maps is None or len(pts_yx) < 2:
        c = np.ones(max(len(pts_yx) - 1, 1))
        return c, float(c.min())
    F = pair_features(maps, umb, pts_yx[:-1], pts_yx[1:])
    c = conf_model(kind, F)
    return c, float(c.min())


def _split_chain(n: int, max_pts: int, min_pts: int) -> list[tuple[int, int]]:
    """Split indices 0..n-1 into consecutive windows of at most max_pts points (overlapping by one
    point, so neighbouring windows still share a relation) with at least min_pts points."""
    out, s0 = [], 0
    while s0 < n - 1:
        e = min(s0 + max_pts, n)
        if e - s0 >= min_pts:
            out.append((s0, e))
        s0 = e - 1
    return out


def relative_collections(band: Band, field: WindingField, p: dict, rng: np.random.Generator,
                         conf_model=None) -> list[Collection]:
    """Points where the field crosses integers along rays from the umbilicus, grouped into short chains
    numbered outward (wind_a = 1, 2, ...)."""
    from .confidence import slice_feature_maps
    out: list[Collection] = []
    n_ang = int(p.get("rays_per_slice", 36))
    z_every = int(p.get("relative_slice_every", 8))
    min_valid = float(p.get("min_confidence", 0.3))
    max_pts = int(p.get("relative_max_points", 3))
    min_pts = int(p.get("relative_min_points", 2))
    H, W = band.shape[1:]
    for k in range(0, len(field.zs), z_every):
        z = int(field.zs[k])
        surf = band.slice(z, keys=("surface",))["surface"]
        conf = _conf_slice(field, k, surf, p)
        maps = slice_feature_maps(field, k, surf) if conf_model is not None else None
        w = field.w_slice(k)
        umb = band.umbilicus_yx(z)
        tiers = [(n_ang, float(p.get("core_radius", 20.0)), 0.0)]
        for i, r_start in enumerate(p.get("ray_tier_radii", [400.0, 800.0, 1200.0])):
            tiers.append((n_ang * 2 ** (i + 1), float(r_start), 0.5))
        jitter = rng.uniform(0, 1)
        rays = []
        for n, r_start, off in tiers:
            for j in range(n):
                if off and j % 2 == 0:
                    continue
                rays.append(((j + jitter) * (2 * np.pi / n), r_start))
        for a, r_start in rays:
            dy, dx = np.sin(a), np.cos(a)
            rmax = min((H - 2 - umb[0]) / dy if dy > 0 else (umb[0] - 1) / -dy if dy < 0 else 1e9,
                       (W - 2 - umb[1]) / dx if dx > 0 else (umb[1] - 1) / -dx if dx < 0 else 1e9)
            if rmax <= r_start + 5:
                continue
            r = np.arange(r_start, rmax, 0.5)
            yy, xx = umb[0] + r * dy, umb[1] + r * dx
            wv = ndi.map_coordinates(w, [yy, xx], order=1, mode="nearest")   # theta constant: no cut
            cv = ndi.map_coordinates(conf, [yy, xx], order=1, mode="nearest")
            fl = np.floor(wv)
            cross = np.flatnonzero(np.diff(fl) != 0)
            runs, cur, last_r = [], [], None
            for i in cross:
                target = max(fl[i], fl[i + 1])
                t = float(np.clip((target - wv[i]) / max(wv[i + 1] - wv[i], 1e-6), 0, 1))
                ri = r[i] + 0.5 * t
                ok = cv[i] >= min_valid and cv[i + 1] >= min_valid and 0 < wv[i + 1] - wv[i] < 0.5
                step_ok = last_r is not None and (p["min_spacing"] <= ri - last_r <= p["max_spacing"])
                if not ok:
                    if cur: runs.append(cur)
                    cur, last_r = [], None
                    continue
                if cur and not step_ok:
                    runs.append(cur); cur = []
                cur.append((umb[0] + ri * dy, umb[1] + ri * dx, int(target)))
                last_r = ri
            if cur: runs.append(cur)
            for run_ in runs:
                arr = np.array(run_, dtype=float)
                for s0, e0 in _split_chain(len(arr), max_pts, min_pts):
                    seg = arr[s0:e0]
                    pc, cc = _score_chain(conf_model, "relative", maps, umb, seg[:, :2])
                    pts = np.column_stack([np.full(len(seg), z, float), seg[:, :2]])
                    ptc = np.minimum(np.append(pc, pc[-1]), np.insert(pc, 0, pc[0]))
                    out.append(Collection(name=f"auto_rel_z{z}_a{int(np.degrees(a)) % 360}_{len(out)}", points_zyx=band.work_to_fit(pts),
                                          wind=seg[:, 2] - seg[0, 2] + 1, confidence=cc, point_confidence=ptc.astype(np.float32),
                                          color=(0.9, 0.3, 0.2)))
    return out


def same_winding_collections(band: Band, field: WindingField, p: dict, rng: np.random.Generator,
                             conf_model=None) -> list[Collection]:
    """Short chains along the integer level sets of w (predicted sheets) within a slice."""
    from .confidence import slice_feature_maps
    out: list[Collection] = []
    z_every = int(p.get("same_slice_every", 8))
    min_conf = float(p.get("min_confidence", 0.3))
    step = float(p.get("same_point_spacing", 10.0))
    max_pts = int(p.get("same_max_points", 4))
    min_pts = int(p.get("same_min_points", 2))
    max_turn = np.radians(p.get("same_max_angle_deg", 200.0))
    for k in range(0, len(field.zs), z_every):
        z = int(field.zs[k])
        surf = band.slice(z, keys=("surface",))["surface"]
        conf = _conf_slice(field, k, surf, p)
        s, c = _frac_field(field, k)
        maps = slice_feature_maps(field, k, surf) if conf_model is not None else None
        good = conf >= min_conf
        # zero level set of sin(2 pi w) where cos(2 pi w) > 0  (w integer, i.e. on a sheet)
        f = np.where(good, s, np.nan)
        contours = measure.find_contours(f, 0.0)
        umb = band.umbilicus_yx(z)
        for cont in contours:
            if len(cont) < 2:
                continue
            # keep the part on the cos > 0 branch
            cc = ndi.map_coordinates(c, [cont[:, 0], cont[:, 1]], order=1, mode="nearest")
            keep = cc > 0.3
            # split into runs
            idx = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]])))
            for a, b in zip(idx[::2], idx[1::2]):
                seg = cont[a:b]
                if len(seg) < 2:
                    continue
                # arc-length resampling
                d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
                if d[-1] < step * (min_pts - 1):
                    continue
                samples = np.arange(0, d[-1], step)
                pts = np.stack([np.interp(samples, d, seg[:, 0]), np.interp(samples, d, seg[:, 1])], 1)
                cf = ndi.map_coordinates(conf, [pts[:, 0], pts[:, 1]], order=1, mode="nearest")
                th = np.arctan2(pts[:, 0] - umb[0], pts[:, 1] - umb[1])
                # chunk by max points and angular extent
                start = 0
                while start < len(pts):
                    end = min(start + max_pts, len(pts))
                    dth = np.abs(np.cumsum(np.concatenate([[0], (np.diff(th[start:end]) + np.pi) % (2 * np.pi) - np.pi])))
                    cut = np.flatnonzero(dth > max_turn)
                    if cut.size:
                        end = start + int(cut[0])
                    if end - start >= min_pts:
                        seg = pts[start:end]
                        pc, cc = _score_chain(conf_model, "same", maps, umb, seg)
                        cc = min(cc, float(cf[start:end].min())) if conf_model is None else cc
                        ptc = np.minimum(np.append(pc, pc[-1]), np.insert(pc, 0, pc[0]))
                        q = np.column_stack([np.full(end - start, z, dtype=float), seg])
                        out.append(Collection(name=f"auto_same_z{z}_{len(out)}", points_zyx=band.work_to_fit(q), wind=None,
                                              confidence=cc, point_confidence=ptc.astype(np.float32), color=(0.1, 0.7, 0.6)))
                    start = max(end - 1, start + 1) if end < len(pts) else len(pts)
    return out


def vertical_same_winding_collections(band: Band, field: WindingField, p: dict, rng: np.random.Generator) -> list[Collection]:
    """Chains that follow one sheet across the solved slices (constrain z coherence)."""
    out: list[Collection] = []
    min_conf = float(p.get("min_confidence", 0.3))
    n_seeds = int(p.get("vertical_seeds", 200))
    min_pts = int(p.get("vertical_min_points", 4))
    nz = len(field.zs)
    if nz < min_pts:
        return out
    z_step = int(p.get("vertical_slice_step", 2))
    k0 = 0
    surf0 = band.slice(int(field.zs[k0]), keys=("surface",))["surface"]
    conf0 = _conf_slice(field, k0, surf0, p)
    s0, c0 = _frac_field(field, k0)
    cand = np.argwhere((np.abs(s0) < 0.1) & (c0 > 0.9) & (conf0 >= min_conf))
    if len(cand) == 0:
        return out
    cand = cand[rng.choice(len(cand), size=min(n_seeds, len(cand)), replace=False)]
    confs = {k0: conf0}
    for seed in cand:
        pts, cf = [], []
        y, x = float(seed[0]), float(seed[1])
        # w value to track
        wref = None
        for k in range(k0, nz, z_step):
            if k not in confs:
                confs[k] = _conf_slice(field, k, band.slice(int(field.zs[k]), keys=("surface",))["surface"], p)
            w = field.w_slice(k)
            # local 1-D search along the normal (approximated by the gradient of w) for the integer crossing
            yi, xi = int(round(y)), int(round(x))
            if not (2 <= yi < w.shape[0] - 2 and 2 <= xi < w.shape[1] - 2):
                break
            gy = (w[yi + 1, xi] - w[yi - 1, xi]) / 2
            gx = (w[yi, xi + 1] - w[yi, xi - 1]) / 2
            gn = np.hypot(gy, gx)
            if gn < 1e-4 or gn > 1.0:
                break
            if wref is None:
                wref = np.round(w[yi, xi])
            # Newton step toward w == wref (one or two steps), only if close
            for _ in range(2):
                yi2, xi2 = int(round(y)), int(round(x))
                if not (1 <= yi2 < w.shape[0] - 1 and 1 <= xi2 < w.shape[1] - 1):
                    break
                dw = w[yi2, xi2] - wref
                if abs(dw) > 0.6:
                    break
                y -= dw * gy / (gn * gn)
                x -= dw * gx / (gn * gn)
            yi2, xi2 = int(round(y)), int(round(x))
            if not (0 <= yi2 < w.shape[0] and 0 <= xi2 < w.shape[1]) or abs(w[yi2, xi2] - wref) > 0.25 or confs[k][yi2, xi2] < min_conf:
                break
            pts.append([float(field.zs[k]), y, x])
            cf.append(float(confs[k][yi2, xi2]))
        if len(pts) >= min_pts:
            out.append(Collection(name=f"auto_vsame_{len(out)}", points_zyx=band.work_to_fit(np.array(pts)), wind=None,
                                  confidence=float(np.min(cf)), point_confidence=np.array(cf, dtype=np.float32), color=(0.3, 0.4, 0.9)))
    return out
