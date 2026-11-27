"""Screen local features of the solved field as predictors of disagreement with human annotations.
Writes per-pair feature tables (npz) for calibration; prints single-feature AUCs."""
import sys
import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
from winding_auto.cli import load_field
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.features import structure_tensor_normals, wrap
from winding_auto.pcl import read_collections, filter_band

run = sys.argv[1]; sets = sys.argv[2:]
cfg = load_config("configs/paris4.yaml", dict(parse_override(x) for x in sets)); band = Band(cfg, verbose=False)
field = load_field(run); g = band.geom["fit"]
cols = {"same": filter_band(read_collections(cfg["annotations"]["same_windings"]), g["z0"], g["z1"], 2),
        "relative": filter_band(read_collections(cfg["annotations"]["relative_windings"]), g["z0"], g["z1"], 2)}
jobs = {}
for kind, cs in cols.items():
    for cid, c in cs.items():
        q = band.fit_to_work(c.points_zyx); w = np.zeros(len(q)) if c.wind is None else c.wind
        for i in range(len(q) - 1):
            if not (np.isfinite(w[i]) and np.isfinite(w[i + 1])): continue
            if q[i, 0] < field.zs.min() - 4 or q[i, 0] > field.zs.max() + 4: continue
            k = int(np.argmin(np.abs(field.zs - q[i, 0])))
            jobs.setdefault(k, []).append((kind, cid, q[i], q[i + 1], w[i + 1] - w[i]))
names = ["valid_frac", "grad_ratio", "grad_ratio_dev", "drift", "misfit", "spacing", "radius", "length", "mask_frac", "coh"]
rows = {"same": [], "relative": []}; meta = {"same": [], "relative": []}
for k, js in sorted(jobs.items()):
    z = int(field.zs[k]); m = band.slice(z, keys=("surface",))["surface"]
    nx, ny, coh = structure_tensor_normals(m, 1.5, 10.0)
    u = np.asarray(field.u[k], dtype=np.float32); th = field.theta_slice(k); v = np.asarray(field.valid[k]).astype(np.float32)
    gy = np.zeros_like(u); gx = np.zeros_like(u)
    gy[1:-1] = (u[2:] - u[:-2]) / 2 + field.sense * wrap(th[2:] - th[:-2]) / (4 * np.pi)
    gx[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / 2 + field.sense * wrap(th[:, 2:] - th[:, :-2]) / (4 * np.pi)
    sp = np.asarray(field.spacing[k], dtype=np.float32)
    S = lambda a: ndi.gaussian_filter(a, 8.0)
    den = np.maximum(S(v), 1e-3)
    gn = np.abs(gx * nx + gy * ny) * sp
    feats = [S(v), S(gn * v) / den, S(np.abs(gn - 1) * v) / den, S(np.abs(gx * ny - gy * nx) * v) / den,
             S(np.asarray(field.residual[k], dtype=np.float32) * v) / den, sp, None, None, S((m > 0.5).astype(np.float32)), S(coh)]
    A = np.array([j[2] for j in js]); B = np.array([j[3] for j in js]); M = 0.5 * (A + B)
    ua = ndi.map_coordinates(u, [A[:, 1], A[:, 2]], order=1); ub = ndi.map_coordinates(u, [B[:, 1], B[:, 2]], order=1)
    tha = np.arctan2(A[:, 1] - field.umb_yx[k, 0], A[:, 2] - field.umb_yx[k, 1]); thb = np.arctan2(B[:, 1] - field.umb_yx[k, 0], B[:, 2] - field.umb_yx[k, 1])
    pred = ub - ua + field.sense * wrap(thb - tha) / (2 * np.pi)
    vals = []
    for f, nm in zip(feats, names):
        if nm == "radius": vals.append(np.hypot(M[:, 1] - field.umb_yx[k, 0], M[:, 2] - field.umb_yx[k, 1]))
        elif nm == "length": vals.append(np.linalg.norm((B - A)[:, 1:], axis=1))
        elif nm in ("valid_frac", "mask_frac", "coh"):  # minimum over the two endpoints
            vals.append(np.minimum(ndi.map_coordinates(f, [A[:, 1], A[:, 2]], order=1), ndi.map_coordinates(f, [B[:, 1], B[:, 2]], order=1)))
        else:
            vals.append(np.maximum(ndi.map_coordinates(f, [A[:, 1], A[:, 2]], order=1), ndi.map_coordinates(f, [B[:, 1], B[:, 2]], order=1)))
    vals = np.stack(vals, 1)
    for j, (kind, cid, _, _, truth) in enumerate(js):
        rows[kind].append(np.concatenate([[pred[j] - truth], vals[j]])); meta[kind].append((cid, k))
for kind in rows:
    r = np.array(rows[kind]); err = np.abs(r[:, 0]); thr = 0.25 if kind == "same" else 0.5; bad = err > thr
    print(f"{kind}: n={len(r)} bad rate {bad.mean():.3f}")
    for i, nm in enumerate(names):
        a = roc_auc_score(bad, r[:, i + 1]) if 0 < bad.mean() < 1 else float("nan")
        print(f"   {nm:15s} AUC {a:.3f}  (higher value -> {'more' if a > 0.5 else 'fewer'} errors)")
    np.savez(f"{run}/confidence_features_{kind}.npz", rows=r, names=np.array(names), coll=np.array([m_[0] for m_ in meta[kind]]), k=np.array([m_[1] for m_ in meta[kind]]))
