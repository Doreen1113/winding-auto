"""Does the local tangential drift of the solved field predict disagreement with human annotations?

drift(x) = |dw/dt| along the sheet tangent (windings per work voxel), Gaussian-averaged over valid
pixels.  Pairs are grouped by their nearest solved slice so every slice is processed once.
"""
import sys
import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
from winding_auto.cli import load_field
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.features import structure_tensor_normals, wrap
from winding_auto.pcl import read_collections, filter_band

run = sys.argv[1]; sigma = float(sys.argv[2]); sets = sys.argv[3:]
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
            jobs.setdefault(k, []).append((kind, q[i], q[i + 1], w[i + 1] - w[i]))
rows = {"same": [], "relative": []}
for k, js in sorted(jobs.items()):
    z = int(field.zs[k]); m = band.slice(z, keys=("surface",))["surface"]
    nx, ny, _ = structure_tensor_normals(m, 1.5, 10.0)
    u = np.asarray(field.u[k], dtype=np.float32); th = field.theta_slice(k); v = np.asarray(field.valid[k])
    gy = np.zeros_like(u); gx = np.zeros_like(u)
    gy[1:-1] = (u[2:] - u[:-2]) / 2 + field.sense * wrap(th[2:] - th[:-2]) / (4 * np.pi)
    gx[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / 2 + field.sense * wrap(th[:, 2:] - th[:, :-2]) / (4 * np.pi)
    t = np.abs(gx * ny - gy * nx)
    num = ndi.gaussian_filter(np.where(v, t, 0), sigma); den = ndi.gaussian_filter(v.astype(np.float32), sigma)
    drift = num / np.maximum(den, 1e-3)
    A = np.array([j[1] for j in js]); B = np.array([j[2] for j in js])
    ua = ndi.map_coordinates(u, [A[:, 1], A[:, 2]], order=1); ub = ndi.map_coordinates(u, [B[:, 1], B[:, 2]], order=1)
    tha = np.arctan2(A[:, 1] - field.umb_yx[k, 0], A[:, 2] - field.umb_yx[k, 1]); thb = np.arctan2(B[:, 1] - field.umb_yx[k, 0], B[:, 2] - field.umb_yx[k, 1])
    pred = ub - ua + field.sense * wrap(thb - tha) / (2 * np.pi)
    M = 0.5 * (A + B); d = ndi.map_coordinates(drift, [M[:, 1], M[:, 2]], order=1)
    L = np.linalg.norm((B - A)[:, 1:], axis=1)
    for j, (kind, _, _, truth) in enumerate(js):
        rows[kind].append((pred[j] - truth, d[j], d[j] * L[j], L[j]))
for kind, r in rows.items():
    r = np.array(r); err = np.abs(r[:, 0]); thr = 0.25 if kind == "same" else 0.5; bad = err > thr
    auc = lambda s: roc_auc_score(bad, s) if 0 < bad.mean() < 1 else float("nan")
    print(f"{kind}: n={len(r)} bad(|err|>{thr})={bad.mean():.3f}  AUC drift={auc(r[:,1]):.3f}  AUC drift*L={auc(r[:,2]):.3f}")
    for qq in (0.5, 0.75, 0.9):
        keep = r[:, 1] <= np.quantile(r[:, 1], qq)
        print(f"   keep lowest-drift {int(qq*100)}%: bad rate {bad[keep].mean():.3f} (vs {bad.mean():.3f})")
    np.save(f"{run}/confidence_rows_{kind}.npy", r)
