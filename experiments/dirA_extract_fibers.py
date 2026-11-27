"""Direction A: cut the fibres of an AFV collection (VC3D Automated Fiber Volume, SQLite) down to one
band and store them in band work-array coordinates (z, y, x) as a compact npz.

AFV geometry is native level-0 XYZ of the scan (2.4 um for the 20260411134726 rescan); the fit frame
is level 2 and the work frame level 3 of the same scan, so fit = L0 / 4.

    python experiments/dirA_extract_fibers.py --afv official_fibers.afv --set band.z_begin=10000 \
        --set band.z_end=11000 --out .../fibers_band10000.npz
"""
import argparse, json, sqlite3, time
from pathlib import Path
import numpy as np
from winding_auto.config import load_config, parse_override, band_geometry

ap = argparse.ArgumentParser()
ap.add_argument("--afv", required=True); ap.add_argument("--config", default="configs/paris4.yaml")
ap.add_argument("--set", action="append", default=[]); ap.add_argument("--out", required=True)
ap.add_argument("--l0-per-fit", type=float, default=4.0)
ap.add_argument("--step", type=float, default=0.5, help="resample spacing in work voxels")
ap.add_argument("--margin", type=float, default=16.0, help="z margin around the band, fit voxels")
a = ap.parse_args()
cfg = load_config(a.config, dict(parse_override(x) for x in a.set))
g = band_geometry(cfg); fit = g["fit"]; f = g["factor"]
origin = np.array([g["work"]["z0"], g["work"]["y0"], g["work"]["x0"]], float)
s = a.l0_per_fit
lo = np.array([fit["x0"], fit["y0"], fit["z0"] - a.margin]) * s
hi = np.array([fit["x1"], fit["y1"], fit["z1"] + a.margin]) * s
con = sqlite3.connect(Path(a.afv).resolve().as_uri() + "?mode=ro", uri=True)
meta = {k: v for k, v in con.execute("SELECT key, value FROM metadata")}
t = time.time()
rows = con.execute("""SELECT b.fiber_id, b.first_segment, b.points FROM block_bounds r JOIN blocks b ON b.id = r.id
    WHERE r.max_x >= ? AND r.min_x <= ? AND r.max_y >= ? AND r.min_y <= ? AND r.max_z >= ? AND r.min_z <= ?
    ORDER BY b.fiber_id, b.first_segment""", (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
fam = {}
pts, fid, seg = [], [], []
cur, pieces = None, []
def flush(fiber, pieces):
    """Concatenate one fibre's blocks (split where blocks are not contiguous), resample, clip to band."""
    runs, run = [], [pieces[0][1]]
    for (f0, p0), (f1, p1) in zip(pieces[:-1], pieces[1:]):
        if f1 == f0 + len(p0) - 1 and np.array_equal(p0[-1], p1[0]):
            run.append(p1[1:])
        else:
            runs.append(np.concatenate(run)); run = [p1]
    runs.append(np.concatenate(run))
    for k, xyz in enumerate(runs):
        zyx = xyz[:, ::-1] / s                      # fit frame, (z, y, x)
        w = (zyx + 0.5) / f - 0.5 - origin          # band work-array indices
        d = np.linalg.norm(np.diff(w, axis=0), axis=1)
        arc = np.concatenate([[0], np.cumsum(d)])
        if arc[-1] < 1.0:
            continue
        q = np.arange(0, arc[-1] + 1e-9, a.step)
        r = np.stack([np.interp(q, arc, w[:, i]) for i in range(3)], 1)
        inb = (r[:, 0] >= -a.margin / f) & (r[:, 0] <= (fit["z1"] - fit["z0"]) / f + a.margin / f)
        if inb.sum() < 2:
            continue
        pts.append(r[inb].astype(np.float32)); fid.append(np.full(inb.sum(), fiber, np.int64)); seg.append(np.full(inb.sum(), k, np.int16))
n_blocks = 0
for fiber, first, blob in rows:
    n_blocks += 1
    xyz = np.frombuffer(blob, dtype="<f8").reshape(-1, 3)
    if fiber != cur:
        if pieces:
            flush(cur, pieces)
        cur, pieces = fiber, []
    pieces.append((first, xyz))
if pieces:
    flush(cur, pieces)
P = np.concatenate(pts) if pts else np.zeros((0, 3), np.float32)
F = np.concatenate(fid) if fid else np.zeros(0, np.int64)
S = np.concatenate(seg) if seg else np.zeros(0, np.int16)
ids = np.unique(F)
info = {}
for i in range(0, len(ids), 900):
    chunk = ids[i:i + 900].tolist()
    q = f"SELECT id, family, length, annotation FROM fibers WHERE id IN ({','.join('?' * len(chunk))})"
    for r in con.execute(q, chunk):
        info[r[0]] = r[1:]
family = np.array([str(info[i][0]) if i in info else "" for i in ids])
length_l0 = np.array([float(info[i][1]) if i in info else 0 for i in ids])
ann = [info[i][2] if i in info else "{}" for i in ids]
np.savez_compressed(a.out, points=P, fiber=F, segment=S, ids=ids, family=family, length_l0=length_l0,
                    origin=origin, factor=f, meta=json.dumps(meta)[:200000])
with open(str(a.out) + ".ann.json", "w") as fh:
    json.dump(dict(zip(map(int, ids), ann)), fh)
fams, cnt = np.unique(family, return_counts=True)
print(f"blocks {n_blocks}, fibres {len(ids)} ({dict(zip(fams.tolist(), cnt.tolist()))}), points {len(P)}, "
      f"median length {np.median(length_l0) / s / f if len(ids) else 0:.0f} work vox, {time.time() - t:.0f}s", flush=True)
