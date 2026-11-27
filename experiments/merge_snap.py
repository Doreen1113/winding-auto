"""Snap automatic winding constraints onto the sheets they describe (phase alignment).

The exporter places relative-chain points where the least-squares field crosses an integer, and
same-winding points on an integer level set.  The field's fractional part is not locked to the sheets,
so only about 21 % of automatic points lie on the surface mask (human points: 75-96 %).  The fitter
attaches points within 2.5 voxels to patches and treats point positions as sheet positions, so an
off-sheet point is attached to whichever sheet happens to be near, or to none.

This moves every point along the local sheet normal (Lasagna nx, ny; relative chains use the ray
direction they were traced along) to the centre of the nearest surface-mask sheet within `max_shift`
work voxels, then checks each chain:
  relative: consecutive snapped points lie on different sheets with exactly one mask sheet entry
            between them (a step of exactly one sheet); otherwise the chain is cut at that step;
  same:     consecutive snapped points stay on one sheet (mask on along >= `min_on` of the segment).
Chains reduced below 2 points are dropped.  Winding labels are unchanged.

    python experiments/merge_snap.py --config configs/paris4.yaml --z 8000 9000 \
        --auto-dir runs/band8000/export_v2 --out <dir>
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from winding_auto.config import load_config  # noqa: E402
from winding_auto.data import Band  # noqa: E402


def sheet_centres(prof, t):
    """Centres (in t units) of runs where prof > 0.5."""
    on = prof > 0.5
    d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return np.array([0.5 * (t[a] + t[b - 1]) for a, b in zip(s, e)])


def snap_point(surf, p, n, max_shift, step=0.25):
    t = np.arange(-max_shift, max_shift + 1e-6, step)
    yy, xx = p[0] + t * n[0], p[1] + t * n[1]
    prof = ndi.map_coordinates(surf, [yy, xx], order=1, mode="constant", cval=0.0)
    c = sheet_centres(prof, t)
    if c.size == 0:
        return None
    k = int(np.argmin(np.abs(c)))
    # ambiguous: two sheet centres almost equally near
    if c.size > 1:
        o = np.sort(np.abs(c))
        if o[1] - o[0] < 1.0:
            return None
    return p + c[k] * n


def entries(surf, p, q, step=0.25):
    L = float(np.hypot(*(q - p)))
    t = np.linspace(0, 1, max(int(L / step), 8))
    v = ndi.map_coordinates(surf, [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])], order=1, mode="nearest")
    on = v > 0.5
    return int((np.diff(on.astype(int)) == 1).sum()), float(on.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--z", nargs=2, type=int, required=True)
    ap.add_argument("--auto-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-shift", type=float, default=4.0, help="work voxels (19.2 um)")
    ap.add_argument("--min-on", type=float, default=0.6)
    a = ap.parse_args()
    cfg = load_config(a.config, {"band.z_begin": a.z[0], "band.z_end": a.z[1]})
    band = Band(cfg, verbose=False)
    st = collections.Counter()
    out_docs = {}
    for kind in ("relative", "same"):
        doc = json.load(open(Path(a.auto_dir) / f"{kind}_windings.json"))
        by_z = collections.defaultdict(list)
        for cid, c in doc["collections"].items():
            ks = sorted(c["points"], key=int)
            P = np.array([c["points"][k]["p"] for k in ks], float)
            W = band.fit_to_work(P[:, ::-1])
            by_z[int(round(W[0, 0]))].append((cid, ks, W))
        new = {}
        for zi, items in sorted(by_z.items()):
            S = band.slice(zi, keys=("surface", "nx", "ny"))
            surf = S["surface"]
            umb = band.umbilicus_yx(zi)
            for cid, ks, W in items:
                c = doc["collections"][cid]
                yx = W[:, 1:]
                if kind == "relative":
                    d = yx[-1] - yx[0]
                    n = d / max(np.hypot(*d), 1e-6)
                    normals = [n] * len(yx)
                else:
                    normals = []
                    for p in yx:
                        ny_ = ndi.map_coordinates(S["ny"], [[p[0]], [p[1]]], order=1)[0]
                        nx_ = ndi.map_coordinates(S["nx"], [[p[0]], [p[1]]], order=1)[0]
                        v = np.array([ny_, nx_])
                        nv = np.hypot(*v)
                        if nv < 0.3:   # no Lasagna normal: fall back to the radial direction
                            v = p - umb
                            nv = np.hypot(*v)
                        normals.append(v / max(nv, 1e-6))
                snapped = [snap_point(surf, p, n, a.max_shift) for p, n in zip(yx, normals)]
                st[f"{kind}_points"] += len(yx)
                st[f"{kind}_points_unsnapped"] += sum(s is None for s in snapped)
                # build runs of consecutive valid points / steps
                runs, cur = [], []
                for i, s in enumerate(snapped):
                    if s is None:
                        if len(cur) >= 2: runs.append(cur)
                        cur = []
                        continue
                    if cur:
                        e, frac = entries(surf, snapped[cur[-1]], s)
                        ok = (e == 1) if kind == "relative" else (frac >= a.min_on and e <= 1)
                        if not ok:
                            st[f"{kind}_steps_cut"] += 1
                            if len(cur) >= 2: runs.append(cur)
                            cur = []
                    cur.append(i)
                if len(cur) >= 2: runs.append(cur)
                if not runs:
                    st[f"{kind}_chains_dropped"] += 1
                    continue
                for j, r in enumerate(runs):
                    cc = json.loads(json.dumps({k: v for k, v in c.items() if k != "points"}))
                    cc["name"] = c["name"] + ("" if j == 0 else f"_r{j}")
                    pts = {}
                    for i in r:
                        q = dict(c["points"][ks[i]])
                        zyx = band.work_to_fit(np.array([W[i, 0], snapped[i][0], snapped[i][1]]))
                        q["p"] = [float(zyx[2]), float(zyx[1]), float(zyx[0])]
                        pts[ks[i]] = q
                    if kind == "relative":
                        w0 = pts[ks[r[0]]]["wind_a"]
                        for k in pts:
                            pts[k]["wind_a"] = float(pts[k]["wind_a"] - w0 + 1)
                    cc["points"] = pts
                    new[f"{cid}_{j}"] = cc
                    st[f"{kind}_chains_out"] += 1
        out_docs[kind] = {"vc_pointcollections_json_version": "1", "collections": new}
        st[f"{kind}_chains_in"] = len(doc["collections"])
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    for kind, d in out_docs.items():
        json.dump(d, open(outd / f"{kind}_windings.json", "w"))
    json.dump(dict(st), open(outd / "snap_stats.json", "w"), indent=1)
    print(json.dumps(dict(st), indent=1))


if __name__ == "__main__":
    main()
