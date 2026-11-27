"""Direction A hybrid export: keep the long same-winding chains of the 3-D integer field (T4) only where
the baseline least-squares field agrees step by step (|delta w| < --tol between consecutive points);
chains are split at disagreeing steps and pieces with fewer than --min-points points are dropped.

    python experiments/dirA_hybrid_filter.py --set band.z_begin=8000 --set band.z_end=9000 \
        --base runs/band8000 --same <T4 export>/same_windings.json --out <dir>/same_windings.json
"""
import argparse, json
from dataclasses import replace
from pathlib import Path
import numpy as np
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.cli import load_field
from winding_auto.pcl import read_collections, write_collections

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paris4.yaml"); ap.add_argument("--set", action="append", default=[])
ap.add_argument("--base", required=True); ap.add_argument("--same", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tol", type=float, default=0.3); ap.add_argument("--min-points", type=int, default=2)
a = ap.parse_args()
cfg = load_config(a.config, dict(parse_override(x) for x in a.set))
band = Band(cfg, verbose=False)
base = load_field(Path(a.base))
cols = list(read_collections(a.same).values())
P = [band.fit_to_work(c.points_zyx) for c in cols]
A = np.concatenate([p[:-1] for p in P]); B = np.concatenate([p[1:] for p in P])
d = base.winding_difference(A, B)
out, o = [], 0
n_in = sum(len(p) for p in P); n_steps_bad = 0
for c, p in zip(cols, P):
    dd = d[o:o + len(p) - 1]; o += len(p) - 1
    bad = np.abs(dd) >= a.tol
    n_steps_bad += int(bad.sum())
    cuts = np.concatenate([[0], np.flatnonzero(bad) + 1, [len(p)]])
    for s, e in zip(cuts[:-1], cuts[1:]):
        if e - s >= a.min_points:
            pc = c.point_confidence[s:e] if c.point_confidence is not None else None
            out.append(replace(c, name=f"{c.name}_{s}", points_zyx=c.points_zyx[s:e], point_confidence=pc))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
write_collections(a.out, out)
lens = np.array([len(c.points_zyx) for c in out])
st = {"in_collections": len(cols), "in_points": n_in, "steps_disagree": n_steps_bad, "steps_total": int(len(d)),
      "out_collections": len(out), "out_points": int(lens.sum()), "out_len_median": float(np.median(lens)), "out_len_p90": float(np.percentile(lens, 90))}
print(json.dumps(st)); (Path(a.out).parent / "hybrid_stats.json").write_text(json.dumps(st, indent=1))
