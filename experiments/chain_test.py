"""Solve single slices that carry many human same-winding chains and report pair agreement and
whole-chain consistency for a parameter variant.  Used to tune the robust integration."""
import argparse, json, time
import numpy as np, yaml
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.field import solve_field
from winding_auto.pcl import read_collections, filter_band
from winding_auto.evaluate import pair_results, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paris4.yaml"); ap.add_argument("--params", default="configs/field_default.yaml")
ap.add_argument("--p", action="append", default=[], help="param override key=value"); ap.add_argument("--set", action="append", default=[])
ap.add_argument("--n-slices", type=int, default=3); ap.add_argument("--tag", default="default")
a = ap.parse_args()
cfg = load_config(a.config, dict(parse_override(x) for x in a.set)); p = yaml.safe_load(open(a.params))
p.update(dict(parse_override(x) for x in a.p))
band = Band(cfg, verbose=False); g = band.geom["fit"]
same = filter_band(read_collections(cfg["annotations"]["same_windings"]), g["z0"], g["z1"], 2)
rel = filter_band(read_collections(cfg["annotations"]["relative_windings"]), g["z0"], g["z1"], 2)
cnt = {}
for k, c in list(same.items()) + list(rel.items()):
    q = band.fit_to_work(c.points_zyx)
    if np.ptp(q[:, 0]) < 1.0:
        cnt.setdefault(int(round(q[:, 0].mean())), []).append(k)
top = sorted(cnt.items(), key=lambda kv: -len(kv[1]))[: a.n_slices]
out = {"tag": a.tag, "params": {x: p[x] for x in sorted(p)}, "slices": []}
allr, alls, spreads = [], [], []
for z, keys in top:
    t = time.time()
    f = solve_field(band, [z], p, device="cuda", log=None, sense=1.0)
    sc = {k: same[k] for k in keys if k in same}; rc = {k: rel[k] for k in keys if k in rel}
    pr = pair_results(band, f, rc, "relative"); ps = pair_results(band, f, sc, "same")
    allr += pr; alls += ps
    by = {}
    for q in ps: by.setdefault(q.collection, []).append(q.pred - q.truth)
    sp = [float(np.ptp(np.append(np.cumsum(v), 0))) for v in by.values()]
    spreads += sp
    print(f"[{a.tag}] z={z}: rel pairs {len(pr)} agree {np.mean([abs(q.pred-q.truth)<0.5 for q in pr]) if pr else float('nan'):.3f} | same pairs {len(ps)} agree {np.mean([abs(q.pred-q.truth)<0.5 for q in ps]) if ps else float('nan'):.3f} | chains {len(sp)} spread<0.5 {np.mean(np.array(sp)<0.5) if sp else float('nan'):.2f} median spread {np.median(sp) if sp else float('nan'):.2f} | {time.time()-t:.0f}s", flush=True)
sr, ss = summarize(allr), summarize(alls)
print(f"[{a.tag}] TOTAL rel agree {sr.get('agreement_rounded',float('nan')):.3f} (n={sr.get('n_pairs',0)}, MAE {sr.get('mae',float('nan')):.3f}) | same agree {ss.get('agreement_rounded',float('nan')):.3f} (n={ss.get('n_pairs',0)}) | chains spread<0.5 {np.mean(np.array(spreads)<0.5):.2f} median {np.median(spreads):.2f} (n={len(spreads)})", flush=True)
