"""Direction A kill test on the chain_test slices: the default least-squares solve of each slice (cached),
then the fragment + fibre integer refinement, both scored the same way as experiments/chain_test.py
(pair agreement and whole-chain spread on human same-winding chains lying in one slice)."""
import argparse, json, os, time
import numpy as np, yaml
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.field import slice_features, _solve_slice, WindingField
from winding_auto.pcl import read_collections, filter_band
from winding_auto.evaluate import pair_results, summarize
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dirA_fiber_graph import refine_with_fibers, slice_fibers

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paris4.yaml"); ap.add_argument("--params", default="configs/field_default.yaml")
ap.add_argument("--p", action="append", default=[]); ap.add_argument("--set", action="append", default=[])
ap.add_argument("--n-slices", type=int, default=3); ap.add_argument("--tag", default="fib")
ap.add_argument("--fibers", required=True); ap.add_argument("--cache", required=True)
ap.add_argument("--variants", default=None, help="json list of param-override dicts, each scored")
ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = load_config(a.config, dict(parse_override(x) for x in a.set)); p0 = yaml.safe_load(open(a.params))
p0.update(dict(parse_override(x) for x in a.p))
band = Band(cfg, verbose=False); g = band.geom["fit"]
same = filter_band(read_collections(cfg["annotations"]["same_windings"]), g["z0"], g["z1"], 2)
rel = filter_band(read_collections(cfg["annotations"]["relative_windings"]), g["z0"], g["z1"], 2)
cnt = {}
for k, c in list(same.items()) + list(rel.items()):
    q = band.fit_to_work(c.points_zyx)
    if np.ptp(q[:, 0]) < 1.0:
        cnt.setdefault(int(round(q[:, 0].mean())), []).append(k)
top = sorted(cnt.items(), key=lambda kv: -len(kv[1]))[: a.n_slices]
fib = dict(np.load(a.fibers))
variants = json.loads(a.variants) if a.variants else [{}]
os.makedirs(a.cache, exist_ok=True)
sense = 1.0


def score(f, sc, rc):
    pr = pair_results(band, f, rc, "relative"); ps = pair_results(band, f, sc, "same")
    by = {}
    for q in ps:
        by.setdefault(q.collection, []).append(q.pred - q.truth)
    sp = [float(np.ptp(np.append(np.cumsum(v), 0))) for v in by.values()]
    return pr, ps, sp


acc = {"baseline": ([], [], [])}
for vi in range(len(variants)):
    acc[f"v{vi}"] = ([], [], [])
infos = []
for z, keys in top:
    t = time.time()
    cp = os.path.join(a.cache, f"slice_{z}.npz")
    feat = slice_features(band, z, p0, device="cuda")
    if os.path.exists(cp):
        d = np.load(cp); u, r = d["u"], d["r"]
    else:
        u, r = _solve_slice(feat, band, p0, sense, "cuda", None)
        np.savez(cp, u=u, r=r)
    sc = {k: same[k] for k in keys if k in same}; rc = {k: rel[k] for k in keys if k in rel}
    mk = lambda uu: WindingField(np.array([z]), uu[None], feat.umb_yx[None], sense, feat.valid[None], np.zeros((1,) + uu.shape, np.float16), feat.spacing_prior[None].astype(np.float16))
    res = {"baseline": score(mk(u), sc, rc)}
    for vi, v in enumerate(variants):
        p = dict(p0); p.update(v)
        fy, fid = slice_fibers(fib, z, float(p.get("fiber_dz", 3.0)), families=p.get("fiber_families"))
        u2, _, _, info = refine_with_fibers(u, feat.surface, feat.nx, feat.ny, feat.umb_yx, sense, feat.valid, fy, fid, p)
        info.update(z=z, variant=vi, n_fiber_samples=int(len(fy)))
        infos.append(info)
        res[f"v{vi}"] = score(mk(u2), sc, rc)
        print(f"  z={z} v{vi} {json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in info.items()})}", flush=True)
    for name, (pr, ps, sp) in res.items():
        acc[name][0].extend(pr); acc[name][1].extend(ps); acc[name][2].extend(sp)
        f = lambda xs, cond: np.mean([cond(q) for q in xs]) if xs else float("nan")
        print(f"[{a.tag}:{name}] z={z}: rel {len(pr)} agree {f(pr, lambda q: abs(q.pred - q.truth) < 0.5):.3f} | same {len(ps)} agree {f(ps, lambda q: abs(q.pred - q.truth) < 0.5):.3f} | chains {len(sp)} median spread {np.median(sp) if sp else float('nan'):.2f} | {time.time() - t:.0f}s", flush=True)
summary = {}
for name, (pr, ps, sp) in acc.items():
    sr, ss = summarize(pr), summarize(ps)
    summary[name] = dict(variant=(variants[int(name[1:])] if name != "baseline" else {}), rel_agree=sr.get("agreement_rounded"), rel_n=sr.get("n_pairs"),
                         same_agree=ss.get("agreement_rounded"), same_n=ss.get("n_pairs"),
                         spread_median=float(np.median(sp)) if sp else None, spread_lt05=float(np.mean(np.array(sp) < 0.5)) if sp else None, n_chains=len(sp))
    print(f"[{a.tag}:{name}] TOTAL rel agree {sr.get('agreement_rounded', float('nan')):.3f} (n={sr.get('n_pairs', 0)}) | same agree {ss.get('agreement_rounded', float('nan')):.3f} (n={ss.get('n_pairs', 0)}) | chains spread<0.5 {np.mean(np.array(sp) < 0.5):.2f} median {np.median(sp):.2f} (n={len(sp)})  {variants[int(name[1:])] if name != 'baseline' else ''}", flush=True)
if a.out:
    json.dump({"summary": summary, "infos": infos}, open(a.out, "w"), indent=1, default=float)
