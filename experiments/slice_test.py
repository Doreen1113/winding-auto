"""Solve the winding field on a few annotated slices and compare with the human relative windings."""
import argparse, json, sys, time
import numpy as np, torch, yaml
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.field import solve_field
from winding_auto.pcl import read_collections, filter_band
from winding_auto.evaluate import pair_results, summarize, collection_level

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/paris4.yaml"); ap.add_argument("--params", default="configs/field_default.yaml")
ap.add_argument("--n-slices", type=int, default=1); ap.add_argument("--half", type=int, default=0, help="also solve +-half neighbours (stride 1)"); ap.add_argument("--set", action="append", default=[]); ap.add_argument("--out", default="runs/slice_test"); ap.add_argument("--device", default="cuda")
args = ap.parse_args()
cfg = load_config(args.config, dict(parse_override(x) for x in args.set)); p = yaml.safe_load(open(args.params))
band = Band(cfg, verbose=False)
g = band.geom["fit"]
rel = filter_band(read_collections(cfg["annotations"]["relative_windings"]), g["z0"], g["z1"], 2)
same = filter_band(read_collections(cfg["annotations"]["same_windings"]), g["z0"], g["z1"], 2)
# slices with the most relative collections
zc = {}
for k, c in rel.items():
    zw = int(round(band.fit_to_work(c.points_zyx)[:, 0].mean())); zc.setdefault(zw, []).append(k)
top = sorted(zc.items(), key=lambda kv: -len(kv[1]))[: args.n_slices]
print("slices (work z -> #rel collections):", [(z, len(v)) for z, v in top])
import os; os.makedirs(args.out, exist_ok=True)
allp = []
for zw, keys in top:
    zs = list(range(zw - args.half, zw + args.half + 1))
    t = time.time(); field = solve_field(band, zs, p, device=args.device, sense=1.0); print(f"solved z={zw} ({len(zs)} slices) in {time.time()-t:.1f}s, sense {field.sense:+.0f}")
    pr = pair_results(band, field, {k: rel[k] for k in keys}, "relative"); allp += pr
    print(" relative pairs:", json.dumps(summarize(pr), indent=None))
    # same-winding collections touching these slices
    sm = pair_results(band, field, same, "same")
    print(" same pairs (interp across z):", json.dumps(summarize(sm)), collection_level(sm))
    # figure
    w = field.w_slice(len(zs)//2); v = field.valid[len(zs)//2]
    fig, ax = plt.subplots(1, 2, figsize=(18, 9))
    sl = band.slice(zw, keys=("surface",))
    ax[0].imshow(sl["surface"], cmap="gray"); ax[0].set_title(f"surface mask, work z={zw}")
    wm = np.where(v, w % 1.0, np.nan); ax[1].imshow(wm, cmap="twilight", interpolation="nearest"); ax[1].set_title(f"winding field w mod 1 (range {np.nanmin(w):.0f}..{np.nanmax(w):.0f})")
    for a in ax:
        for k in keys:
            q = band.fit_to_work(rel[k].points_zyx); a.plot(q[:, 2], q[:, 1], "r.-", ms=3, lw=0.6)
        a.plot(band.umbilicus_yx(zw)[1], band.umbilicus_yx(zw)[0], "c+", ms=12)
    fig.savefig(f"{args.out}/slice_{zw}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    np.save(f"{args.out}/w_{zw}.npy", w.astype(np.float32))
print("ALL relative:", json.dumps(summarize(allp)))
