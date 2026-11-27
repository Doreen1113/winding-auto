"""Direction A, 3-D: refine an existing band run in windows of `--window` solved slices, each window one
joint integer problem (gap + fibre [+ overlap] edges, dirA_graph3d.refine_stack); writes a run
directory for `winding-auto evaluate`."""
import argparse, json, os, shutil, sys, time
from pathlib import Path
import numpy as np, yaml
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.field import slice_features, WindingField, _align_slices
from winding_auto.cli import load_field
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dirA_graph3d import refine_stack
from dirA_fiber_graph import cached_features

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paris4.yaml"); ap.add_argument("--params", default="configs/field_default.yaml")
ap.add_argument("--set", action="append", default=[])
ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--fibers", default=None)
ap.add_argument("--variant", default="{}"); ap.add_argument("--window", type=int, default=8)
ap.add_argument("--feat-cache", default="fits/dirA_featcache/band10000")
a = ap.parse_args()
cfg = load_config(a.config, dict(parse_override(x) for x in a.set)); p = yaml.safe_load(open(a.params))
p.update(json.loads(a.variant))
band = Band(cfg, verbose=False)
src = load_field(Path(a.run))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for k in ("field.npz", "valid.npy", "residual.npy", "spacing.npy"):
    if not (out / k).exists():
        shutil.copy(Path(a.run) / k, out / k)
u = np.lib.format.open_memmap(out / "u.npy", mode="w+", dtype=np.float32, shape=src.u.shape)
fib = dict(np.load(a.fibers)) if a.fibers else None
infos = []
t0 = time.time()
for s0 in range(0, len(src.zs), a.window):
    ks = list(range(s0, min(s0 + a.window, len(src.zs))))
    zs = [int(src.zs[k]) for k in ks]
    feats = [cached_features(band, z, p, a.feat_cache) for z in zs]
    us = [np.asarray(src.u[k], dtype=np.float32) for k in ks]
    if fib is not None:   # only the fibre samples near this window
        m = (fib["points"][:, 0] >= zs[0] - 8) & (fib["points"][:, 0] <= zs[-1] + 8)
        fw = {kk: (v[m] if kk in ("points", "fiber", "segment") else v) for kk, v in fib.items()}
    else:
        fw = None
    new, info = refine_stack(us, feats, zs, fw, src.sense, p, log=None)
    for k, uu in zip(ks, new):
        u[k] = uu
    info.update(zs=zs); infos.append(info)
    print(f"window {zs[0]}-{zs[-1]} {json.dumps({kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in info.items() if kk != 'zs'})} {time.time() - t0:.0f}s", flush=True)
u.flush()
field = WindingField(src.zs, u, src.umb_yx, src.sense, src.valid, src.residual, src.spacing)
_align_slices(field, print)
(out / "refine.json").write_text(json.dumps({"variant": json.loads(a.variant), "window": a.window, "infos": infos, "source_run": a.run}, indent=1, default=float))
print("done", time.time() - t0)
