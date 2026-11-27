"""Direction A: apply the fragment + fibre integer refinement to every solved slice of an existing band
run (u.npy of `winding-auto solve`), re-align the slices and write a new run directory that
`winding-auto evaluate` and experiments/pair_stats.py read unchanged."""
import argparse, json, os, shutil, sys, time
from pathlib import Path
import numpy as np, yaml
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.field import slice_features, WindingField, _align_slices
from winding_auto.cli import load_field
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dirA_fiber_graph import refine_with_fibers, slice_fibers, cached_features

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paris4.yaml"); ap.add_argument("--params", default="configs/field_default.yaml")
ap.add_argument("--p", action="append", default=[]); ap.add_argument("--set", action="append", default=[])
ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--fibers", required=True)
ap.add_argument("--variant", default="{}", help="json dict of refinement parameters")
ap.add_argument("--feat-cache", default="fits/dirA_featcache/band10000")
a = ap.parse_args()
cfg = load_config(a.config, dict(parse_override(x) for x in a.set)); p = yaml.safe_load(open(a.params))
p.update(dict(parse_override(x) for x in a.p)); p.update(json.loads(a.variant))
band = Band(cfg, verbose=False)
src = load_field(Path(a.run))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for k in ("field.npz", "valid.npy", "residual.npy", "spacing.npy"):
    if not (out / k).exists():
        shutil.copy(Path(a.run) / k, out / k)
u = np.lib.format.open_memmap(out / "u.npy", mode="w+", dtype=np.float32, shape=src.u.shape)
fib = dict(np.load(a.fibers))
infos = []
t0 = time.time()
for k, z in enumerate(src.zs):
    feat = cached_features(band, int(z), p, a.feat_cache)
    fy, fid = slice_fibers(fib, int(z), float(p.get("fiber_dz", 3.0)), families=p.get("fiber_families"))
    uk = np.asarray(src.u[k], dtype=np.float32)
    u2, _, _, info = refine_with_fibers(uk, feat.surface, feat.nx, feat.ny, feat.umb_yx, src.sense, feat.valid, fy, fid, p)
    u[k] = u2
    info.update(z=int(z), k=k); infos.append(info)
    print(f"slice {k + 1}/{len(src.zs)} z={z} {json.dumps({kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in info.items()})} {time.time() - t0:.0f}s", flush=True)
u.flush()
field = WindingField(src.zs, u, src.umb_yx, src.sense, src.valid, src.residual, src.spacing)
_align_slices(field, print)
(out / "refine.json").write_text(json.dumps({"variant": json.loads(a.variant), "params": p, "infos": infos, "source_run": a.run}, indent=1, default=float))
print("done", time.time() - t0)
