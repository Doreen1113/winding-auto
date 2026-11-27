"""Fill the direction-A slice-feature cache for every solved slice of a band run (subset i of n)."""
import argparse, sys, os
from pathlib import Path
import yaml
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.cli import load_field
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dirA_fiber_graph import cached_features
ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paris4.yaml"); ap.add_argument("--set", action="append", default=[])
ap.add_argument("--run", required=True); ap.add_argument("--feat-cache", required=True); ap.add_argument("--i", type=int); ap.add_argument("--n", type=int)
a = ap.parse_args()
cfg = load_config(a.config, dict(parse_override(x) for x in a.set)); p = yaml.safe_load(open("configs/field_default.yaml"))
band = Band(cfg, verbose=False); zs = load_field(Path(a.run)).zs
for k in list(range(len(zs)))[::-1][a.i::a.n]:
    if not os.path.exists(os.path.join(a.feat_cache, f"feat_{int(zs[k])}.npz")):
        cached_features(band, int(zs[k]), p, a.feat_cache); print("done", zs[k], flush=True)
