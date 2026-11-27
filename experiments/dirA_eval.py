"""Direction A: fast evaluation of a band run against the human collections (same pairs as
`winding-auto evaluate`, without the confidence model, which only changes the `conf` column).
Writes pairs_relative.json / pairs_same.json for experiments/dirA_band_summary.py."""
import argparse
from pathlib import Path
import numpy as np
from winding_auto.config import load_config, parse_override
from winding_auto.data import Band
from winding_auto.cli import load_field
from winding_auto.pcl import read_collections, filter_band
from winding_auto.evaluate import pair_results, dump

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/paris4.yaml"); ap.add_argument("--set", action="append", default=[])
ap.add_argument("--run", required=True)
a = ap.parse_args()
cfg = load_config(a.config, dict(parse_override(x) for x in a.set))
band = Band(cfg, verbose=False)
field = load_field(Path(a.run))
z_lo = band.work_to_fit(np.array([[field.zs.min(), 0, 0]]))[0, 0]
z_hi = band.work_to_fit(np.array([[field.zs.max(), 0, 0]]))[0, 0]
for kind, key in (("relative", "relative_windings"), ("same", "same_windings")):
    cols = filter_band(read_collections(cfg["annotations"][key]), z_lo, z_hi + 1, 2)
    P = pair_results(band, field, cols, kind)
    dump(P, str(Path(a.run) / f"pairs_{kind}.json"))
    print(kind, len(P), np.mean([abs(q.pred - q.truth) < 0.5 for q in P]))
