"""Second, independent sheet count for every step of the automatic relative chains (merge detector).

A relative chain step says "the next sheet out is one winding further".  Where two sheets are merged
in the surface mask, the field has one crossing for two sheets and the step really spans two
windings.  The Lasagna model predicts its own sheet phase (cos(2 pi w)), so we count the Lasagna
sheet peaks strictly inside each step (excluding the quarter of the step next to either end):
0 interior peaks agrees with the mask count, >= 1 means the step crosses a sheet the mask merged or
missed.  We also record the interior surface-mask runs as a sanity check.

    python experiments/merge_lasagna_steps.py --config configs/paris4.yaml --z 8000 9000 \
        --auto-dir runs/band8000/export_v2 --out <file.json>
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from winding_auto.config import load_config  # noqa: E402
from winding_auto.data import Band  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--z", nargs=2, type=int, required=True)
    ap.add_argument("--auto-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=float, default=0.55)
    ap.add_argument("--prominence", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=0.25)
    a = ap.parse_args()
    cfg = load_config(a.config, {"band.z_begin": a.z[0], "band.z_end": a.z[1]})
    band = Band(cfg, verbose=False)
    rel = json.load(open(Path(a.auto_dir) / "relative_windings.json"))
    by_z = collections.defaultdict(list)
    for c in rel["collections"].values():
        P = np.array([c["points"][k]["p"] for k in sorted(c["points"], key=int)], float)   # x, y, z (fit)
        W = band.fit_to_work(P[:, ::-1])                                                    # z, y, x (work)
        by_z[int(round(W[0, 0]))].append((c["name"], W))
    out, hist = {}, collections.Counter()
    for zi, chains in sorted(by_z.items()):
        S = band.slice(zi, keys=("cos", "surface"))
        cosm = ndi.gaussian_filter(S["cos"], 0.7)
        surf = S["surface"]
        for name, W in chains:
            n_las, n_mask, tv, e_mask, e_las = [], [], [], [], []
            for p, q in zip(W[:-1, 1:], W[1:, 1:]):
                L = float(np.hypot(*(q - p)))
                t = np.linspace(0, 1, max(int(L / 0.25), 8))
                yy, xx = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
                cv = ndi.map_coordinates(cosm, [yy, xx], order=1, mode="nearest")
                sv = ndi.map_coordinates(surf, [yy, xx], order=1, mode="nearest")
                inner = (t > a.margin) & (t < 1 - a.margin)
                pk, _ = find_peaks(cv, height=a.height, prominence=a.prominence)
                n_las.append(int(inner[pk].sum()))
                th = np.arccos(np.clip(2 * cv - 1, -1, 1))
                tv.append(round(float(np.abs(np.diff(th)).sum() / (2 * np.pi)), 3))
                on = (sv > 0.5) & inner
                runs = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])) == 1)
                n_mask.append(int(len(runs)))
                # sheet entries in the half-open step (p, q]: rising edges of the mask and upward
                # crossings of the Lasagna phase through its mid level.  With both ends at the
                # same sheet phase, a true one-winding step has exactly one entry of each.
                e_mask.append(int((np.diff((sv > 0.5).astype(int)) == 1).sum()))
                e_las.append(int((np.diff((cv > 0.5).astype(int)) == 1).sum()))
                hist[(e_mask[-1], e_las[-1])] += 1
            out[name] = {"n_las": n_las, "n_mask": n_mask, "tv": tv, "e_mask": e_mask, "e_las": e_las}
    json.dump(out, open(a.out, "w"))
    print("steps by (mask entries, Lasagna entries):",
          {f"{k[0]},{k[1]}": v for k, v in sorted(hist.items()) if v > 50})


if __name__ == "__main__":
    main()
