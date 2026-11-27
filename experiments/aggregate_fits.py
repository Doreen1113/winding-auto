"""Mean and range over seed replicates of the held-out fit experiment (eval_<arm>_on_human_test.json)."""
import json, sys
from pathlib import Path
import numpy as np

roots = [Path(r) for r in sys.argv[1:]]
arms = ["none", "auto_sep", "human_half", "human_half_autosep"]
names = {"none": "no winding constraints", "auto_sep": "automatic only", "human_half": "human (train half)",
         "human_half_autosep": "human (train half) + automatic (separate file)"}
keys = [("satisfied_points_fraction", None, "test points satisfied"),
        ("pairs_within_0_5_fraction", "relative", "test relative pairs, abs err < 0.5"),
        ("pair_error_mae", "relative", "test relative MAE"),
        ("pairs_within_0_5_fraction", "same", "test same-winding pairs, abs diff < 0.5")]
res = {}
for a in arms:
    vals = []
    for r in roots:
        f = r / f"eval_{a}_on_human_test.json"
        if f.exists():
            s = json.load(open(f))["summary"]
            vals.append([s[k] if kind is None else s[kind][k] for k, kind, _ in keys])
    if vals:
        res[a] = np.array(vals)
print("| arm | runs | " + " | ".join(t for _, _, t in keys) + " |")
print("|---|---|" + "---|" * len(keys))
for a, v in res.items():
    cells = []
    for j, (k, kind, t) in enumerate(keys):
        m, lo, hi = v[:, j].mean(), v[:, j].min(), v[:, j].max()
        cells.append(f"{m:.3f} ({lo:.3f}-{hi:.3f})" if "mae" in k else f"{100*m:.1f} % ({100*lo:.1f}-{100*hi:.1f})")
    print(f"| {names[a]} | {len(v)} | " + " | ".join(cells) + " |")
json.dump({a: v.tolist() for a, v in res.items()}, open("docs/fit_experiment_seeds.json", "w"), indent=1)
