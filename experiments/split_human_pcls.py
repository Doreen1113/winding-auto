"""Split the human point collections of a band into train/test halves (by collection, fixed seed)."""
import argparse, json, random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="directory with same_windings.json and relative_windings.json")
ap.add_argument("--out", required=True)
ap.add_argument("--z-range", nargs=2, type=float, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train-fraction", type=float, default=0.5)
a = ap.parse_args()
rng = random.Random(a.seed)
out = Path(a.out); (out / "train").mkdir(parents=True, exist_ok=True); (out / "test").mkdir(parents=True, exist_ok=True)
for name in ("same_windings.json", "relative_windings.json"):
    doc = json.loads((Path(a.src) / name).read_text())
    keep = {}
    for cid, c in doc["collections"].items():
        zs = [pt["p"][2] for pt in c.get("points", {}).values()]
        if sum(a.z_range[0] <= z < a.z_range[1] for z in zs) >= 2:
            keep[cid] = c
    ids = sorted(keep, key=int); rng.shuffle(ids)
    n_train = int(round(a.train_fraction * len(ids)))
    for part, sel in (("train", ids[:n_train]), ("test", ids[n_train:])):
        d = {"vc_pointcollections_json_version": "1", "collections": {cid: keep[cid] for cid in sorted(sel, key=int)}}
        (out / part / name).write_text(json.dumps(d))
    print(f"{name}: {len(ids)} collections in band -> train {n_train}, test {len(ids) - n_train}")
