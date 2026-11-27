"""Confidence AUC and accuracy-vs-span from evaluate's pair dumps."""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
for run in sys.argv[1:]:
    print("===", run)
    for kind, thr in (("relative", 0.5), ("same", 0.25)):
        P = json.load(open(f"{run}/pairs_{kind}.json"))
        err = np.array([p["pred"] - p["truth"] for p in P]); conf = np.array([p["conf"] for p in P])
        ok = np.abs(err) <= thr
        auc = roc_auc_score(ok, conf) if 0 < ok.mean() < 1 else float("nan")
        print(f"  {kind}: n={len(P)} |err|<={thr}: {ok.mean():.3f}  confidence AUC {auc:.3f}")
        by = {}
        for p in P: by.setdefault(p["collection"], []).append(p["pred"] - p["truth"])
        line = []
        for k in (1, 2, 3, 4, 6, 8):
            e = []
            for v in by.values():
                c = np.concatenate([[0], np.cumsum(v)])
                if len(c) > k: e += list(c[k:] - c[:-k])
            if e: line.append(f"span{k}:{np.mean(np.abs(e) < 0.5):.2f}(n={len(e)})")
        print("   agreement (|err|<0.5) vs span in pairs:", " ".join(line))
