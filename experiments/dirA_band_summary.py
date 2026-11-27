"""Direction A: kill-test numbers of band runs from their evaluate pair dumps.

relative / same agreement (|err| < 0.5), agreement over spans of k consecutive pairs, and the
whole-chain spread of every human collection (median of max - min cumulative error)."""
import json, sys
import numpy as np

print(f"{'run':60s} {'rel':>6s} {'same':>6s} {'relk4':>6s} {'relk8':>6s} {'samek4':>6s} {'samek8':>6s} {'spread_med(same)':>16s} {'spread<0.5':>10s} {'rel_chain_ok':>12s}")
for run in sys.argv[1:]:
    row = {}
    for kind in ("relative", "same"):
        P = json.load(open(f"{run}/pairs_{kind}.json"))
        err = np.array([p["pred"] - p["truth"] for p in P])
        row[kind] = np.mean(np.abs(err) < 0.5)
        by = {}
        for p in P:
            by.setdefault(p["collection"], []).append(p["pred"] - p["truth"])
        for k in (4, 8):
            e = []
            for v in by.values():
                c = np.concatenate([[0], np.cumsum(v)])
                if len(c) > k:
                    e += list(c[k:] - c[:-k])
            row[f"{kind}k{k}"] = np.mean(np.abs(e) < 0.5) if e else float("nan")
        sp = [float(np.ptp(np.concatenate([[0], np.cumsum(v)]))) for v in by.values()]
        row[f"{kind}_spread"] = (np.median(sp), np.mean(np.array(sp) < 0.5), len(sp))
    print(f"{run[-60:]:60s} {row['relative']:6.3f} {row['same']:6.3f} {row['relativek4']:6.3f} {row['relativek8']:6.3f} {row['samek4']:6.3f} {row['samek8']:6.3f} "
          f"{row['same_spread'][0]:10.2f}(n={row['same_spread'][2]}) {row['same_spread'][1]:10.2f} {row['relative_spread'][1]:12.2f}")
