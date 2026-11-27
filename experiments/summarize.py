"""Markdown tables from `winding-auto evaluate` outputs and fit-experiment scorer outputs."""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="*", default=[], help="run dirs with evaluation.json")
ap.add_argument("--fit-roots", nargs="*", default=[], help="experiment roots with eval_<arm>_on_human_<split>.json")
a = ap.parse_args()

if a.runs:
    print("| band | pairs | relative agreement (|err|<0.5) | within 0.25 | MAE | compressed | normal | same-winding pairs |diff|<0.5 | consistent chains |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in a.runs:
        e = json.loads((Path(r) / "evaluation.json").read_text())
        rel = e["relative"]["all"]; same = e["same"]["all"]; col = e["same"]["collections"]
        comp = rel.get("agreement_compressed(<0.7 median spacing)", float("nan")); norm = rel.get("agreement_normal", float("nan"))
        print(f"| {Path(r).name} ({e['band_fit']['z0']}-{e['band_fit']['z1']}) | {rel['n_pairs']} | {100*rel['agreement_rounded']:.1f}% | {100*rel['within_0.25']:.1f}% | {rel['mae']:.3f} | {100*comp:.1f}% (n={rel.get('n_compressed(<0.7 median spacing)',0)}) | {100*norm:.1f}% | {100*same['agreement_rounded']:.1f}% (n={same['n_pairs']}) | {100*col['fraction_consistent_collections']:.1f}% of {col['n_collections']} |")
        for thr in ("conf>=0.3", "conf>=0.6"):
            s = e["relative"][thr]
            if s.get("n_pairs"):
                print(f"|  relative, {thr} | {s['n_pairs']} ({100*s['coverage']:.0f}% coverage) | {100*s['agreement_rounded']:.1f}% | {100*s['within_0.25']:.1f}% | {s['mae']:.3f} | | | | |")

for root in a.fit_roots:
    root = Path(root)
    print(f"\n**{root.name}**\n")
    print("| arm | scored on | satisfied points | relative pairs |err|<0.5 | relative MAE | same pairs |diff|<0.5 | same chains spread<0.5 |")
    print("|---|---|---|---|---|---|---|")
    for f in sorted(root.glob("eval_*_on_human_*.json")):
        arm, split = f.stem[len("eval_"):].rsplit("_on_human_", 1)
        s = json.loads(f.read_text())["summary"]
        rel = s.get("relative", {}); same = s.get("same", {})
        def g(d, k, pct=True):
            v = d.get(k)
            return "-" if v is None else (f"{100*v:.1f}%" if pct else f"{v:.3f}")
        print(f"| {arm} | human {split} | {s.get('satisfied_points','?')}/{s.get('num_points','?')} | {g(rel,'pairs_within_0_5_fraction')} | {g(rel,'pair_error_mae',False)} | {g(same,'pairs_within_0_5_fraction')} | {g(same,'collections_spread_below_0_5_fraction')} |")
