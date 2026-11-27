"""Figures for RESULTS.md (written to docs/figures/)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("docs/figures"); OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
                     "axes.titlecolor": INK, "lines.linewidth": 2})
BANDS = [("runs/band10000", "development band z 10000-11000", BLUE), ("runs/band8000", "held-out band z 8000-9000", ORANGE)]


def load(run, kind):
    return json.load(open(f"{run}/pairs_{kind}.json"))


def span_curve(P, spans):
    by = {}
    for p in P: by.setdefault(p["collection"], []).append(p["pred"] - p["truth"])
    acc, ns = [], []
    for k in spans:
        e = []
        for v in by.values():
            c = np.concatenate([[0], np.cumsum(v)])
            if len(c) > k: e += list(c[k:] - c[:-k])
        acc.append(np.mean(np.abs(e) < 0.5) if e else np.nan); ns.append(len(e))
    return np.array(acc), np.array(ns)


def fig_span():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, kind, xl in ((axes[0], "relative", "annotated winding difference spanned (windings)"),
                         (axes[1], "same", "points spanned along a same-winding chain (about 19 fit voxels each)")):
        spans = [1, 2, 3, 4, 6, 8]
        for bi, (run, label, col) in enumerate(BANDS):
            acc, ns = span_curve(load(run, kind), spans)
            ax.plot(spans, 100 * acc, "-o", color=col, ms=6, mec=SURF, mew=2)
            ax.annotate(f"{label.split(' z')[0]} ({100*acc[0]:.0f}% at span 1)", (spans[-1], 100 * acc[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK2, fontsize=8.5)
        ax.set_xlabel(xl); ax.set_xticks(spans); ax.set_xlim(0.5, 14)
        ax.set_title({"relative": "Relative-winding pairs", "same": "Same-winding chains"}[kind], loc="left")
    axes[0].set_ylabel("agreement with human (% within 0.5 winding)"); axes[0].set_ylim(0, 102)
    fig.suptitle("Accuracy of the automatic field decays with the span of a constraint", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "span_accuracy.png", dpi=150); plt.close(fig)


def fig_hist():
    # Share of pairs per bin as step outlines, so the two bands (different n) can be compared without
    # overlapping fills; the shaded zone is the +-0.5 winding tolerance counted as agreement.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    bins = np.linspace(-1.5, 1.5, 61)
    for ax, kind in zip(axes, ("relative", "same")):
        ax.axvspan(-0.5, 0.5, color="#efeeea", zorder=0, lw=0)
        ax.text(0, 1.0, "within 0.5 winding = agreement", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.5, color=INK2)
        for run, label, col in BANDS:
            e = np.clip([p["pred"] - p["truth"] for p in load(run, kind)], -1.49, 1.49)
            w = np.full(len(e), 100.0 / len(e))
            ax.hist(e, bins=bins, weights=w, histtype="step", color=col, lw=1.8, label=f"{label} (n={len(e)})", zorder=3)
        ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
        ax.set_title({"relative": "Relative-winding consecutive pairs", "same": "Same-winding consecutive pairs"}[kind], loc="left", pad=14)
        ax.set_xlabel("field winding difference minus annotated difference")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right", handlelength=1.2)
    axes[0].set_ylabel("share of pairs per bin (%)")
    fig.tight_layout(); fig.savefig(OUT / "error_histograms.png", dpi=150); plt.close(fig)


def fig_conf():
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for run, label, col in BANDS:
        P = load(run, "relative"); c = np.array([p["conf"] for p in P]); ok = np.abs([p["pred"] - p["truth"] for p in P]) < 0.5
        order = np.argsort(-c); cov = np.arange(1, len(c) + 1) / len(c); acc = np.cumsum(ok[order]) / np.arange(1, len(c) + 1)
        ax.plot(100 * cov, 100 * acc, color=col)
        ax.annotate(f"{label.split(' z')[0]}\n{100*acc[-1]:.1f}% at full coverage", (100, 100 * acc[-1]), xytext=(8, 0),
                    textcoords="offset points", ha="left", va="center", color=INK2, fontsize=8.5, annotation_clip=False)
    ax.set_xlabel("relative pairs kept, most confident first (%)"); ax.set_ylabel("agreement with human (%)"); ax.set_ylim(90, 101.5)
    ax.set_title("Confidence ranks relative constraints usefully", loc="left"); ax.set_xlim(0, 100)
    fig.tight_layout(rect=(0, 0, 0.8, 1)); fig.savefig(OUT / "confidence_coverage.png", dpi=150); plt.close(fig)


def fig_fits(roots):
    """Seed replicates of the held-out fit experiment: bar = mean over seeds, whisker = min-max."""
    order = ["none", "auto_sep", "human_half", "human_half_autosep"]
    names = {"none": "no winding constraints", "auto_sep": "automatic only", "human_half": "human (train half)",
             "human_half_autosep": "human + automatic\n(separate file)"}
    cols = {"none": "#a3a29b", "auto_sep": BLUE, "human_half": ORANGE, "human_half_autosep": AQUA}
    metrics = [("satisfied_points_fraction", None, "held-out points satisfied\n(fitter criterion)"),
               ("pairs_within_0_5_fraction", "relative", "held-out relative pairs\nwithin 0.5 winding"),
               ("pairs_within_0_5_fraction", "same", "held-out same-winding pairs\nwithin 0.5 winding")]
    data = {}
    for a in order:
        vals = []
        for r in roots:
            f = Path(r) / f"eval_{a}_on_human_test.json"
            if f.exists():
                s_ = json.load(open(f))["summary"]
                vals.append([s_[k] if kind is None else s_[kind][k] for k, kind, _ in metrics])
        if vals:
            data[a] = 100 * np.array(vals)
    if not data:
        return
    arms = [a for a in order if a in data]
    nseed = min(len(v) for v in data.values())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for j, (_, _, title) in enumerate(metrics):
        ax = axes[j]; y = np.arange(len(arms))[::-1]
        m = [data[a][:, j].mean() for a in arms]; lo = [data[a][:, j].min() for a in arms]; hi = [data[a][:, j].max() for a in arms]
        ax.hlines(y, lo, hi, color=[cols[a] for a in arms], lw=3, alpha=0.45)
        ax.scatter(m, y, s=90, color=[cols[a] for a in arms], edgecolors=SURF, linewidths=2, zorder=3)
        lo_x = min(lo) - 8
        for yy, v, h in zip(y, m, hi): ax.text(h + 0.6, yy, f"{v:.1f}%", va="center", color=INK, fontsize=9)
        ax.set_xlim(max(0, 5 * np.floor(lo_x / 5)), max(hi) + 8); ax.set_ylim(-0.6, len(arms) - 0.4)
        ax.set_yticks(y); ax.set_yticklabels([names[a] for a in arms] if j == 0 else [""] * len(arms))
        ax.grid(axis="y", visible=False); ax.set_axisbelow(True); ax.set_title(title, loc="left", fontsize=10)
    fig.suptitle(f"Held-out band z 8000-9000: spiral fits with identical settings, {nseed} runs (dot = mean, band = min-max over runs)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "fit_experiment.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_span(); fig_hist(); fig_conf()
    fig_fits(sys.argv[1:])
    print("figures in", OUT)
