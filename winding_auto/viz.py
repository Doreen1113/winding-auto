"""Figures: winding field maps, overlays on CT slices, and evaluation histograms."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import Band
from .field import WindingField
from .pcl import Collection


def field_overview(band: Band, field: WindingField, k: int, out: Path, cols: dict[str, Collection] | None = None, ct: bool = True, crop=None):
    z = int(field.zs[k])
    keys = ("cos", "ct") if ct else ("cos",)
    try:
        s = band.slice(z, keys=keys)
    except Exception:
        s = band.slice(z, keys=("cos",))
    w = field.w_slice(k)
    v = field.valid[k]
    bg = s.get("ct", s["cos"])
    fig, ax = plt.subplots(1, 3, figsize=(27, 9))
    ax[0].imshow(bg, cmap="gray"); ax[0].set_title(f"{'CT' if 'ct' in s else 'Lasagna cos'}  (work z={z}, fit z~{band.work_to_fit(np.array([[z,0,0]]))[0,0]:.0f})")
    im = ax[1].imshow(np.where(v, w, np.nan), cmap="twilight", interpolation="nearest"); ax[1].set_title("winding field w (periodic colours; integer = sheet)")
    ax[2].imshow(bg, cmap="gray")
    frac = np.where(v, np.abs(((w + 0.5) % 1.0) - 0.5), np.nan)
    ax[2].imshow(np.where(frac < 0.08, 1.0, np.nan), cmap="autumn", vmin=0, vmax=1, alpha=0.9, interpolation="nearest")
    ax[2].set_title("integer level sets of w over the slice (predicted sheets)")
    umb = band.umbilicus_yx(z)
    for a in ax:
        a.plot(umb[1], umb[0], "c+", ms=14, mew=2)
        if cols:
            for c in cols.values():
                q = band.fit_to_work(c.points_zyx)
                m = np.abs(q[:, 0] - z) < 3
                if m.sum() >= 2:
                    a.plot(q[m, 2], q[m, 1], ".-", color="lime" if c.wind is None else "red", ms=4, lw=0.8)
        if crop:
            a.set_xlim(crop[2], crop[3]); a.set_ylim(crop[1], crop[0])
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)


def error_histogram(pairs_json: Path, out: Path, title: str):
    import json
    pairs = json.loads(Path(pairs_json).read_text())
    if not pairs:
        return
    err = np.array([p["pred"] - p["truth"] for p in pairs])
    conf = np.array([p["conf"] for p in pairs])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(np.clip(err, -2.5, 2.5), bins=np.linspace(-2.5, 2.5, 51), color="#3b6ea8")
    ax[0].set_xlabel("predicted - annotated winding difference"); ax[0].set_ylabel("consecutive point pairs"); ax[0].set_title(title)
    ok = np.abs(err) < 0.5
    bins = np.linspace(0, 1, 11)
    idx = np.digitize(conf, bins) - 1
    acc = [ok[idx == i].mean() if (idx == i).any() else np.nan for i in range(10)]
    ax[1].bar((bins[:-1] + bins[1:]) / 2, acc, width=0.09, color="#c0663b")
    ax[1].set_xlabel("confidence"); ax[1].set_ylabel("agreement (|err| < 0.5)"); ax[1].set_ylim(0, 1.02); ax[1].set_title("agreement vs confidence")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
