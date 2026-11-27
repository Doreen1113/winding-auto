"""CT overlays for RESULTS.md: dense field, exported constraints, and a failure case (band z 10000-11000,
the band whose CT is cached at level 3)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from winding_auto.cli import load_field
from winding_auto.config import load_config
from winding_auto.data import Band
from winding_auto.pcl import read_collections, filter_band

OUT = Path("docs/figures"); OUT.mkdir(parents=True, exist_ok=True)
SURF, INK = "#fcfcfb", "#0b0b0b"
cfg = load_config("configs/paris4.yaml"); band = Band(cfg, verbose=False)
field = load_field("runs/band10000"); g = band.geom["fit"]
rel_h = filter_band(read_collections(cfg["annotations"]["relative_windings"]), g["z0"], g["z1"], 2)
same_h = filter_band(read_collections(cfg["annotations"]["same_windings"]), g["z0"], g["z1"], 2)

# 1) dense field on a full slice next to the CT
k = 24; z = int(field.zs[k])   # export uses every 8th solved slice
s = band.slice(z, keys=("ct",)); ct = s["ct"]; umb = field.umb_yx[k]
w = field.w_slice(k); v = np.asarray(field.valid[k])
fig, ax = plt.subplots(1, 2, figsize=(14, 6.8), facecolor=SURF)
ax[0].imshow(ct, cmap="gray", vmin=0, vmax=255); ax[0].set_title(f"CT, level 3 (19.2 um), fit z = {band.work_to_fit(np.array([[z,0,0]]))[0,0]:.0f}", loc="left", color=INK)
ax[1].imshow(ct, cmap="gray", vmin=0, vmax=255)
wv = np.where(v, w, np.nan)
im = ax[1].imshow(wv, cmap="viridis", alpha=0.9, interpolation="nearest")
lv = np.arange(np.floor(np.nanmin(wv) / 5) * 5, np.nanmax(wv) + 5, 5)
ax[1].contour(np.where(v, w, np.nan), levels=lv, colors="white", linewidths=0.6)
cb = fig.colorbar(im, ax=ax[1], fraction=0.035, pad=0.01); cb.set_label("relative winding number w (white lines every 5 windings)")
ax[1].set_title("dense relative winding field", loc="left", color=INK)
for a in ax:
    a.plot(umb[1], umb[0], "+", color="#2a78d6", ms=14, mew=2); a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(OUT / "field_overview.png", dpi=110, facecolor=SURF); plt.close(fig)

# 2) zoom: human annotations vs exported constraints on the CT
auto_rel = read_collections("runs/band10000/export_v2/relative_windings.json")
auto_same = read_collections("runs/band10000/export_v2/same_windings.json")
zf = band.work_to_fit(np.array([[z, 0, 0]]))[0, 0]
def on_slice(cols, tol=1.5):
    out = []
    for c in cols.values():
        q = band.fit_to_work(c.points_zyx)
        if np.all(np.abs(q[:, 0] - z) < tol): out.append((c, q))
    return out
y0, x0 = int(umb[0]) - 250, int(umb[1]) + 150
Y, X = (y0, y0 + 360), (x0, x0 + 360)
fig, ax = plt.subplots(1, 2, figsize=(14, 7), facecolor=SURF)
for a in ax:
    a.imshow(ct[Y[0]:Y[1], X[0]:X[1]], cmap="gray", vmin=0, vmax=255, extent=(X[0], X[1], Y[1], Y[0]))
    a.set_xlim(*X); a.set_ylim(Y[1], Y[0]); a.set_xticks([]); a.set_yticks([])
for c, q in on_slice(auto_same):
    ax[0].plot(q[:, 2], q[:, 1], "-", color="#1baf7a", lw=1.6)
for c, q in on_slice(auto_rel):
    ax[0].plot(q[:, 2], q[:, 1], "-o", color="#eb6834", lw=1.0, ms=3.5, mec="#eb6834")
ax[0].set_title("automatic: relative chains (orange, one point per sheet) and same-winding chains (green)", loc="left", color=INK, fontsize=10, pad=8)
# the field's integer level sets in the crop
wc = w[Y[0]:Y[1], X[0]:X[1]]; vc = v[Y[0]:Y[1], X[0]:X[1]]
ax[1].contour(np.arange(X[0], X[1]), np.arange(Y[0], Y[1]), np.where(vc, np.sin(np.pi * wc), np.nan), levels=[0], colors="#eda100", linewidths=0.9)
ax[1].set_title("integer level sets of w (yellow) = predicted sheet positions of each winding", loc="left", color=INK, fontsize=10, pad=8)
fig.tight_layout(); fig.subplots_adjust(top=0.94); fig.savefig(OUT / "constraints_on_ct.png", dpi=110, facecolor=SURF); plt.close(fig)

# 3) failure case: slow drift along a long human same-winding chain in a compressed / folded region
kk = int(np.argmin(np.abs(field.zs - 179))); zz = int(field.zs[kk])
ct2 = band.slice(zz, keys=("ct",))["ct"]; w2 = field.w_slice(kk); v2 = np.asarray(field.valid[kk])
ch = [same_h[c] for c in ("67", "68", "69", "70") if c in same_h]
qs = [band.fit_to_work(c.points_zyx) for c in ch]
allq = np.concatenate(qs); Y = (int(allq[:, 1].min()) - 60, int(allq[:, 1].max()) + 60); X = (int(allq[:, 2].min()) - 60, int(allq[:, 2].max()) + 60)
fig, ax = plt.subplots(1, 2, figsize=(12, 7), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1.25]})
ax[0].imshow(ct2[Y[0]:Y[1], X[0]:X[1]], cmap="gray", vmin=0, vmax=255, extent=(X[0], X[1], Y[1], Y[0]))
ax[0].imshow(np.where(v2, w2 % 1.0, np.nan)[Y[0]:Y[1], X[0]:X[1]], cmap="twilight", alpha=0.6, extent=(X[0], X[1], Y[1], Y[0]))
for q in qs: ax[0].plot(q[:, 2], q[:, 1], "-", color="#2a78d6", lw=1.5)
ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].set_title("human same-winding chains (blue) over w mod 1", loc="left", color=INK, fontsize=10, pad=8)
from scipy import ndimage as ndi
for q, c in zip(qs, ch):
    th = np.unwrap(np.arctan2(q[:, 1] - field.umb_yx[kk, 0], q[:, 2] - field.umb_yx[kk, 1]))
    uu = ndi.map_coordinates(np.asarray(field.u[kk], dtype=np.float32), [q[:, 1], q[:, 2]], order=1)
    ww = uu + field.sense * (th - th[0]) / (2 * np.pi)
    ax[1].plot(np.arange(len(ww)) * 19, ww - ww[0], color="#2a78d6", lw=1.5)
ax[1].axhspan(-0.5, 0.5, color="#e4e3df", zorder=0)
ax[1].set_xlabel("distance along chain (fit voxels)"); ax[1].set_ylabel("w - w(start)  (windings; should stay 0)")
ax[1].set_title("failure case: the field drifts ~2 windings along one sheet", loc="left", color=INK, fontsize=10, pad=8)
fig.tight_layout(); fig.savefig(OUT / "failure_drift.png", dpi=110, facecolor=SURF); plt.close(fig)
print("overlays written")
