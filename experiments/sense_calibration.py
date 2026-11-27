"""Which sign of theta is the outward sense?  Solve each test slice with both signs and compare the
fine-level weighted residual and the circulation of the edge targets around circles."""
import sys, yaml, numpy as np, torch
from scipy import ndimage as ndi
from winding_auto.config import load_config
from winding_auto.data import Band
from winding_auto.field import slice_features, _edges_for_sense, _solve_slice
from winding_auto.solve import weighted_residual

cfg = load_config("configs/paris4.yaml"); p = yaml.safe_load(open("configs/field_default.yaml"))
band = Band(cfg, verbose=False)
for z in [int(a) for a in sys.argv[1:]] or [115, 372, 359]:
    f = slice_features(band, z, p, device="cuda")
    for sense in (+1.0, -1.0):
        e = _edges_for_sense([f], band, p, sense, "cuda")
        u = torch.from_numpy(_solve_slice(f, band, p, sense, "cuda", None)[0])[None].cuda()
        res = weighted_residual(u, e)
        # circulation of the x/y edge targets around circles (all edges carry a target)
        tx = e.tx[0].cpu().numpy(); ty = e.ty[0].cpu().numpy()
        circ = []
        for r in np.linspace(150, 900, 16):
            n = int(2 * np.pi * r); t = np.linspace(-np.pi, np.pi, n, endpoint=False)
            yy = f.umb_yx[0] + r * np.sin(t); xx = f.umb_yx[1] + r * np.cos(t)
            if yy.min() < 2 or xx.min() < 2 or yy.max() > ty.shape[0] - 2 or xx.max() > tx.shape[1] - 2: continue
            # path integral of the target vector field (tx, ty) along the circle (bilinear samples)
            gx = ndi.map_coordinates(tx, [yy, xx - 0.5], order=1); gy = ndi.map_coordinates(ty, [yy - 0.5, xx], order=1)
            dx = np.gradient(xx); dy = np.gradient(yy)
            circ.append(float(np.sum(gx * dx + gy * dy)))
        print(f"z={z} sense={sense:+.0f}: weighted residual {res:.5f}; target circulation per turn: median {np.median(circ):+.3f} (n={len(circ)}, values {np.round(circ,2)[:8]})", flush=True)
        del e, u
