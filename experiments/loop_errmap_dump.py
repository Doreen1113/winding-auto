#!/usr/bin/env python
"""Stage 1 of the fit error map (sprint 2, "fit-in-the-loop"): evaluate one fitted checkpoint on
everything that is NOT a held-out label, plus the human labels themselves, and dump flat arrays.

Writes one npz with
  lab_*   human points (test half always, train half too) with the fitter's per-point satisfied flag
          (same criterion as eval_checkpoint_pcls.py; collection id, half: 0=test 1=train)
  ap_*    automatic chain pairs (consecutive points, no thinning): midpoint zyx, fitted and claimed
          winding difference, kind (0 same, 1 relative)
  apt_*   automatic chain points: zyx, fitter satisfied flag (median-snapped target of the chain)
  pv_*    patch vertices inside the band (grid stride --patch-stride): zyx, fractional residual
          |w - round(w)| of the fitted winding, patch-level satisfied fraction from the fit itself
  g_*     sample points (labels + random auto points + random patch vertices): fitted winding w and its
          scan-space gradient (dw/dz, dw/dy, dw/dx)

Run with the spiral-fitting venv:
  PYTHONPATH=<villa/spiral-fitting> FIT_SPIRAL_DEVICE=cpu python experiments/loop_errmap_dump.py \
     --checkpoint CK --dataset DS --auto DS_AUTO/drawn_control_points.json --split ROOT/split \
     --patches DS/verified_patches --satisfied FITDIR/satisfied_fitted.json --z 10000 11000 --out X.npz
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_checkpoint_pcls import build_strips, load_fitted_transform, score_strips  # noqa: E402
from sample_spiral import get_theta_and_radii  # noqa: E402  (villa)


DEV = torch.device(os.environ.get('FIT_SPIRAL_DEVICE', 'cpu'))


def fitted_w(transform, dr, zyx, chunk=65536, grad=False, theta=False):
    out, gout, tout = [], [], []
    for s in range(0, len(zyx), chunk):
        x = torch.as_tensor(zyx[s:s + chunk], dtype=torch.float32, device=DEV)
        if grad:
            x.requires_grad_(True)
            with torch.enable_grad():
                sp = transform(x)
                _, _, sh = get_theta_and_radii(sp[..., 1:], dr)
                w = sh / dr
                g, = torch.autograd.grad(w.sum(), x)
            out.append(w.detach().cpu().numpy()); gout.append(g.cpu().numpy())
        else:
            with torch.no_grad():
                sp = transform(x)
                th, _, sh = get_theta_and_radii(sp[..., 1:], dr)
                out.append((sh / dr).cpu().numpy()); tout.append(th.cpu().numpy())
    w = np.concatenate(out) if out else np.zeros(0, np.float32)
    if theta:
        return w, np.concatenate(tout)
    return (w, np.concatenate(gout)) if grad else w


def strip_records(files, z0, z1, spacing, transform, dr):
    strips, _ = build_strips(files, ['auto'] * len(files), z0, z1, spacing)
    zyx = [s['zyxs'].copy() for s in strips]
    score_strips(strips, transform, dr, DEV)
    return strips, zyx


def patch_vertices(a):
    import tifffile
    z0, z1 = a.z
    cache = Path(a.patches.rstrip('/') + f'_vertices_s{a.patch_stride}_z{int(z0)}.npz')
    cache = Path(a.patch_cache_dir) / cache.name if a.patch_cache_dir else cache
    if cache.exists():
        C = np.load(cache); pz, pid, names = C['zyx'], C['pid'], [str(n) for n in C['names']]
    else:
        pz, pid = [], []
        names = sorted(os.listdir(a.patches))
        for j, n in enumerate(names):
            d = Path(a.patches) / n
            try:
                X = tifffile.imread(d / 'x.tif')[::a.patch_stride, ::a.patch_stride]
                Y = tifffile.imread(d / 'y.tif')[::a.patch_stride, ::a.patch_stride]
                Z = tifffile.imread(d / 'z.tif')[::a.patch_stride, ::a.patch_stride]
            except Exception:
                continue
            ok = (Z >= z0) & (Z < z1) & (X > 0) & (Y > 0)
            if not ok.any():
                continue
            pz.append(np.stack([Z[ok], Y[ok], X[ok]], 1).astype(np.float32)); pid.append(np.full(ok.sum(), j, np.int32))
        pz = np.concatenate(pz); pid = np.concatenate(pid)
        np.savez(cache, zyx=pz, pid=pid, names=np.array(names))
    return pz, pid, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--auto', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--patches', required=True)
    ap.add_argument('--satisfied', required=True)
    ap.add_argument('--z', nargs=2, type=float, required=True)
    ap.add_argument('--patch-stride', type=int, default=2)
    ap.add_argument('--n-grad-auto', type=int, default=150000)
    ap.add_argument('--n-grad-patch', type=int, default=150000)
    ap.add_argument('--patch-cache-dir', default=None)
    ap.add_argument('--patches-only', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    if a.patches_only:
        patch_vertices(a); print('patch cache done'); return
    rng = np.random.default_rng(0)
    z0, z1 = a.z
    _, cfg, tr, dr = load_fitted_transform(a.checkpoint, Path(a.dataset) / 'umbilicus.json', DEV)
    spacing = float(cfg.get('pcl_unattached_pcl_min_point_spacing', 0.0) or 0.0)
    out = {'dr': float(dr.cpu())}

    # --- human labels (thinned exactly as the evaluation does) ---
    L = {k: [] for k in ('zyx', 'sat', 'coll', 'half', 'kind', 'w')}
    for half, sub in ((0, 'test'), (1, 'train')):
        files = [Path(a.split) / sub / 'same_windings.json', Path(a.split) / sub / 'relative_windings.json']
        strips, zyx = strip_records(files, z0, z1, spacing, tr, dr)
        for s, q in zip(strips, zyx):
            L['zyx'].append(q); L['sat'].append(np.array(s['per_point_satisfied'], bool))
            cid = (0 if 'same' in os.path.basename(s['source_file']) else 1) * 100000 + s['id'] + half * 1000000
            L['coll'].append(np.full(len(q), cid)); L['half'].append(np.full(len(q), half))
            L['kind'].append(np.full(len(q), 0 if s['kind'] == 'same' else 1))
            L['w'].append(np.array(s['fitted_winding'], np.float32))
        print(f'labels {sub}: {len(strips)} collections, {sum(len(q) for q in zyx)} points, '
              f'satisfied {np.mean(np.concatenate([np.array(s["per_point_satisfied"]) for s in strips])):.3f}', flush=True)
    for k, v in L.items():
        out['lab_' + k] = np.concatenate(v)

    # --- automatic chains (all points, no thinning) ---
    strips, zyx = strip_records([Path(a.auto)], z0, z1, 0.0, tr, dr)
    mids, pd, ad, kd, pts, psat, cidp = [], [], [], [], [], [], []
    for i, (s, q) in enumerate(zip(strips, zyx)):
        pred = np.array(s['pair_pred_diff'], np.float32)
        ann = np.array(s['pair_annotated_diff'], np.float32) if s['kind'] == 'relative' else np.zeros_like(pred)
        mids.append(0.5 * (q[1:] + q[:-1])); pd.append(pred); ad.append(ann)
        kd.append(np.full(len(pred), 0 if s['kind'] == 'same' else 1, np.int8))
        pts.append(q); psat.append(np.array(s['per_point_satisfied'], bool)); cidp.append(np.full(len(q), i))
    out.update(ap_zyx=np.concatenate(mids).astype(np.float32), ap_pred=np.concatenate(pd), ap_ann=np.concatenate(ad),
               ap_kind=np.concatenate(kd), apt_zyx=np.concatenate(pts).astype(np.float32),
               apt_sat=np.concatenate(psat), apt_chain=np.concatenate(cidp))
    print(f'auto: {len(strips)} chains, {len(out["apt_zyx"])} points, pair |err|>0.5 '
          f'{np.mean(np.abs(out["ap_pred"] - out["ap_ann"]) > 0.5):.3f}, point sat {out["apt_sat"].mean():.3f}', flush=True)

    # --- patches ---
    import tifffile
    sat = {p['id']: p['fraction'] for p in json.load(open(a.satisfied))['patches']}
    pz, pid, names = patch_vertices(a)
    pf = np.array([sat.get(names[j], np.nan) for j in range(len(names))], np.float32)[pid]
    w, th = fitted_w(tr, dr, pz, theta=True)
    out.update(pv_zyx=pz, pv_res=np.abs(w - np.round(w)).astype(np.float32), pv_psat=pf, pv_pid=pid, pv_w=w.astype(np.float32),
               pv_th=th.astype(np.float32))
    print(f'patches: {len(names)} dirs, {len(pz)} vertices in band; mean frac residual {out["pv_res"].mean():.3f}', flush=True)

    # --- gradients at sample points ---
    ia = rng.choice(len(out['apt_zyx']), min(a.n_grad_auto, len(out['apt_zyx'])), replace=False)
    ip = rng.choice(len(pz), min(a.n_grad_patch, len(pz)), replace=False)
    G = np.concatenate([out['lab_zyx'], out['apt_zyx'][ia], pz[ip]]).astype(np.float32)
    src = np.concatenate([np.zeros(len(out['lab_zyx'])), np.ones(len(ia)), 2 * np.ones(len(ip))]).astype(np.int8)
    wg, gg = fitted_w(tr, dr, G, chunk=16384, grad=True)
    out.update(g_zyx=G, g_src=src, g_w=wg.astype(np.float32), g_grad=gg.astype(np.float32))
    np.savez_compressed(a.out, **out)
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
