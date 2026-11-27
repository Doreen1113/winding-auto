#!/usr/bin/env python
"""Stage 2 of the fit error map: cell-level failure scores from loop_errmap_dump.py output, validated
against the human points' satisfied / unsatisfied flags.

Cells are boxes of --cell fit voxels (z, y, x).  A cell is "occupied" (part of the scroll area the map
covers) when it holds automatic chain points or patch vertices.  Per occupied cell:
  auto_bad    share of automatic chain pairs whose fitted winding difference is off the claim by > 0.5
  auto_err    mean |fitted - claimed| winding difference of those pairs (clipped at 1)
  auto_unsat  share of automatic chain points the fitter's own criterion calls unsatisfied
  patch_res   mean |w - round(w)| of the fitted winding on patch vertices
  patch_unsat 1 - mean patch-level satisfied fraction (from the fit's satisfied_fitted.json)
  normal_ang  mean 1 - |cos| between the Lasagna normal and the fitted winding gradient (y, x)
  dr_anom     |log| ratio of the fitted |grad w| to the median of the 5x5 neighbouring cells
  seed_dis    (with --ensemble) spread of the fitted winding across the other seeds of the arm,
              after removing each seed's band-wide integer offset
Features are smoothed over neighbouring cells (count-weighted Gaussian, sigma 1 cell).
Combined scores: "rank" = mean percentile of the features (no labels used); "lr_xband" = logistic
regression trained on the OTHER band's label points (needs --pair).

  python experiments/loop_errmap_eval.py --npz A.npz [--ensemble B.npz C.npz ...] --z 10000 11000 \
      [--labels test|all] [--train-npz OTHER_BAND.npz ...] --out report.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FEATS = ['auto_bad', 'auto_err', 'auto_unsat', 'patch_res', 'patch_unsat', 'normal_ang', 'dr_anom', 'seed_dis']


def lasagna_normals(zyx, z0, z1, every=8, cache=None):
    """Lasagna (nx, ny) at fit-frame points, nearest of every `every`-th work slice; cached per band
    (the sample points of loop_errmap_dump.py are the same for every checkpoint of a band)."""
    if cache and Path(cache).exists():
        C = np.load(cache)
        if len(C['zyx']) == len(zyx) and np.allclose(C['zyx'], zyx):
            return C['nx'], C['ny']
    from winding_auto.config import load_config
    from winding_auto.data import Band
    cfg = load_config(str(Path(__file__).resolve().parents[1] / 'configs/paris4.yaml'),
                      {'band.z_begin': int(z0), 'band.z_end': int(z1)})
    band = Band(cfg, verbose=False)
    W = band.fit_to_work(zyx.astype(np.float64))
    nz = band.shape[0]
    slices = np.arange(every // 2, nz, every)
    k = np.clip(np.round((W[:, 0] - every // 2) / every).astype(int), 0, len(slices) - 1)
    NX = np.zeros(len(zyx), np.float32); NY = np.zeros(len(zyx), np.float32)
    for j, zi in enumerate(slices):
        m = k == j
        if not m.any():
            continue
        S = band.slice(int(zi), keys=('nx', 'ny'))
        NX[m] = ndi.map_coordinates(S['nx'], [W[m, 1], W[m, 2]], order=1, mode='nearest')
        NY[m] = ndi.map_coordinates(S['ny'], [W[m, 1], W[m, 2]], order=1, mode='nearest')
    if cache:
        np.savez_compressed(cache, zyx=zyx, nx=NX, ny=NY)
    return NX, NY


def lasagna_cos(zyx, grad, z0, z1, every=8, cache=None):
    """|cos| between Lasagna (nx, ny) and the fitted gradient (gy, gx); nan where no normal."""
    nx, ny = lasagna_normals(zyx, z0, z1, every, cache)
    gy, gx = grad[:, 1], grad[:, 2]
    nn = np.hypot(nx, ny); gn = np.hypot(gy, gx) + 1e-9
    c = np.abs(nx * gx + ny * gy) / (nn * gn + 1e-9)
    c[nn < 0.3] = np.nan
    return c.astype(np.float32)


class Grid:
    def __init__(self, z0, z1, cell, lo_yx, hi_yx):
        self.cell = np.array(cell, float)
        self.lo = np.array([z0, lo_yx[0], lo_yx[1]], float)
        self.shape = tuple(int(np.ceil((h - l) / c)) for l, h, c in
                           zip(self.lo, [z1, hi_yx[0], hi_yx[1]], self.cell))

    def idx(self, zyx):
        i = np.floor((zyx - self.lo) / self.cell).astype(int)
        for d in range(3):
            i[:, d] = np.clip(i[:, d], 0, self.shape[d] - 1)
        return np.ravel_multi_index(i.T, self.shape)

    def mean(self, zyx, v):
        n = np.zeros(int(np.prod(self.shape))); s = np.zeros_like(n)
        ok = np.isfinite(v)
        ii = self.idx(zyx[ok])
        np.add.at(n, ii, 1.0); np.add.at(s, ii, v[ok])
        return s.reshape(self.shape), n.reshape(self.shape)


def smooth(s, n, sigma=1.0):
    S = ndi.gaussian_filter(s, (0.5 * sigma, sigma, sigma), mode='constant')
    N = ndi.gaussian_filter(n, (0.5 * sigma, sigma, sigma), mode='constant')
    return np.where(N > 1e-3, S / np.maximum(N, 1e-9), np.nan)


def cell_features(D, grid, cosv, ens):
    F = {}
    err = np.abs(D['ap_pred'] - D['ap_ann'])
    for name, v in (('auto_bad', (err > 0.5).astype(float)), ('auto_err', np.minimum(err, 1.0))):
        F[name] = smooth(*grid.mean(D['ap_zyx'], v))
    F['auto_unsat'] = smooth(*grid.mean(D['apt_zyx'], 1.0 - D['apt_sat'].astype(float)))
    F['patch_res'] = smooth(*grid.mean(D['pv_zyx'], D['pv_res'].astype(float)))
    F['patch_unsat'] = smooth(*grid.mean(D['pv_zyx'], 1.0 - D['pv_psat'].astype(float)))
    F['normal_ang'] = smooth(*grid.mean(D['g_zyx'], 1.0 - cosv))
    gm = np.hypot(D['g_grad'][:, 1], D['g_grad'][:, 2])
    s, n = grid.mean(D['g_zyx'], np.log(gm + 1e-6))
    lg = np.where(n > 0, s / np.maximum(n, 1e-9), np.nan)
    med = ndi.generic_filter(lg, np.nanmedian, size=(1, 5, 5), mode='constant', cval=np.nan)
    F['dr_anom'] = smooth(np.nan_to_num(np.abs(lg - med)) * (n > 0), (n > 0).astype(float))
    if ens:
        # spread of other seeds' winding at the same sample points, after a global integer offset
        dev = []
        for E in ens:
            dth = E['pv_th'] - D['pv_th']
            d = (E['pv_w'] - D['pv_w']) + (dth - (dth + np.pi) % (2 * np.pi) + np.pi) / (2 * np.pi)
            dev.append(d - np.round(np.nanmedian(d)))
        dev = np.minimum(np.abs(np.stack(dev)), 2.0)
        F['seed_dis'] = smooth(*grid.mean(D['pv_zyx'], np.nanmean(dev, 0)))
    occ = (grid.mean(D['apt_zyx'], np.ones(len(D['apt_zyx'])))[1] + grid.mean(D['pv_zyx'], np.ones(len(D['pv_zyx'])))[1]) > 0
    return F, occ


def rank_score(F, occ, names):
    R = []
    for nm in names:
        f = F[nm]
        v = f[occ]
        r = np.full(f.shape, np.nan)
        ok = np.isfinite(v)
        rr = np.full(v.shape, np.nan)
        rr[ok] = (np.argsort(np.argsort(v[ok])) + 0.5) / ok.sum()
        r[occ] = rr
        R.append(r)
    R = np.stack(R)
    return np.nanmean(R, 0)


def coverage(score, occ, cell_of_label, bad, frac=0.10):
    s = np.where(occ, np.nan_to_num(score, nan=-1), -np.inf).ravel()
    n_occ = int(occ.sum())
    top = np.argsort(-s)[:max(1, int(round(frac * n_occ)))]
    mask = np.zeros(s.shape, bool); mask[top] = True
    return float(mask[cell_of_label][bad].mean()), float(mask[cell_of_label].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--ensemble', nargs='*', default=[])
    ap.add_argument('--z', nargs=2, type=float, required=True)
    ap.add_argument('--cell', nargs=3, type=float, default=[100, 100, 100])
    ap.add_argument('--labels', choices=['test', 'all'], default='test')
    ap.add_argument('--normals-cache', default=None)
    ap.add_argument('--cache', default=None, help='npz to cache / reuse the computed cell features')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    D = dict(np.load(a.npz))
    ens = [dict(np.load(p)) for p in a.ensemble]
    allz = np.concatenate([D['apt_zyx'], D['pv_zyx']])
    grid = Grid(a.z[0], a.z[1], a.cell, allz[:, 1:].min(0) - 1, allz[:, 1:].max(0) + 1)
    cosv = lasagna_cos(D['g_zyx'], D['g_grad'], a.z[0], a.z[1], cache=a.normals_cache)
    F, occ = cell_features(D, grid, cosv, ens)
    keep = np.ones(len(D['lab_sat']), bool) if a.labels == 'all' else D['lab_half'] == 0
    lc = grid.idx(D['lab_zyx'][keep]); bad = ~D['lab_sat'][keep]
    rep = {'npz': a.npz, 'labels': a.labels, 'n_label_points': int(keep.sum()), 'fail_rate': float(bad.mean()),
           'n_occupied_cells': int(occ.sum()), 'cell': a.cell, 'features': {}}
    names = [n for n in FEATS if n in F]
    X = []
    for nm in names:
        v = F[nm].ravel()[lc]
        X.append(v)
        ok = np.isfinite(v)
        auc = roc_auc_score(bad[ok], v[ok]) if 0 < bad[ok].mean() < 1 else float('nan')
        cov, labcov = coverage(F[nm], occ, lc, bad)
        rep['features'][nm] = {'auc': auc, 'coverage_top10': cov, 'label_points_in_top10': labcov, 'n': int(ok.sum())}
        print(f'{nm:12s} AUC {auc:.3f}  top10%-area covers {100 * cov:.1f}% of failures '
              f'({100 * labcov:.1f}% of all label points); n={ok.sum()}')
    comb = rank_score(F, occ, names)
    v = comb.ravel()[lc]; ok = np.isfinite(v)
    auc = roc_auc_score(bad[ok], v[ok]); cov, labcov = coverage(comb, occ, lc, bad)
    rep['features']['rank_mean'] = {'auc': auc, 'coverage_top10': cov, 'label_points_in_top10': labcov}
    print(f'{"rank_mean":12s} AUC {auc:.3f}  top10%-area covers {100 * cov:.1f}% of failures ({100 * labcov:.1f}% of label pts)')
    print(f'labels {keep.sum()} points, fail rate {bad.mean():.3f}; occupied cells {occ.sum()}')
    if a.cache:
        np.savez_compressed(a.cache, occ=occ, lc=lc, bad=bad, names=np.array(names), lo=grid.lo, cellsize=grid.cell,
                            **{'F_' + k: F[k] for k in names}, comb=comb)
    json.dump(rep, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
