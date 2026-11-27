#!/usr/bin/env python
"""Fit error map kill test, multi-scale version (follows loop_errmap_eval.py, which uses one 100^3 grid).

For each (band, arm) and each seed's dump (loop_errmap_dump.py), features are averaged in cells of
several sizes; the map's "area" is the set of cells that hold patch vertices or automatic chain points.
Seed disagreement (seed_dis) uses the OTHER seeds of the same arm and band.
A logistic combination is trained on the other band's label points (same arm, all seeds, same scale)
and applied here ("lr_xband"); no label of the scored band is used to build any score.
Kill test: AUC >= 0.75 and the top 10 % of the area holds >= 50 % of the failed label points.

  python experiments/loop_errmap_eval2.py --dir ERRMAP_DIR --out report.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_errmap_eval import Grid, lasagna_cos  # noqa: E402

BANDS = {'dev': (10000, 11000), 'ho': (8000, 9000)}
FEATS = ['auto_bad', 'auto_unsat', 'patch_res', 'patch_unsat', 'normal_ang', 'dr_anom', 'seed_dis']
CELLS = [(40, 20, 20), (60, 40, 40), (100, 100, 100)]


def wdiff(E, D):
    dth = E['pv_th'] - D['pv_th']
    d = (E['pv_w'] - D['pv_w']) + (dth - (dth + np.pi) % (2 * np.pi) + np.pi) / (2 * np.pi)
    return d - np.round(np.nanmedian(d))


def cellmean(grid, zyx, v):
    s, n = grid.mean(zyx, v.astype(float))
    return np.where(n > 0, s / np.maximum(n, 1e-9), np.nan), n


def features(D, others, cosv, grid):
    F = {}
    err = np.abs(D['ap_pred'] - D['ap_ann'])
    F['auto_bad'], _ = cellmean(grid, D['ap_zyx'], err > 0.5)
    F['auto_unsat'], na = cellmean(grid, D['apt_zyx'], ~D['apt_sat'])
    F['patch_res'], npv = cellmean(grid, D['pv_zyx'], D['pv_res'])
    F['patch_unsat'], _ = cellmean(grid, D['pv_zyx'], 1 - D['pv_psat'])
    F['normal_ang'], _ = cellmean(grid, D['g_zyx'], 1 - cosv)
    gm = np.log(np.hypot(D['g_grad'][:, 1], D['g_grad'][:, 2]) + 1e-6)
    from scipy import ndimage as ndi
    s_, n_ = grid.mean(D['g_zyx'], gm)
    lg = np.where(n_ > 0, s_ / np.maximum(n_, 1e-9), np.nan)
    sm = ndi.gaussian_filter(s_, (0.5, 3, 3)) / np.maximum(ndi.gaussian_filter(n_, (0.5, 3, 3)), 1e-9)
    F['dr_anom'] = np.abs(lg - sm)
    if others:
        dis = np.nanmean(np.minimum(np.abs(np.stack([wdiff(E, D) for E in others])), 2.0), 0)
        F['seed_dis'], _ = cellmean(grid, D['pv_zyx'], dis)
    occ = (na + npv) > 0
    return F, occ


def coverage(score, occ, lc, bad, frac=0.10):
    s = np.where(occ, np.nan_to_num(score, nan=-np.inf), -np.inf).ravel()
    order = np.argsort(-s, kind='stable')
    top = order[:max(1, int(round(frac * occ.sum())))]
    m = np.zeros(s.size, bool); m[top] = True
    return float(m[lc][bad].mean()), float(m[lc].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--arms', nargs='+', default=['none', 'human_half'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    rows = {}   # (band, arm, seed, cell) -> dict(X, bad, half, F, occ, lc)
    for band, (z0, z1) in BANDS.items():
        for arm in a.arms:
            dumps = {s: dict(np.load(d / f'{band}_{arm}_s{s}.npz')) for s in a.seeds}
            for s, D in dumps.items():
                cosv = lasagna_cos(D['g_zyx'], D['g_grad'], z0, z1, cache=str(d / f'normals_{band}.npz'))
                others = [dumps[t] for t in a.seeds if t != s]
                allz = np.concatenate([D['apt_zyx'], D['pv_zyx']])
                for cell in CELLS:
                    grid = Grid(z0, z1, cell, allz[:, 1:].min(0) - 1, allz[:, 1:].max(0) + 1)
                    F, occ = features(D, others, cosv, grid)
                    lc = grid.idx(D['lab_zyx'])
                    X = np.stack([F[n].ravel()[lc] for n in FEATS], 1)
                    rows[(band, arm, s, cell)] = dict(X=X, bad=~D['lab_sat'], half=D['lab_half'], F=F, occ=occ, lc=lc)
                print(f'{band} {arm} s{s} done', flush=True)
    rep = []
    for (band, arm, s, cell), r in rows.items():
        other = 'ho' if band == 'dev' else 'dev'
        tr = [rows[(other, arm, t, cell)] for t in a.seeds]
        Xt = np.concatenate([q['X'][q['half'] == 0] for q in tr]); yt = np.concatenate([q['bad'][q['half'] == 0] for q in tr])
        mu = np.nanmean(Xt, 0); sd = np.nanstd(Xt, 0) + 1e-9
        Z = lambda X: np.nan_to_num((X - mu) / sd)
        clf = LogisticRegression(C=0.3, max_iter=2000).fit(Z(Xt), yt)
        for labels in (['test'] if arm != 'none' else ['test', 'all']):
            keep = r['half'] == 0 if labels == 'test' else np.ones(len(r['bad']), bool)
            bad, lc = r['bad'][keep], r['lc'][keep]
            res = {'band': band, 'arm': arm, 'seed': s, 'cell': cell, 'labels': labels, 'n': int(keep.sum()),
                   'fail_rate': float(bad.mean())}
            for j, n in enumerate(FEATS):
                v = r['X'][keep, j]; ok = np.isfinite(v)
                res[n + '_auc'] = float(roc_auc_score(bad[ok], v[ok])) if ok.sum() > 20 else float('nan')
                res[n + '_cov'], res[n + '_lab'] = coverage(r['F'][n], r['occ'], lc, bad)
            shape = r['occ'].shape
            Fall = np.stack([r['F'][n].ravel() for n in FEATS], 1)
            sc = clf.predict_proba(Z(Fall))[:, 1].reshape(shape)
            v = sc.ravel()[lc]
            res['lr_xband_auc'] = float(roc_auc_score(bad, v))
            res['lr_xband_cov'], res['lr_xband_lab'] = coverage(sc, r['occ'], lc, bad)
            rep.append(res)
    json.dump(rep, open(a.out, 'w'), indent=1)
    # summary: mean over seeds
    keys = [k[:-4] for k in rep[0] if k.endswith('_auc')]
    print('band arm labels cell | ' + ' | '.join(f'{k} AUC/cov' for k in keys))
    for band, arm, labels, cell in itertools.product(BANDS, a.arms, ['test', 'all'], CELLS):
        rr = [x for x in rep if x['band'] == band and x['arm'] == arm and x['labels'] == labels and tuple(x['cell']) == cell]
        if not rr:
            continue
        cells = [f"{np.nanmean([x[k + '_auc'] for x in rr]):.3f}/{100 * np.mean([x[k + '_cov'] for x in rr]):.0f}%" for k in keys]
        print(f'{band} {arm} {labels} {cell} | ' + ' | '.join(cells), flush=True)


if __name__ == '__main__':
    main()
