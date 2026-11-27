#!/usr/bin/env python
"""Fit-in-the-loop relabelling of automatic winding chains (sprint 2, "EM" step).

E-step: for every consecutive step of every automatic chain, read the fitted winding difference
under one or more arbiter fits (checkpoints of earlier fits that used NO held-out human points).
  k = round(median over arbiters of the fitted step)
  the step is "supported" when every arbiter's fitted step is within --tol of k.
Rules (--mode):
  relabel   supported -> the step becomes k (whatever the claim was); unsupported -> chain cut there
  filter    supported and k == claim -> kept; otherwise cut (drop, never change a claim)
  relabel_rel   like relabel for relative chains, like filter for same-winding chains
Optionally (--gate npz from loop_errmap_eval --cache, --gate-quantile q) only cells whose error-map
score is below the q-quantile are relabelled; elsewhere the chain keeps its original claims.
Chains are cut into pieces at dropped steps; pieces with >= 2 points are written as new collections
(wind_a = cumulative steps; a piece whose steps are all 0 is written as a same-winding collection).
--drop-names (json list or merge_dump_attach output) removes chains first (e.g. the cross-patch ones
for a noxp variant).

  PYTHONPATH=<villa/spiral-fitting> FIT_SPIRAL_DEVICE=cpu python experiments/loop_relabel.py \
     --auto DS/drawn_control_points.json --checkpoint CK1 [CK2 ...] --umbilicus DS/umbilicus.json \
     --z 10000 11000 --mode relabel --tol 0.3 --out OUTDIR
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_checkpoint_pcls import build_strips, load_fitted_transform  # noqa: E402
from satisfaction_metrics import _build_strip_spiral_context  # noqa: E402  (villa)
from eval_checkpoint_pcls import flat_bundle  # noqa: E402


DEV = torch.device(os.environ.get('FIT_SPIRAL_DEVICE', 'cpu'))


def fitted_windings(strips, ck, umb):
    _, _, tr, dr = load_fitted_transform(ck, umb, DEV)
    out = []
    with torch.no_grad():
        B = 20000
        for s in range(0, len(strips), B):
            part = strips[s:s + B]
            bundle = flat_bundle(part, DEV)
            ctx, lengths_cpu, _ = _build_strip_spiral_context(tr, dr, bundle, len(part))
            w = (ctx['unwrapped_shifted'] / dr).cpu().numpy()
            out.extend(np.split(w, np.cumsum(lengths_cpu.numpy())[:-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--auto', required=True)
    ap.add_argument('--checkpoint', nargs='+', required=True)
    ap.add_argument('--umbilicus', required=True)
    ap.add_argument('--z', nargs=2, type=float, required=True)
    ap.add_argument('--mode', choices=['relabel', 'filter', 'relabel_rel'], default='relabel')
    ap.add_argument('--tol', type=float, default=0.3)
    ap.add_argument('--drop-names', default=None)
    ap.add_argument('--gate', default=None)
    ap.add_argument('--gate-quantile', type=float, default=0.8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    src = json.load(open(a.auto))
    cols = src['collections']
    drop = set()
    if a.drop_names:
        d = json.load(open(a.drop_names))
        drop = set(r['name'] for r in d['cross_patch']) if isinstance(d, dict) else set(d)
    keep_ids = [cid for cid, c in cols.items() if c.get('name') not in drop]
    sub = {'vc_pointcollections_json_version': src['vc_pointcollections_json_version'],
           'collections': {cid: cols[cid] for cid in keep_ids}}
    tmp = Path(a.out) / '_input.json'
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(sub, open(tmp, 'w'))
    strips, skipped = build_strips([tmp], ['auto'], a.z[0], a.z[1], 0.0)
    os.remove(tmp)
    print(f'{len(cols)} chains, {len(drop & set(c.get("name") for c in cols.values()))} dropped by name, '
          f'{len(strips)} in band, {len(skipped)} skipped', flush=True)
    F = [fitted_windings(strips, ck, Path(a.umbilicus)) for ck in a.checkpoint]

    gate_ok = None
    if a.gate:
        from loop_errmap_eval import Grid  # noqa: F401  (grid geometry stored in the cache)
        G = np.load(a.gate)
        sc = G['comb']; thr = np.nanquantile(sc[G['occ']], a.gate_quantile)
        lo, cell, shape = G['lo'], G['cellsize'], sc.shape

        def gate_ok(zyx):
            i = np.floor((zyx - lo) / cell).astype(int)
            for dd in range(3):
                i[:, dd] = np.clip(i[:, dd], 0, shape[dd] - 1)
            v = sc[tuple(i.T)]
            return ~(v > thr)          # nan (unknown) counts as trusted

    st = collections.Counter()
    out_cols, nid = {}, 1
    for s, *fs in zip(strips, *F):
        c = cols[str(s['id'])] if str(s['id']) in cols else cols[s['id']]
        pids = [int(p) for p in s['point_ids']]
        claim = np.asarray(s['windings'], float)
        dclaim = np.diff(claim)
        fs = np.stack([np.diff(f) for f in fs])              # (n_arbiters, n_steps)
        k = np.round(np.median(fs, 0))
        sup = np.all(np.abs(fs - k) < a.tol, 0)
        is_rel = s['kind'] == 'relative'
        if a.mode == 'filter' or (a.mode == 'relabel_rel' and not is_rel):
            new = np.where(sup & (k == dclaim), dclaim, np.nan)
        else:
            new = np.where(sup, k, np.nan)
        if gate_ok is not None:
            z = np.asarray(s['zyxs'])
            trusted = gate_ok(0.5 * (z[1:] + z[:-1]))
            new = np.where(trusted, new, dclaim)
            st['gated_steps'] += int((~trusted).sum())
        kind = 'rel' if is_rel else 'same'
        st[f'{kind}_steps'] += len(dclaim)
        st[f'{kind}_kept_same_claim'] += int(np.sum(new == dclaim))
        st[f'{kind}_changed'] += int(np.sum(np.isfinite(new) & (new != dclaim)))
        st[f'{kind}_cut'] += int(np.sum(~np.isfinite(new)))
        for dv in (new[np.isfinite(new) & (new != dclaim)] - dclaim[np.isfinite(new) & (new != dclaim)]):
            st[f'{kind}_change_{int(dv):+d}'] += 1
        # cut into pieces
        pieces, cur = [], [0]
        for i, d in enumerate(new):
            if np.isfinite(d):
                cur.append(i + 1)
            else:
                pieces.append(cur); cur = [i + 1]
        pieces.append(cur)
        for pi, piece in enumerate(pieces):
            if len(piece) < 2:
                continue
            steps = [new[j - 1] for j in piece[1:]]
            wv = np.concatenate([[0.0], np.cumsum(steps)])
            all_same = np.all(np.asarray(steps) == 0)
            pts = {}
            for j, wj in zip(piece, wv):
                p = dict(c['points'][str(pids[j])])
                if all_same:
                    p.pop('wind_a', None)
                else:
                    p['wind_a'] = float(wj + 1.0)
                pts[str(len(pts) + 1)] = p
            nc = {kk: vv for kk, vv in c.items() if kk != 'points'}
            nc['name'] = f"{c.get('name')}_p{pi}"
            nc['points'] = pts
            out_cols[str(nid)] = nc; nid += 1
            st['pieces_' + ('same' if all_same else 'rel')] += 1
    # chains outside the band (no >= 2 points in range) pass through unchanged
    for r in skipped:
        out_cols[str(nid)] = cols[str(r['id'])]; nid += 1
    st['passed_through_out_of_band'] = len(skipped)
    json.dump({'vc_pointcollections_json_version': src['vc_pointcollections_json_version'], 'collections': out_cols},
              open(Path(a.out) / 'drawn_control_points.json', 'w'))
    stats = dict(st); stats.update(mode=a.mode, tol=a.tol, checkpoints=a.checkpoint, auto=a.auto, drop_names=a.drop_names,
                                    gate=a.gate, gate_quantile=a.gate_quantile)
    json.dump(stats, open(Path(a.out) / 'relabel_stats.json', 'w'), indent=1)
    for kind in ('rel', 'same'):
        n = max(1, st[f'{kind}_steps'])
        print(f'{kind}: {n} steps; kept {st[f"{kind}_kept_same_claim"] / n:.3f}, changed {st[f"{kind}_changed"] / n:.3f}, '
              f'cut {st[f"{kind}_cut"] / n:.3f}; ' + ', '.join(f'{k_}: {v}' for k_, v in sorted(st.items()) if k_.startswith(kind + '_change_')))
    print('pieces:', st['pieces_same'], 'same,', st['pieces_rel'], 'relative; written', len(out_cols), flush=True)


if __name__ == '__main__':
    main()
