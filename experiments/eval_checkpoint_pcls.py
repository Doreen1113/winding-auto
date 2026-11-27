#!/usr/bin/env python
"""Score point-collection JSONs against a fitted spiral checkpoint.

Given a `checkpoint_fitted.ckpt` written by villa/spiral-fitting and any number
of vc_pointcollections_json_version "1" files (same-winding or relative-winding
collections, points `p = [x, y, z]` in the fit frame, larger `wind_a` = further
outward), this tool rebuilds the fitted scan->spiral transform from the
checkpoint and evaluates, without retraining:

  * the fitted continuous winding of every point (`shifted_r / dr`, theta
    unwrapped along the id-sorted chain exactly as the fitter's unattached-strip
    code does);
  * relative collections: predicted vs annotated winding difference for
    consecutive point pairs (fraction within 0.5 / 0.25 windings, MAE, error
    histogram);
  * same-winding collections: fraction of consecutive pairs within 0.5 winding,
    per-collection spread (max - min winding) and fraction with spread < 0.5;
  * the fitter's own "satisfied" criterion per point and per collection
    (|shifted - target| <= 0.45 * dr and scan-space distance to the target
    surface <= 6 voxels), computed by satisfaction_metrics.
    get_unattached_pcl_satisfied_counts itself.

Point selection mirrors fit_spiral.py: per collection, keep the longest
contiguous id-sorted run inside the z range, then thin the chain so consecutive
points are >= `pcl_unattached_pcl_min_point_spacing` voxels apart (the value
stored in the checkpoint config; override with --min-point-spacing, 0 keeps
every point). Collections left with < 2 points are dropped.

Satisfaction counts reproduce the fitter's satisfaction_metrics_*.json to
within about 1% of points: many points sit a fraction of a voxel from the
6-voxel distance band, and the transform's numerics differ slightly between
devices and kernels (CPU here vs the fit's GPU run). Per-collection records
carry the JSON collection id and name; the fitter's satisfied_*.json renumbers
collections across files, so match by (source_file, name).

Usage (from anywhere, with the spiral-fitting virtualenv):

  PYTHONPATH=/path/to/villa/spiral-fitting FIT_SPIRAL_DEVICE=cpu \
    python eval_checkpoint_pcls.py --checkpoint CKPT --dataset DATASET_DIR \
      --pcl same_windings.json --pcl relative_windings.json \
      [--kind same|relative|auto ...] [--z-range LO HI] --out metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# villa/spiral-fitting modules (PYTHONPATH must point at that directory).
from checkpoint_io import load_checkpoint_cpu
from flatten_spiral_checkpoint import _build_model, _checkpoint_config
from point_collection import load_point_collection, normalise_pcl_winding_annotations
from satisfaction_metrics import (
    _build_strip_spiral_context,
    get_unattached_pcl_satisfied_counts,
    metrics_config,
)
from spiral_helpers import _decimate_ordered_points_min_spacing

KINDS = ('same', 'relative', 'auto')
HIST_EDGES = [-np.inf, -2.0, -1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5, 2.0, np.inf]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_fitted_transform(checkpoint_path, umbilicus_path, device):
    """Rebuild the scan->spiral transform and dr_per_winding from a checkpoint."""
    checkpoint = load_checkpoint_cpu(str(checkpoint_path))
    config = _checkpoint_config(checkpoint)
    model = _build_model(checkpoint, config, Path(umbilicus_path), device)
    transform = model.get_slice_to_spiral_transform()
    dr_per_winding = model.get_dr_per_winding().detach()
    return checkpoint, config, transform, dr_per_winding


def infer_kind(collection):
    """A collection with any finite wind_a is relative; otherwise same-winding."""
    for point in collection['points'].values():
        if np.isfinite(point['winding_annotation']):
            return 'relative'
    return 'same'


def select_points(collection, z_lo, z_hi, min_point_spacing):
    """Id-sorted (zyx, winding, point_id) arrays after the fitter's z filter and
    chain thinning. Returns None when fewer than 2 points survive."""
    items = sorted(collection['points'].items(), key=lambda kv: int(kv[0]))
    if len(items) < 2:
        return None
    zyxs_all = np.array(
        [[p['p'][2], p['p'][1], p['p'][0]] for _, p in items], dtype=np.float32)
    in_range = (zyxs_all[:, 0] >= z_lo) & (zyxs_all[:, 0] < z_hi)

    # Longest contiguous in-range run, as in fit_spiral._derive_point_inputs.
    best_start, best_end, run_start = 0, 0, 0
    for i, ok in enumerate(in_range):
        if ok:
            if i + 1 - run_start > best_end - best_start:
                best_start, best_end = run_start, i + 1
        else:
            run_start = i + 1
    kept = items[best_start:best_end]
    if len(kept) < 2:
        return None

    zyxs = zyxs_all[best_start:best_end]
    windings = np.array([p['winding_annotation'] for _, p in kept], dtype=np.float32)
    point_ids = np.array([int(pid) for pid, _ in kept], dtype=np.int64)
    zyxs, keep = _decimate_ordered_points_min_spacing(
        zyxs, min_point_spacing, return_indices=True, force_keep={len(zyxs) - 1})
    return {
        'zyxs': zyxs,
        'windings': windings[keep],
        'point_ids': point_ids[keep],
        'num_points_total': len(items),
        'num_points_in_range': int(in_range.sum()),
        'num_points_contiguous': len(kept),
    }


def build_strips(pcl_files, kinds, z_lo, z_hi, min_point_spacing):
    """Load every file, classify and filter collections into fitter-style strips."""
    strips, skipped = [], []
    for path, kind in zip(pcl_files, kinds):
        collections = load_point_collection(str(path))
        if collections is None:
            raise SystemExit(f'could not load point collections from {path}')
        inferred = {cid: infer_kind(c) for cid, c in collections.items()}
        # Same-winding collections get winding 0 everywhere; relative ones with
        # missing annotations lose the unannotated points (fitter behaviour).
        normalise_pcl_winding_annotations(collections)
        for cid in sorted(collections):
            collection = collections[cid]
            this_kind = inferred[cid] if kind == 'auto' else kind
            if this_kind == 'same':
                for point in collection['points'].values():
                    point['winding_annotation'] = 0.0
            selected = select_points(collection, z_lo, z_hi, min_point_spacing)
            record = {
                'id': int(cid),
                'name': collection.get('name'),
                'source_file': str(path),
                'kind': this_kind,
            }
            if selected is None:
                record['num_points_total'] = len(collection['points'])
                skipped.append(record)
                continue
            record.update(selected)
            strips.append(record)
    return strips, skipped


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------

def flat_bundle(strips, device):
    """Concatenate strips into the flat tensor bundle the fitter's satisfaction
    code consumes (same layout as fit_spiral._build_strip_flat_bundle, without
    radial offsets)."""
    lengths = np.array([len(s['zyxs']) for s in strips], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    total = int(starts[-1])
    if total == 0:
        return None
    zyxs = np.concatenate([s['zyxs'] for s in strips]).astype(np.float32)
    windings = np.concatenate([s['windings'] for s in strips]).astype(np.float32)
    strip_id = np.repeat(np.arange(len(strips), dtype=np.int64), lengths)
    return {
        'zyxs': torch.from_numpy(zyxs).to(device),
        'windings': torch.from_numpy(windings).to(device),
        'radial_offsets': torch.zeros(total, dtype=torch.float32, device=device),
        'has_radial_offsets': False,
        'strip_id': torch.from_numpy(strip_id).to(device),
        'starts': torch.from_numpy(starts).to(device),
        'starts_cpu': torch.from_numpy(starts),
        'lengths': torch.from_numpy(lengths).to(device),
        'lengths_cpu': torch.from_numpy(lengths),
        'num_strips': len(strips),
        'total': total,
    }


def histogram(errors):
    counts, _ = np.histogram(errors, bins=HIST_EDGES)
    labels = []
    for lo, hi in zip(HIST_EDGES[:-1], HIST_EDGES[1:]):
        lo_s = '-inf' if np.isinf(lo) else f'{lo:g}'
        hi_s = 'inf' if np.isinf(hi) else f'{hi:g}'
        labels.append(f'[{lo_s}, {hi_s})')
    return {label: int(n) for label, n in zip(labels, counts)}


@torch.no_grad()
def score_strips(strips, transform, dr_per_winding, device):
    """Attach fitted windings, pair statistics and the fitter's satisfaction
    flags to every strip; return the aggregate summary."""
    bundle = flat_bundle(strips, device)
    dr = float(dr_per_winding)

    # Fitted continuous winding, unwrapped along each chain (fitter definition).
    ctx, lengths_cpu, _ = _build_strip_spiral_context(
        transform, dr_per_winding, bundle, len(strips))
    winding_flat = (ctx['unwrapped_shifted'] / dr_per_winding).cpu().numpy()
    theta_flat = ctx['theta'].cpu().numpy()
    windings_per_strip = np.split(winding_flat, np.cumsum(lengths_cpu.numpy())[:-1])
    thetas_per_strip = np.split(theta_flat, np.cumsum(lengths_cpu.numpy())[:-1])

    # The fitter's own satisfied criterion (median-snapped target winding per
    # strip, radius band 0.45 dr, scan-space distance band 6 voxels).
    satisfied_counts, total_counts, per_point = get_unattached_pcl_satisfied_counts(
        transform, dr_per_winding, strips, lambda _strips, dev: bundle)

    rel_errors, same_pair_diffs, same_spreads = [], [], []
    rel_pairs_total = 0
    for i, strip in enumerate(strips):
        fitted = windings_per_strip[i]
        annotated = strip['windings']
        pred_diff = np.diff(fitted)
        strip['fitted_winding'] = [round(float(v), 4) for v in fitted]
        strip['theta'] = [round(float(v), 4) for v in thetas_per_strip[i]]
        strip['annotated_winding'] = [float(v) for v in annotated]
        strip['point_ids'] = [int(v) for v in strip['point_ids']]
        strip['satisfied_points'] = int(satisfied_counts[i])
        strip['total_points'] = int(total_counts[i])
        strip['satisfied'] = bool(satisfied_counts[i] == total_counts[i])
        strip['per_point_satisfied'] = [bool(v) for v in per_point[i].tolist()]
        spread = float(fitted.max() - fitted.min())
        strip['spread'] = round(spread, 4)
        if strip['kind'] == 'relative':
            ann_diff = np.diff(annotated)
            err = pred_diff - ann_diff
            rel_errors.append(err)
            rel_pairs_total += len(err)
            strip['pair_pred_diff'] = [round(float(v), 4) for v in pred_diff]
            strip['pair_annotated_diff'] = [float(v) for v in ann_diff]
            strip['pair_abs_error_mean'] = round(float(np.abs(err).mean()), 4)
            strip['pairs_within_0_5'] = int((np.abs(err) < 0.5).sum())
            strip['pairs_within_0_25'] = int((np.abs(err) < 0.25).sum())
        else:
            same_pair_diffs.append(pred_diff)
            same_spreads.append(spread)
            strip['pair_pred_diff'] = [round(float(v), 4) for v in pred_diff]
            strip['pairs_within_0_5'] = int((np.abs(pred_diff) < 0.5).sum())
        for key in ('zyxs', 'windings'):
            strip.pop(key)

    summary = {
        'dr_per_winding': dr,
        'num_collections': len(strips),
        'num_points': int(total_counts.sum()),
        'satisfied_points': int(satisfied_counts.sum()),
        'satisfied_points_fraction': float(satisfied_counts.sum() / max(1, total_counts.sum())),
        'satisfied_collections': int((satisfied_counts == total_counts).sum()),
        'satisfied_collections_fraction': float(
            (satisfied_counts == total_counts).sum() / max(1, len(strips))),
        'satisfaction_radius_tolerance_dr': metrics_config['satisfaction_radius_tolerance'],
        'satisfaction_distance_tolerance_voxels': metrics_config['satisfaction_distance_tolerance'],
    }
    for kind in ('relative', 'same'):
        members = [s for s in strips if s['kind'] == kind]
        if not members:
            continue
        sat = sum(s['satisfied_points'] for s in members)
        tot = sum(s['total_points'] for s in members)
        summary[kind] = {
            'num_collections': len(members),
            'num_points': tot,
            'satisfied_points': sat,
            'satisfied_points_fraction': sat / max(1, tot),
            'satisfied_collections': sum(s['satisfied'] for s in members),
            'satisfied_collections_fraction': sum(s['satisfied'] for s in members) / len(members),
        }
    if rel_errors:
        err = np.concatenate(rel_errors)
        summary['relative'].update({
            'num_pairs': int(len(err)),
            'pairs_within_0_5_fraction': float((np.abs(err) < 0.5).mean()),
            'pairs_within_0_25_fraction': float((np.abs(err) < 0.25).mean()),
            'pair_error_mae': float(np.abs(err).mean()),
            'pair_error_mean': float(err.mean()),
            'pair_error_median': float(np.median(err)),
            'pair_error_histogram': histogram(err),
        })
    if same_pair_diffs:
        diffs = np.concatenate(same_pair_diffs)
        spreads = np.asarray(same_spreads)
        summary['same'].update({
            'num_pairs': int(len(diffs)),
            'pairs_within_0_5_fraction': float((np.abs(diffs) < 0.5).mean()),
            'pair_diff_mae': float(np.abs(diffs).mean()),
            'spread_mean': float(spreads.mean()),
            'spread_median': float(np.median(spreads)),
            'collections_spread_below_0_5_fraction': float((spreads < 0.5).mean()),
            'collections_spread_below_0_25_fraction': float((spreads < 0.25).mean()),
            'spread_histogram': histogram(spreads),
        })
    return summary


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--dataset', required=True, type=Path,
                        help='dataset directory holding umbilicus.json')
    parser.add_argument('--pcl', action='append', required=True, type=Path,
                        help='point-collection JSON (repeatable)')
    parser.add_argument('--kind', action='append', choices=KINDS, default=None,
                        help='kind of the corresponding --pcl file (repeatable; '
                             'one value applies to all; default auto: a collection '
                             'with any wind_a is relative, otherwise same-winding)')
    parser.add_argument('--out', required=True, type=Path, help='metrics JSON to write')
    parser.add_argument('--z-range', nargs=2, type=float, metavar=('LO', 'HI'),
                        help='restrict to LO <= z < HI (default: checkpoint z range)')
    parser.add_argument('--min-point-spacing', type=float, default=None,
                        help='chain thinning spacing in voxels (default: the checkpoint '
                             'config value pcl_unattached_pcl_min_point_spacing; 0 = none)')
    parser.add_argument('--device', default=os.environ.get('FIT_SPIRAL_DEVICE', 'cpu'))
    args = parser.parse_args(argv)
    if args.kind is None:
        args.kind = ['auto'] * len(args.pcl)
    elif len(args.kind) == 1:
        args.kind = args.kind * len(args.pcl)
    elif len(args.kind) != len(args.pcl):
        parser.error('--kind must be given once or once per --pcl')
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    torch.set_grad_enabled(False)

    umbilicus = args.dataset / 'umbilicus.json'
    if not umbilicus.is_file():
        raise SystemExit(f'missing {umbilicus}')
    print(f'loading checkpoint {args.checkpoint}')
    checkpoint, config, transform, dr_per_winding = load_fitted_transform(
        args.checkpoint, umbilicus, device)
    ckpt_z_lo, ckpt_z_hi = int(checkpoint['z_begin']), int(checkpoint['z_end'])
    z_margin = float(config.get('patch_loss_z_margin', 0) or 0)
    z_lo, z_hi = ckpt_z_lo - z_margin, ckpt_z_hi + z_margin
    if args.z_range is not None:
        lo, hi = args.z_range
        if lo < ckpt_z_lo or hi > ckpt_z_hi:
            print(f'WARNING: --z-range [{lo}, {hi}) clipped to the checkpoint range '
                  f'[{ckpt_z_lo}, {ckpt_z_hi}); the transform is undefined outside it')
        z_lo, z_hi = max(lo, ckpt_z_lo), min(hi, ckpt_z_hi)
    spacing = args.min_point_spacing
    if spacing is None:
        spacing = float(config.get('pcl_unattached_pcl_min_point_spacing', 0.0) or 0.0)
    print(f'checkpoint z range [{ckpt_z_lo}, {ckpt_z_hi}); evaluating z in [{z_lo:g}, {z_hi:g}); '
          f'dr_per_winding = {float(dr_per_winding):.4f}; min point spacing = {spacing:g}')

    strips, skipped = build_strips(args.pcl, args.kind, z_lo, z_hi, spacing)
    if not strips:
        raise SystemExit('no collection has >= 2 points inside the z range')
    print(f'{len(strips)} collections with >= 2 points in range '
          f'({sum(len(s["zyxs"]) for s in strips)} points after thinning); '
          f'{len(skipped)} skipped')

    summary = score_strips(strips, transform, dr_per_winding, device)
    summary.update({
        'checkpoint': str(args.checkpoint),
        'dataset': str(args.dataset),
        'pcl_files': [str(p) for p in args.pcl],
        'z_range': [z_lo, z_hi],
        'min_point_spacing': spacing,
        'skipped_collections': len(skipped),
    })

    print(f'satisfied points: {summary["satisfied_points"]}/{summary["num_points"]} '
          f'({100 * summary["satisfied_points_fraction"]:.1f}%); '
          f'satisfied collections: {summary["satisfied_collections"]}/{summary["num_collections"]} '
          f'({100 * summary["satisfied_collections_fraction"]:.1f}%)')
    rel = summary.get('relative')
    if rel and 'num_pairs' in rel:
        print(f'relative: {rel["num_collections"]} collections, {rel["num_pairs"]} pairs; '
              f'|err|<0.5: {100 * rel["pairs_within_0_5_fraction"]:.1f}%, '
              f'|err|<0.25: {100 * rel["pairs_within_0_25_fraction"]:.1f}%, '
              f'MAE {rel["pair_error_mae"]:.3f}, mean {rel["pair_error_mean"]:+.3f}; '
              f'satisfied {rel["satisfied_points"]}/{rel["num_points"]} points, '
              f'{rel["satisfied_collections"]}/{rel["num_collections"]} collections')
        print('  error histogram: ' + ', '.join(
            f'{k}: {v}' for k, v in rel['pair_error_histogram'].items() if v))
    same = summary.get('same')
    if same and 'num_pairs' in same:
        print(f'same: {same["num_collections"]} collections, {same["num_pairs"]} pairs; '
              f'|diff|<0.5: {100 * same["pairs_within_0_5_fraction"]:.1f}%; '
              f'spread<0.5: {100 * same["collections_spread_below_0_5_fraction"]:.1f}% '
              f'(median spread {same["spread_median"]:.3f}); '
              f'satisfied {same["satisfied_points"]}/{same["num_points"]} points, '
              f'{same["satisfied_collections"]}/{same["num_collections"]} collections')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as fp:
        json.dump({'summary': summary, 'collections': strips, 'skipped': skipped},
                  fp, indent=1)
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
