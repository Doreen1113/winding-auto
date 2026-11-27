#!/usr/bin/env python
"""Summarise step-0 fits: eval_<arm>_<tag>_on_human_test.json files under one or more roots.

Prints, per arm, mean (min-max) over runs of the held-out metrics, and the paired (same tag)
differences human_half_autosep - human_half and auto_sep - none.
  python experiments/aggregate_step0.py <root> [<root> ...]
"""
import glob
import json
import os
import re
import sys

ARMS = ['none', 'auto_sep', 'human_half', 'human_half_autosep']
METRICS = [
    ('sat', 'satisfied points', lambda s: s['satisfied_points_fraction']),
    ('rel', 'relative pairs |err|<0.5', lambda s: s['relative']['pairs_within_0_5_fraction']),
    ('mae', 'relative MAE', lambda s: s['relative']['pair_error_mae']),
    ('same', 'same pairs |diff|<0.5', lambda s: s['same']['pairs_within_0_5_fraction']),
]


def fmt(vals, pct=True):
    k = 100 if pct else 1
    d = 1 if pct else 3
    m = sum(vals) / len(vals)
    return f'{k * m:.{d}f} ({k * min(vals):.{d}f}-{k * max(vals):.{d}f})'


for root in sys.argv[1:]:
    runs = {}
    for path in glob.glob(os.path.join(root, 'eval_*_on_human_test.json')):
        name = os.path.basename(path)[len('eval_'):-len('_on_human_test.json')]
        m = re.match(r'(.+)_(s\d+\w*)$', name)
        if not m or m.group(1) not in ARMS:
            continue
        runs.setdefault(m.group(1), {})[m.group(2)] = json.load(open(path))['summary']
    print(f'## {root}')
    print('| arm | n | ' + ' | '.join(label for _, label, _ in METRICS) + ' |')
    print('|---' * (len(METRICS) + 2) + '|')
    for arm in ARMS:
        if arm not in runs:
            continue
        cells = [fmt([f(s) for s in runs[arm].values()], key != 'mae') for key, _, f in METRICS]
        print(f'| {arm} | {len(runs[arm])} | ' + ' | '.join(cells) + ' |')
    for a, b in (('human_half_autosep', 'human_half'), ('auto_sep', 'none')):
        if a not in runs or b not in runs:
            continue
        tags = sorted(set(runs[a]) & set(runs[b]))
        if not tags:
            continue
        parts = []
        for key, label, f in METRICS:
            diffs = [f(runs[a][t]) - f(runs[b][t]) for t in tags]
            k = 1 if key == 'mae' else 100
            parts.append(f'{label}: ' + ', '.join(f'{k * d:+.{3 if key == "mae" else 1}f}' for d in diffs))
        print(f'paired {a} - {b} over {tags}: ' + '; '.join(parts))
    print()
