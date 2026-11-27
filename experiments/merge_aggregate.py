#!/usr/bin/env python
"""Summarise fits under a root: every eval_<arm>[_<variant>]_s<seed>_on_human_test.json, grouped by
everything before the seed tag.  Prints mean (min-max) per arm and per-seed satisfied points.
  python experiments/merge_aggregate.py <root>"""
import glob
import json
import os
import re
import sys

M = [('sat', lambda s: s['satisfied_points_fraction']),
     ('rel<0.5', lambda s: s['relative']['pairs_within_0_5_fraction']),
     ('relMAE', lambda s: s['relative']['pair_error_mae']),
     ('same<0.5', lambda s: s['same']['pairs_within_0_5_fraction'])]
for root in sys.argv[1:]:
    runs = {}
    for p in glob.glob(os.path.join(root, 'eval_*_on_human_test.json')):
        name = os.path.basename(p)[5:-len('_on_human_test.json')]
        m = re.match(r'(.+)_s(\d+)$', name)
        if not m:
            continue
        runs.setdefault(m.group(1), {})[int(m.group(2))] = json.load(open(p))['summary']
    print(f'## {root}')
    print('| arm | n | ' + ' | '.join(k for k, _ in M) + ' | sat per seed |')
    print('|---' * (len(M) + 3) + '|')
    for arm in sorted(runs):
        r = runs[arm]
        cells = []
        for k, f in M:
            v = [f(s) for s in r.values()]
            sc, d = (1, 3) if k == 'relMAE' else (100, 1)
            cells.append(f'{sc * sum(v) / len(v):.{d}f} ({sc * min(v):.{d}f}-{sc * max(v):.{d}f})')
        per = ', '.join(f's{s}:{100 * M[0][1](r[s]):.1f}' for s in sorted(r))
        print(f'| {arm} | {len(r)} | ' + ' | '.join(cells) + f' | {per} |')
    print()
