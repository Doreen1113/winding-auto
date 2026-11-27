#!/usr/bin/env python
"""Paired-seed table for the frozen sprint-2 methods on the new bands (see sprint2_loop/FROZEN.txt).
  python experiments/loop_band_table.py 7000 9000 12000 15000
Baselines from sprint2_bands/z<z>/, my arms from sprint2_loop/z<z>/; satisfied test points (%)."""
import json
import os
import sys

import numpy as np

B = os.path.join(os.environ.get('WA_FITS', 'fits'), 'sprint2_bands')
L = os.path.join(os.environ.get('WA_FITS', 'fits'), 'sprint2_loop')
ARMS = [('none', B), ('human_half', B), ('human_half_auto', B), ('human_half_auto_noxp', B), ('auto', B), ('auto_noxp', B),
        ('human_half_emnx', L), ('auto_emrw1', L), ('auto_rw1', L)]
PAIRS = [('human_half_emnx', 'human_half'), ('human_half_emnx', 'human_half_auto_noxp'), ('human_half_emnx', 'human_half_auto'),
         ('auto_emrw1', 'none'), ('auto_emrw1', 'auto'), ('auto_rw1', 'none'), ('auto_emrw1', 'auto_rw1')]


def sat(root, z, arm, s):
    p = f'{root}/z{z}/eval_{arm}_s{s}_on_human_test.json'
    if not os.path.exists(p):
        return np.nan
    return 100 * json.load(open(p))['summary']['satisfied_points_fraction']


out = {}
for z in sys.argv[1:]:
    V = {a: np.array([sat(r, z, a if a != 'auto_rw1' else 'auto', s) if a != 'auto_rw1' else
                      sat(r, z, 'auto_rw1', s) for s in (1, 2, 3, 4)]) for a, r in ARMS}
    out[z] = {a: v.tolist() for a, v in V.items()}
    print(f'## z{z}')
    for a, _ in ARMS:
        v = V[a]
        print(f'  {a:22s} mean {np.nanmean(v) if np.isfinite(v).any() else float("nan"):5.1f}  seeds ' + ' '.join(f'{x:5.1f}' for x in v))
    for a, b in PAIRS:
        d = V[a] - V[b]
        if np.isfinite(d).any():
            print(f'  {a} - {b}: mean {np.nanmean(d):+.1f}  per seed ' + ' '.join(f'{x:+.1f}' for x in d))
json.dump(out, open(f'{L}/new_bands_table.json', 'w'), indent=1)
