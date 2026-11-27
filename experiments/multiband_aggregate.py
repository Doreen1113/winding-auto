#!/usr/bin/env python
"""Sprint-2 multi-band summary.  Reads eval_<arm>_s<seed>_on_human_test.json under each band root.
    python sprint2_aggregate.py z9000=<root> z12000=<root> ... [--old z8000=<root> ...]
Bands after --old are listed but marked as old (development / earlier held-out runs).
Unknown arms are reported, never silently dropped."""
import glob, json, math, os, re, sys

ARMS = ['none', 'human_half', 'auto', 'auto_noxp', 'human_half_auto', 'human_half_auto_noxp']
M = [('sat', lambda s: s['satisfied_points_fraction'], 100),
     ('rel<0.5', lambda s: s['relative']['pairs_within_0_5_fraction'], 100),
     ('same<0.5', lambda s: s['same']['pairs_within_0_5_fraction'], 100)]
DIFFS = [('human_half_auto_noxp', 'human_half'), ('auto_noxp', 'none'),
         ('human_half_auto_noxp', 'none'), ('human_half_auto', 'human_half'), ('auto', 'none'), ('human_half', 'none'),
         ('auto_noxp', 'auto'), ('human_half_auto_noxp', 'human_half_auto')]


def load(roots):
    """roots: one directory or several separated by commas (earlier roots win on a duplicate arm/seed)."""
    runs, other = {}, set()
    paths = [p for root in roots.split(',') for p in sorted(glob.glob(os.path.join(root, 'eval_*_on_human_test.json')))]
    for p in paths:
        m = re.match(r'(.+)_s(\d+)$', os.path.basename(p)[5:-len('_on_human_test.json')])
        if not m:
            other.add(os.path.basename(p)); continue
        if m.group(1) not in ARMS:
            other.add(m.group(1)); continue
        runs.setdefault(m.group(1), {}).setdefault(int(m.group(2)), json.load(open(p))['summary'])
    return runs, other


def val(s, f):
    try:
        v = f(s)
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else v
    except (KeyError, TypeError):
        return None


def fmt(v, sc=100):
    v = [x for x in v if x is not None]
    if not v:
        return 'n/a'
    return f'{sc * sum(v) / len(v):.1f} ({sc * min(v):.1f}-{sc * max(v):.1f})'


def sign_p(npos, nneg):
    n = npos + nneg
    if n == 0:
        return float('nan')
    k = min(npos, nneg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


args = sys.argv[1:]
bands, old = [], set()
is_old = False
for a in args:
    if a == '--old':
        is_old = True; continue
    name, root = a.split('=', 1)
    bands.append((name, root))
    if is_old:
        old.add(name)
data = {}
for name, root in bands:
    data[name], other = load(root)
    if other:
        print(f'<!-- {name}: ignored non-sprint arms/files: {sorted(other)[:12]}{" ..." if len(other) > 12 else ""} -->')

for key, f, sc in M:
    print(f'### {key} (%), mean (min-max) over seeds; n = seeds\n')
    print('| band | ' + ' | '.join(ARMS) + ' |')
    print('|---' * (len(ARMS) + 1) + '|')
    for name, _ in bands:
        r = data[name]
        cells = [f'{fmt([val(s, f) for s in r[a].values()], sc)} n={len(r[a])}' if a in r else '-' for a in ARMS]
        print(f'| {name}{" (old)" if name in old else ""} | ' + ' | '.join(cells) + ' |')
    print()

print('### Paired differences of satisfied points (same seed), points\n')
f = M[0][1]
for a, b in DIFFS:
    print(f'**{a} - {b}**\n')
    print('| band | per seed | mean | +/- |')
    print('|---|---|---|---|')
    allp, bandm = {'new': [], 'all': []}, {'new': [], 'all': []}
    for name, _ in bands:
        r = data[name]
        if a not in r or b not in r:
            print(f'| {name} | missing | | |'); continue
        seeds = sorted(set(r[a]) & set(r[b]))
        d = [100 * (f(r[a][s]) - f(r[b][s])) for s in seeds]
        if not d:
            print(f'| {name} | no common seed | | |'); continue
        m = sum(d) / len(d)
        print(f'| {name}{" (old)" if name in old else ""} | ' + ', '.join(f's{s}:{x:+.1f}' for s, x in zip(seeds, d))
              + f' | {m:+.1f} | {sum(x > 0 for x in d)}/{sum(x < 0 for x in d)} |')
        for grp in (['all'] if name in old else ['all', 'new']):
            allp[grp] += d; bandm[grp].append(m)
    for grp in ('new', 'all'):
        if not allp[grp]:
            continue
        P, N = sum(x > 0 for x in allp[grp]), sum(x < 0 for x in allp[grp])
        bp, bn = sum(x > 0 for x in bandm[grp]), sum(x < 0 for x in bandm[grp])
        print(f'| pooled ({grp} bands) | {len(allp[grp])} pairs, mean {sum(allp[grp]) / len(allp[grp]):+.2f}; '
              f'pairs +/- {P}/{N} (sign test p={sign_p(P, N):.3f}) | band means: {", ".join(f"{x:+.1f}" for x in bandm[grp])}; '
              f'mean of band means {sum(bandm[grp]) / len(bandm[grp]):+.2f} | bands +/- {bp}/{bn} (p={sign_p(bp, bn):.3f}) |')
    print()
