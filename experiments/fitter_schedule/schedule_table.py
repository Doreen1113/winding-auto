"""Seven-band table and figure for the official 30,000-step schedule study (RESULTS.md section 4.3).

Reads eval_<arm>_s<seed>_on_human_test.json written by fit_local.sh under <root>/z<band>/ and prints
per-band means and seed-paired differences; with --fig, also draws the paired-difference figure.
    python schedule_table.py <root> [--fig out.png]
"""
import json, os, sys, statistics as st

BANDS = [7000, 8000, 9000, 10000, 12000, 14000, 15000]
ARMS = {
    'none_full': 'no constraints, official schedule (DT from step 25000)',
    'none_dt15k': 'no constraints, DT from step 15000',
    'hh_full': 'half of the human chains, official schedule',
    'hh_dt15k': 'half of the human chains, DT from step 15000',
    'hh_att_full': 'human chains reduced to patch-attached points, official schedule',
    'hhatt_dt15k': 'human chains reduced to patch-attached points, DT from step 15000',
}
PAIRS = [('hhatt_dt15k', 'hh_full'), ('hhatt_dt15k', 'none_full'), ('hhatt_dt15k', 'hh_att_full'),
         ('hh_dt15k', 'hh_full'), ('none_dt15k', 'none_full'), ('hh_full', 'none_full'),
         ('hhatt_dt15k', 'hh_dt15k'), ('hh_att_full', 'hh_full'), ('hhan_noxp_full', 'hh_full')]


def get(root, band, arm, seed):
    p = f'{root}/z{band}/eval_{arm}_s{seed}_on_human_test.json'
    if not os.path.exists(p):
        return None
    return 100 * json.load(open(p))['summary']['satisfied_points_fraction']


def paired(root, a, b, band):
    return [get(root, band, a, s) - get(root, band, b, s) for s in range(1, 5)
            if get(root, band, a, s) is not None and get(root, band, b, s) is not None]


def main():
    root = sys.argv[1]
    print('| band | ' + ' | '.join(ARMS) + ' |')
    print('|---' * (len(ARMS) + 1) + '|')
    for band in BANDS:
        cells = []
        for arm in ARMS:
            v = [x for x in (get(root, band, arm, s) for s in range(1, 5)) if x is not None]
            cells.append(f'{st.mean(v):.1f} (n={len(v)})' if v else '-')
        print(f'| {band} | ' + ' | '.join(cells) + ' |')
    print()
    out = {}
    for a, b in PAIRS:
        per = {band: paired(root, a, b, band) for band in BANDS}
        means = [st.mean(d) for d in per.values() if d]
        seeds = [x for d in per.values() for x in d]
        out[f'{a} - {b}'] = per
        print(f'{a} - {b}: ' + '  '.join(f'{band}: {st.mean(d):+.1f}' for band, d in per.items() if d)
              + f'  | bands >= 0: {sum(m >= 0 for m in means)}/{len(means)}, mean of band means {st.mean(means):+.1f},'
              f' seed pairs >= 0: {sum(x >= 0 for x in seeds)}/{len(seeds)}')
    if '--fig' in sys.argv:
        draw(out, sys.argv[sys.argv.index('--fig') + 1])


SCREEN = {7000, 9000, 15000}  # bands used to choose the DT start (section 4.3)


def draw(out, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, blue_light, gray, gray_light, ink, ink2 = '#1f6fd1', '#8db8ee', '#6b6b6b', '#c4c4c4', '#222222', '#555555'
    panels = [  # (key, title, highlighted)
        ('hh_full - none_full', 'A. The problem (official schedule)\nhuman chains minus no constraints', False),
        ('hhatt_dt15k - hh_full', 'B. The fix (frozen, then confirmed)\nfilter + DT from 15,000 minus official human fit', True),
        ('hhatt_dt15k - none_full', 'C. Fixed human fit\nminus official no-constraint fit', False),
        ('none_dt15k - none_full', 'D. DT from 15,000 without constraints\nminus official no-constraint fit', False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
    for ax, (key, title, hi) in zip(axes, panels):
        per = out[key]
        c_bar, c_dot = (blue, blue_light) if hi else (gray, gray_light)
        for i, band in enumerate(BANDS):
            d = per[band]
            if not d:
                continue
            ax.scatter([i + (j - 1.5) * 0.09 for j in range(len(d))], d, s=16, color=c_dot, zorder=3, linewidths=0)
            m = st.mean(d)
            ax.plot([i - 0.28, i + 0.28], [m, m], color=c_bar, lw=2.5, solid_capstyle='round', zorder=4)
            top = max(d + [m])
            ax.text(i, top + 1.2, f'{m:+.1f}', ha='center', va='bottom', fontsize=8,
                    color=ink if hi else ink2, fontweight='bold' if hi else 'normal')
        means = [st.mean(d) for d in per.values() if d]
        ax.set_title(f'{title}\nmean {st.mean(means):+.1f} points, {sum(m >= 0 for m in means)} of {len(means)} bands ≥ 0',
                     fontsize=9.5, loc='left', color=ink if hi else ink2, fontweight='bold' if hi else 'normal')
        ax.axhline(0, color='#888888', lw=0.8, zorder=1)
        ax.set_xticks(range(len(BANDS)), [f'{b}*' if b in SCREEN else str(b) for b in BANDS], fontsize=8, color=ink2)
        ax.tick_params(axis='y', labelsize=8, colors=ink2, length=0)
        ax.tick_params(axis='x', length=0)
        ax.set_xlabel('band start z (1000 slices each)', fontsize=8, color=ink2)
        ax.grid(axis='y', color='#ececec', lw=0.6)
        ax.set_axisbelow(True)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_color('#cccccc')
        if hi:
            ax.set_facecolor('#f5f9ff')
    axes[0].set_ylabel('change in satisfied held-out\nhuman points (points)', fontsize=9, color=ink2)
    axes[0].set_ylim(-17, 42)
    fig.text(0.01, 0.01, 'Dots: the 4 seeds of a band (paired by seed); bar: band mean. * = band used to choose the DT start; '
             'the other four only confirmed it. Filter = keep only the points of each human chain that the fitter '
             'attaches to a patch.\nfit_spiral.py, 30,000 steps, official inputs with verified/graph patches; '
             'DT = patch and track distance-transform losses (official start: step 25,000).', fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    print('wrote', path)


if __name__ == '__main__':
    main()
