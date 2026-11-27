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
    if '--readme-fig' in sys.argv:
        draw_readme(root, sys.argv[sys.argv.index('--readme-fig') + 1])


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
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.6), sharey=True)
    axes = axs.ravel()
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
            ax.text(i, top + 1.2, f'{m:+.1f}', ha='center', va='bottom', fontsize=9.5,
                    color=ink if hi else ink2, fontweight='bold' if hi else 'normal')
        means = [st.mean(d) for d in per.values() if d]
        ax.set_title(f'{title}\nmean {st.mean(means):+.1f} points, {sum(m >= 0 for m in means)} of {len(means)} bands ≥ 0',
                     fontsize=11, loc='left', color=ink if hi else ink2, fontweight='bold' if hi else 'normal')
        ax.axhline(0, color='#888888', lw=0.8, zorder=1)
        ax.set_xticks(range(len(BANDS)), [f'{b}*' if b in SCREEN else str(b) for b in BANDS], fontsize=9.5, color=ink2)
        ax.tick_params(axis='y', labelsize=9.5, colors=ink2, length=0)
        ax.tick_params(axis='x', length=0)
        ax.set_xlabel('band start z (1000 slices each)', fontsize=9.5, color=ink2)
        ax.grid(axis='y', color='#ececec', lw=0.6)
        ax.set_axisbelow(True)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_color('#cccccc')
        if hi:
            ax.set_facecolor('#f5f9ff')
    for a in (axes[0], axes[2]):
        a.set_ylabel('change in satisfied held-out\nhuman points (points)', fontsize=10, color=ink2)
    axes[0].set_ylim(-17, 42)
    fig.text(0.01, 0.008, 'Dots: the 4 seeds of a band (paired by seed); bar: band mean. * = band used to choose the DT start;\n'
             'the other four only confirmed it. Filter = keep only the points of each human chain that the fitter attaches to a patch.\n'
             'fit_spiral.py, 30,000 steps, official inputs with verified/graph patches; DT = patch and track distance-transform\n'
             'losses (official start: step 25,000).', fontsize=8.5, color=ink2)
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=2.5)
    fig.savefig(path, dpi=150)
    print('wrote', path)


def draw_readme(root, path):
    """One-panel before/after figure for the README: per band, no constraints, official human fit and
    the frozen fix, with an arrow from the official human fit to the fix."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ORANGE, BLUE, GRAY, INK, INK2, GRID, SURF = '#e0742f', '#2a78d6', '#8a8984', '#1b1b1a', '#55544f', '#e6e5e1', '#fcfcfb'
    mean = lambda band, arm: st.mean([get(root, band, arm, s) for s in range(1, 5)])
    fig, ax = plt.subplots(figsize=(8.2, 5.4), facecolor=SURF)
    ax.set_facecolor(SURF)
    for i, band in enumerate(BANDS):
        y = len(BANDS) - 1 - i
        none, hh, fix = mean(band, 'none_full'), mean(band, 'hh_full'), mean(band, 'hhatt_dt15k')
        ax.annotate('', xy=(fix, y), xytext=(hh, y), arrowprops=dict(arrowstyle='-|>', color='#9fb8d8', lw=2,
                    shrinkA=6, shrinkB=6, mutation_scale=14), zorder=2)
        ax.scatter([none], [y], s=90, facecolors=SURF, edgecolors=GRAY, linewidths=2, zorder=3)
        ax.scatter([hh], [y], s=90, color=ORANGE, edgecolors=SURF, linewidths=1.5, zorder=4)
        ax.scatter([fix], [y], s=110, color=BLUE, edgecolors=SURF, linewidths=1.5, zorder=5)
        ax.text(max(none, hh, fix) + 1.6, y, f'{fix - hh:+.1f}', va='center', fontsize=11, color=INK,
                fontweight='bold')
    ax.set_yticks(range(len(BANDS)), [f'z {b}' + ('*' if b in SCREEN else '') for b in BANDS][::-1],
                  fontsize=11, color=INK2)
    ax.set_xlim(40, 103)
    ax.set_xlabel('held-out human points the fit satisfies (%)', fontsize=11, color=INK2)
    ax.tick_params(axis='x', labelsize=10, colors=INK2, length=0)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('#cfcec9')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', ls='', ms=9, mfc=SURF, mec=GRAY, mew=2, label='no winding constraints'),
               Line2D([], [], marker='o', ls='', ms=9, color=ORANGE, label='human chains, official settings'),
               Line2D([], [], marker='o', ls='', ms=10, color=BLUE, label='human chains, with the fix')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=10,
              labelcolor=INK2, handletextpad=0.3, columnspacing=1.2)
    fig.suptitle('The fix improves fits with human winding annotations on all 7 bands', x=0.02, ha='left', fontsize=14,
                 color=INK, y=0.985)
    fig.text(0.02, 0.012, 'Bold number: gain of the fix over the official human fit (points). Fix = DT losses from step '
             '15,000 + patch-attached points only.\n* = band used to choose the setting. fit_spiral.py, 30,000 steps, '
             'official PHercParis4 inputs, mean of 4 seeds.', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.955))
    fig.savefig(path, dpi=170, facecolor=SURF)
    print('wrote', path)


if __name__ == '__main__':
    main()
