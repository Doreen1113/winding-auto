"""Per-band paired differences of satisfied held-out human points (same seed), from the summary
written by experiments/multiband_aggregate.py.
    python experiments/make_multiband_figure.py <summary_sprint2.md> <out.png>"""
import re, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
PANELS = [('human_half_auto_noxp - human_half', 'Human chains + automatic (noxp)\nminus human chains alone'),
          ('auto_noxp - none', 'Automatic (noxp) alone\nminus no winding constraints')]
ORDER = ['z7000', 'z8000 (old)', 'z9000', 'z10000 (old)', 'z12000', 'z15000']
LABEL = {'z7000': '7000', 'z8000 (old)': '8000\n(1st held-out)', 'z9000': '9000',
         'z10000 (old)': '10000\n(dev)', 'z12000': '12000', 'z15000': '15000'}
text = open(src).read()
data = {}
for key, _ in PANELS:
    block = text.split(f'**{key}**', 1)[1].split('**', 1)[0]
    data[key] = {}
    for band in ORDER:
        m = re.search(r'^\| ' + re.escape(band) + r' \| ([^|]+) \|', block, re.M)
        data[key][band] = [float(v) for v in re.findall(r's\d+:([+-]?\d+\.\d+)', m.group(1))]

INK, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
MEAN, SEED = '#2a78d6', '#86b6ef'
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, facecolor=SURF)
for ax, (key, title) in zip(axes, PANELS):
    ax.set_facecolor(SURF)
    ax.axhline(0, color=MUTED, lw=1)
    for i, band in enumerate(ORDER):
        v = data[key][band]
        ax.scatter([i + (j - 1.5) * 0.08 for j in range(len(v))], v, s=28, color=SEED, zorder=2,
                   edgecolor=SURF, linewidth=1)
        mu = sum(v) / len(v)
        ax.hlines(mu, i - 0.28, i + 0.28, color=MEAN, lw=2.5, zorder=3)
        ax.annotate(f'{mu:+.1f}', (i + 0.3, mu), va='center', fontsize=9, color=INK)
    allm = [sum(v) / len(v) for v in data[key].values()]
    pos = sum(m > 0 for m in allm)
    ax.set_title(f'{title}\nmean of band means {sum(allm)/len(allm):+.1f} pts, {pos}/{len(allm)} bands positive',
                 fontsize=10, color=INK, loc='left')
    ax.set_xticks(range(len(ORDER)), [LABEL[b] for b in ORDER], fontsize=9, color=MUTED)
    ax.tick_params(axis='y', colors=MUTED, labelsize=9)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel('band start z (1000 slices each)', fontsize=9, color=MUTED)
axes[0].set_ylabel('change in satisfied held-out\nhuman points (points)', fontsize=9, color=MUTED)
fig.text(0.01, 0.01, 'dots: seeds 1-4 (paired by seed); bar: band mean. Official fit inputs with verified/graph patches.',
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out, dpi=150, facecolor=SURF)
print('wrote', out)
