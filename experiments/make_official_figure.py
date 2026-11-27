"""Figure for RESULTS section 4.3: held-out satisfied points per arm, official inputs with and without patches.
    python experiments/make_official_figure.py <root_with_patches> <root_without_patches> <out.png>
"""
import glob, json, os, re, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARMS = [('none', 'no winding constraints', '#9a9a95'), ('auto_sep', 'automatic only', '#2a6fdb'),
        ('human_half', 'human (train half)', '#e8743b'),
        ('human_half_autosep', 'human + automatic\n(separate file)', '#1baa7a')]


def satisfied(root):
    out = {}
    for p in glob.glob(os.path.join(root, 'eval_*_on_human_test.json')):
        m = re.match(r'(.+)_(s\d+)$', os.path.basename(p)[5:-19])
        if not m:
            continue
        out.setdefault(m.group(1), []).append(SAT(json.load(open(p))['summary']))
    return out


SAT = lambda s: s['satisfied_points_fraction']

panels = [(sys.argv[1], 'with verified/graph patches (seeds 1-2)'), (sys.argv[2], 'without patches (seeds 1-4)')]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), sharey=True)
fig.patch.set_facecolor('#fcfcfa')
for ax, (root, title) in zip(axes, panels):
    data = satisfied(root)
    ax.set_facecolor('#fcfcfa')
    for i, (arm, label, c) in enumerate(ARMS):
        v = [100 * x for x in data.get(arm, [])]
        if not v:
            continue
        y = len(ARMS) - 1 - i
        m = sum(v) / len(v)
        ax.plot([min(v), max(v)], [y, y], color=c, alpha=0.45, lw=5, solid_capstyle='butt')
        ax.plot(m, y, 'o', color=c, ms=9)
        ax.text(max(v) + 0.8, y, f'{m:.1f}%', va='center', fontsize=11)
    ax.set_yticks(range(len(ARMS)))
    ax.set_yticklabels([a[1] for a in ARMS][::-1], fontsize=11, color='#444')
    ax.set_title(title, loc='left', fontsize=12)
    ax.set_xlim(30, 80)
    ax.grid(axis='x', color='#ddd')
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel('held-out human points satisfied (fitter criterion)')
fig.suptitle('Held-out band z 8000-9000, official fit_spiral inputs (tracks + crossing graph, normals, winding_inference)',
             x=0.01, ha='left', fontsize=13)
fig.tight_layout()
fig.savefig(sys.argv[3], dpi=130)
print('wrote', sys.argv[3])
