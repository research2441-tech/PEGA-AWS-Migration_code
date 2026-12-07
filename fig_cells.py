import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False})
R = json.load(open('results/resolution.json'))
S = json.load(open('results/certify_stress.json'))
sets = [('Base corpus', sum([r['cells'] for r in R if r['regime'] == 'base'], []), '-', '#000000'),
        ('Deep regime', sum([r['cells'] for r in R if r['regime'] == 'deep'], []), '--', '#555555'),
        ('Stress regime', sum([c['ncells'] for c in S], []), ':', '#000000')]
fig, ax = plt.subplots(figsize=(3.45, 2.45))
for lab, v, ls, col in sets:
    v = np.sort(np.array(v)); y = np.arange(1, len(v) + 1) / len(v)
    ax.step(v, y, where='post', ls=ls, color=col, lw=1.1, label=f'{lab} ({len(v):,} tables)')
for b in (64, 256):
    ax.axvline(b, color='#999999', lw=0.6)
    ax.text(b * 1.08, 0.45, f'B={b}', fontsize=6.2, color='#555555')
ax.set_xscale('log'); ax.set_xlabel('Cells in the partition of a dispatch table'); ax.set_ylabel('Cumulative share of tables')
ax.set_ylim(0, 1.02); ax.grid(lw=0.3, color='#CCCCCC')
ax.legend(loc='lower center', fontsize=6.2, bbox_to_anchor=(0.5, 1.01), ncol=1, handlelength=2.5)
fig.subplots_adjust(left=0.14, right=0.97, top=0.78, bottom=0.17)
fig.savefig('figures/fig_cells.png', dpi=400)
for lab, v, _, _ in sets:
    v = np.array(v); print(lab, np.median(v), np.mean(v <= 64), np.mean(v <= 256))
