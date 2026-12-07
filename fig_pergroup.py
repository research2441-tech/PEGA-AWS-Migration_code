import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'hatch.linewidth': 0.5})
PG = json.load(open('results/pergroup.json'))['pergroup']
groups = ['PROD', 'PILOT', 'LEGACY']; w = [0.80, 0.12, 0.08]
kinds = [('A5', 'Frozen dates (A5)', '#E6E6E6', '////'), ('A4', 'Production tables (A4)', '#A0A0A0', ''),
         ('T2', 'Static flatten', '#404040', '\\\\\\\\'), ('RPC', 'RPC', '#000000', '')]
fig, ax = plt.subplots(figsize=(3.45, 2.1))
x = np.arange(3); bw = 0.2
for j, (k, lab, col, h) in enumerate(kinds):
    vals = [100.0] * 3 if k == 'RPC' else [100 * PG[k][g] for g in groups]
    ax.bar(x + (j - 1.5) * bw, vals, bw, color=col, edgecolor='black', lw=0.5, hatch=h, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f'{g}\n(weight {wt:.2f})' for g, wt in zip(groups, w)], fontsize=6.8)
ax.set_ylabel('Invocation fidelity (%)'); ax.set_ylim(0, 128); ax.set_yticks([0, 25, 50, 75, 100])
ax.grid(axis='y', lw=0.3, color='#BBBBBB'); ax.set_axisbelow(True)
ax.legend(ncol=2, loc='upper center', fontsize=6.2, bbox_to_anchor=(0.5, 1.02), columnspacing=1.0, handlelength=1.5)
fig.subplots_adjust(left=0.14, right=0.98, top=0.97, bottom=0.2)
fig.savefig('figures/fig2b_pergroup.png', dpi=400)
print('ok')
