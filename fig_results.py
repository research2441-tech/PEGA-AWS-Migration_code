"""Result figures (grayscale, IEEE column/page widths)."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.linewidth': 0.7,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'hatch.linewidth': 0.5})
GRAYS = ['#000000', '#404040', '#707070', '#A0A0A0', '#C8C8C8', '#E6E6E6', '#FFFFFF']
HATCH = ['', '////', '', '\\\\\\\\', '', 'xxxx', '....', '']
which = sys.argv[1] if len(sys.argv) > 1 else 'all'


def fig_resolution():
    R = json.load(open('results/resolution.json'))
    groups = [('S', lambda r: r['tier'] == 'S'), ('M', lambda r: r['tier'] == 'M' and r['regime'] == 'base'),
              ('L', lambda r: r['tier'] == 'L'), ('M-deep', lambda r: r['regime'] == 'deep')]
    kinds = ['T0', 'T1', 'T2', 'RPC']
    names = ['Name-direct', 'OO-inherit', 'Static flatten', 'RPC (proposed)']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw=dict(wspace=0.28))
    for ai, (met, ylab) in enumerate([('fid', 'Invocation fidelity'), ('trace', 'Case-trace equivalence')]):
        ax = axs[ai]
        x = np.arange(len(groups))
        w = 0.19
        for j, (k, nm) in enumerate(zip(kinds, names)):
            vals = [[r[k][met] for r in R if f(r)] for _, f in groups]
            m = [np.mean(v) for v in vals]; s = [np.std(v) for v in vals]
            ax.bar(x + (j - 1.5) * w, m, w, yerr=s, color=GRAYS[[5, 3, 1, 0][j]], edgecolor='black', lw=0.5,
                   hatch=['////', '', '\\\\\\\\', ''][j], error_kw=dict(lw=0.6, capsize=1.5), label=nm)
        ax.set_xticks(x); ax.set_xticklabels([g for g, _ in groups])
        ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel(ylab)
        ax.set_title(['(a) exact, over the context partition', '(b) 1500 sampled cases per type'][ai], fontsize=7.5)
        ax.grid(axis='y', lw=0.3, color='#BBBBBB'); ax.set_axisbelow(True)
    axs[0].legend(ncol=4, loc='upper center', bbox_to_anchor=(1.12, 1.30), fontsize=7, handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.07, right=0.99)
    fig.savefig('figures/fig2_resolution.png', dpi=400)


def fig_certify():
    Bs = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.36))
    sty = {'OP': ('-', 'o', '#808080', 'Operational sampling'), 'BV': ('--', 's', '#404040', 'Boundary-value sampling'),
           'PC': ('-', '^', '#000000', 'PCDC (proposed)')}
    for ai, mode in enumerate(['main', 'stress']):
        C = json.load(open(f'results/certify_{mode}.json'))
        ms = [m for c in C for m in c['mutants'] if m['p'] > 0]
        ax = axs[ai]
        for s, (ls, mk, col, lab) in sty.items():
            v = np.array([np.mean(m[s], 0) for m in ms])
            mu = v.mean(0)
            # 95% bootstrap interval over mutants
            rng = np.random.default_rng(0)
            bs = np.array([v[rng.integers(0, len(v), len(v))].mean(0) for _ in range(300)])
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            ax.fill_between(Bs, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(Bs, mu, ls=ls, marker=mk, ms=3.2, color=col, lw=1.0, label=lab, mfc='white' if s == 'OP' else col)
        ax.set_xscale('log', base=2); ax.set_xticks(Bs); ax.set_xticklabels([str(b) for b in Bs], fontsize=6.3)
        ax.set_ylim(0, 1.02); ax.set_xlabel('Test budget per dispatch table')
        ax.set_ylabel('Mutation score (killable)')
        ax.set_title(['(a) base corpus, 36,513 mutants', '(b) stress regime, 6,568 mutants'][ai], fontsize=7.5)
        ax.grid(lw=0.3, color='#CCCCCC'); ax.set_axisbelow(True)
    axs[0].legend(loc='lower right', fontsize=6.4, handlelength=2.2)
    ax = axs[2]
    for mode, ls in [('main', '-'), ('stress', '--')]:
        C = json.load(open(f'results/certify_{mode}.json'))
        bo = np.array([[c['bound_op'][str(b)] for b in Bs] for c in C]).mean(0)
        bp = np.array([[c['bound_pc'][str(b)] for b in Bs] for c in C]).mean(0)
        ax.plot(Bs, bo, ls=ls, color='#808080', marker='o', ms=3, mfc='white', lw=1.0, label=f'CP sampling ({mode})')
        bp = np.maximum(bp, 1e-7)
        ax.plot(Bs, bp, ls=ls, color='black', marker='^', ms=3, lw=1.0, label=f'PCDC ({mode})')
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xticks(Bs); ax.set_xticklabels([str(b) for b in Bs], fontsize=6.3)
    ax.set_ylim(1e-6, 2); ax.set_xlabel('Test budget per dispatch table')
    ax.set_ylabel('Certified divergence bound')
    ax.set_title('(c) invocation-weighted 95% bound', fontsize=7.5)
    ax.grid(lw=0.3, color='#CCCCCC'); ax.set_axisbelow(True)
    ax.legend(loc='lower left', fontsize=6.0, handlelength=2.2)
    fig.subplots_adjust(top=0.88, bottom=0.17, left=0.065, right=0.99)
    fig.savefig('figures/fig3_certification.png', dpi=400)


if which in ('all', 'res'):
    fig_resolution()
if which in ('all', 'cert'):
    fig_certify()
print('ok')
