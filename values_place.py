"""Placement statistics and figures (RQ3, ablation, sensitivity, scalability)."""
import json, os
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.linewidth': 0.7, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False})
V = json.load(open('results/values_partial.json'))
M = json.load(open('results/placement_main.json'))
METH = ['rehost', 'replatform', 'pattern', 'louvain', 'spectral', 'greedy', 'SA', 'RSA']
NAME = {'rehost': 'Rehost (EKS)', 'replatform': 'Replatform (Fargate)', 'pattern': 'Practitioner mapping',
        'louvain': 'Louvain + mapping', 'spectral': 'Spectral + mapping', 'greedy': 'Greedy cheapest',
        'SA': 'Annealing', 'RSA': 'RSA (proposed)'}


def mean_over_seeds(rec, m, key):
    return float(np.mean([x[key] for x in rec['res'][m]]))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def rb(a, b):
    d = np.array(a) - np.array(b); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    from scipy.stats import rankdata
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


A = {m: {k: np.array([mean_over_seeds(r, m, k) for r in M]) for k in ['J', 'cost', 'p95', 'cut', 'viol', 'retained', 'time']}
     for m in METH}
n = len(M)
V['n_place'] = str(n)
for m in METH:
    for k in ['J', 'cost', 'p95', 'cut', 'viol', 'retained', 'time']:
        x = A[m][k]
        if k == 'cost':
            V[f'pl_{m}_{k}'] = f'{np.mean(x):,.0f}'
        elif k in ('p95',):
            V[f'pl_{m}_{k}'] = f'{np.mean(x):.0f}'
        elif k in ('cut', 'retained'):
            V[f'pl_{m}_{k}'] = f'{100 * np.mean(x):.1f}'
        elif k == 'viol':
            V[f'pl_{m}_{k}'] = f'{np.mean(x):.2f}'
        elif k == 'time':
            V[f'pl_{m}_{k}'] = f'{np.mean(x):.2f}'
        else:
            V[f'pl_{m}_{k}'] = f'{np.mean(x):.3f}'
    V[f'pl_{m}_Jmed'] = f'{np.median(A[m]["J"]):.3f}'
    V[f'pl_{m}_feas'] = str(int((A[m]['viol'] == 0).sum()))
# tests RSA vs baselines on J
others = [m for m in METH if m != 'RSA']
ps = [wilcoxon(A['RSA']['J'], A[m]['J']).pvalue for m in others]
adj = holm(np.array(ps))
for m, p, pa in zip(others, ps, adj):
    V[f'p_{m}'] = '%.1e' % pa if pa >= 1e-3 or True else ''
    V[f'rb_{m}'] = f'{rb(A["RSA"]["J"], A[m]["J"]):.2f}'
    V[f'win_{m}'] = str(int((A['RSA']['J'] < A[m]['J'] - 1e-9).sum()))
    V[f'tie_{m}'] = str(int((np.abs(A['RSA']['J'] - A[m]['J']) <= 1e-9).sum()))
    V[f'loss_{m}'] = str(int((A['RSA']['J'] > A[m]['J'] + 1e-9).sum()))
fr = friedmanchisquare(*[A[m]['J'] for m in METH])
V['friedman_chi2'] = f'{fr.statistic:.1f}'; V['friedman_p'] = '%.1e' % fr.pvalue
# cost savings
for m in ['rehost', 'pattern', 'replatform']:
    rel = 1 - A['RSA']['cost'] / A[m]['cost']
    V[f'save_{m}_med'] = f'{100 * np.median(rel):.1f}'
    V[f'save_{m}_mean'] = f'{100 * np.mean(rel):.1f}'
V['p95_rsa_vs_pattern'] = f'{100 * np.median(1 - A["RSA"]["p95"] / A["pattern"]["p95"]):.1f}'
V['p95_rsa_vs_rehost'] = f'{100 * np.median(A["RSA"]["p95"] / A["rehost"]["p95"] - 1):.1f}'
# variance across seeds
sd = {m: np.array([np.std([x['J'] for x in r['res'][m]]) for r in M]) for m in ['SA', 'RSA']}
for m in ['SA', 'RSA']:
    V[f'seedsd_{m}'] = f'{np.mean(sd[m]):.3f}'
    worst = np.array([max(x['J'] for x in r['res'][m]) for r in M])
    V[f'worst_{m}'] = f'{np.mean(worst):.3f}'
V['p_worst'] = '%.1e' % wilcoxon([max(x['J'] for x in r['res']['RSA']) for r in M],
                                  [max(x['J'] for x in r['res']['SA']) for r in M]).pvalue
V['p_sd'] = '%.1e' % wilcoxon(sd['RSA'], sd['SA']).pvalue
# relaxation alone (seed quality)
jr = np.array([np.mean([x['J_relax'] for x in r['res']['RSA']]) for r in M])
V['J_relax_mean'] = f'{np.mean(jr):.3f}'
# by tier
for t in ['S', 'M', 'L', 'deep']:
    sel = [i for i, r in enumerate(M) if (r['tier'] == t and r['regime'] == 'base') or (t == 'deep' and r['regime'] == 'deep')]
    for m in ['pattern', 'SA', 'RSA', 'rehost']:
        V[f'J_{m}_{t}'] = f'{np.mean(A[m]["J"][sel]):.3f}'
        V[f'cost_{m}_{t}'] = f'{np.mean(A[m]["cost"][sel]):,.0f}'
# substrate mix of RSA
fr_ = np.array([np.mean([x['frac'] for x in r['res']['RSA']], 0) for r in M]).mean(0)
for i, s in enumerate(['STD', 'EXP', 'LAM', 'FAR', 'RET']):
    V[f'mix_{s}'] = f'{100 * fr_[i]:.1f}'
# robustness
for m in METH:
    j0 = np.array([r['res'][m][0]['J'] for r in M])
    for s in ['05', '10']:
        jp = np.array([r['res'][m][0][f'J_pert{s}'] for r in M])
        V[f'rob_{m}_{s}'] = f'{np.mean(jp - j0):+.3f}'

# ----------------------------------------------------------- ablation
if os.path.exists('results/placement_ablation.json'):
    AB = json.load(open('results/placement_ablation.json'))
    vs = list(AB[0]['res'].keys())
    base = np.array([np.mean([x['J'] for x in r['res']['RSA']]) for r in AB])
    V['n_abl'] = str(len(AB))
    for v in vs:
        j = np.array([np.mean([x['J'] for x in r['res'][v]]) for r in AB])
        key = v.replace(' ', '_').replace('(', '').replace(')', '')
        V[f'ab_J_{key}'] = f'{np.mean(j):.3f}'
        V[f'ab_d_{key}'] = f'{np.mean(j - base):+.3f}'
        V[f'ab_cost_{key}'] = f'{np.mean([np.mean([x["cost"] for x in r["res"][v]]) for r in AB]):,.0f}'
        V[f'ab_lat_{key}'] = f'{np.mean([np.mean([x["lat"] for x in r["res"][v]]) for r in AB]):.0f}'
        if v != 'SA':
            V[f'ab_Jr_{key}'] = f'{np.mean([np.mean([x["J_relax"] for x in r["res"][v]]) for r in AB]):.3f}'
            V[f'ab_tc_{key}'] = f'{np.mean([np.mean([x["t_core"] for x in r["res"][v]]) for r in AB]):.2f}'
        if v != 'RSA':
            p = wilcoxon(base, j).pvalue if np.any(base != j) else 1.0
            V[f'ab_p_{key}'] = '%.2f' % p if p >= 0.01 else '%.1e' % p
    V['ab_variants'] = vs

# ----------------------------------------------------------- sensitivity
if os.path.exists('results/placement_sens.json'):
    S = json.load(open('results/placement_sens.json'))
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(wspace=0.72))
    sc = sorted({s['val'] for s in S if s['par'] == 'scale'})
    ax = axs[0]
    for key, lab, ls, mk, col in [('rehost', 'Rehost', ':', 's', '#808080'), ('pattern', 'Practitioner', '--', 'o', '#404040'),
                                  ('rsa', 'RSA', '-', '^', '#000000')]:
        y = [np.mean([s[key]['cost'] for s in S if s['par'] == 'scale' and s['val'] == v]) for v in sc]
        ax.plot(sc, y, ls=ls, marker=mk, color=col, ms=3.2, lw=1.0, label=lab, mfc='white' if key == 'rehost' else col)
        for v, yy in zip(sc, y):
            V[f'sens_scale_{key}_{v}'] = f'{yy:,.0f}'
    for v in sc:
        f_ = np.mean([s['rsa']['frac'] for s in S if s['par'] == 'scale' and s['val'] == v], 0)
        V[f'sens_scale_ret_{v}'] = f'{100 * f_[4]:.0f}'; V[f'sens_scale_far_{v}'] = f'{100 * f_[3]:.0f}'
        V[f'sens_scale_srv_{v}'] = f'{100 * (f_[0] + f_[1] + f_[2]):.0f}'
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Workload scale factor'); ax.set_ylabel('Monthly cost (USD)')
    ax.set_title('(a) cost against volume', fontsize=7.5); ax.legend(loc='upper left', fontsize=6.3)
    ax.grid(lw=0.3, color='#CCCCCC', which='major')
    ax = axs[1]
    rr = sorted({s['val'] for s in S if s['par'] == 'rho'})
    ret = [100 * np.mean([s['rsa']['retained'] for s in S if s['par'] == 'rho' and s['val'] == v]) for v in rr]
    cst = [np.mean([s['rsa']['cost'] for s in S if s['par'] == 'rho' and s['val'] == v]) for v in rr]
    ax.plot(rr, ret, '-^', color='black', ms=3.2, lw=1.0, label='Retained units (%)')
    ax.set_xlabel('Retention weight $w_R$'); ax.set_ylabel('Retained units (%)'); ax.set_ylim(-5, 105)
    ax2 = ax.twinx(); ax2.plot(rr, cst, '--o', color='#707070', ms=3, lw=1.0, mfc='white', label='Monthly cost')
    ax2.set_ylabel('Monthly cost (USD)'); ax2.spines['top'].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='center right', fontsize=6.2)
    ax.set_title('(b) exit weight', fontsize=7.5)
    for v, a_, b_ in zip(rr, ret, cst):
        V[f'sens_rho_ret_{v}'] = f'{a_:.0f}'; V[f'sens_rho_cost_{v}'] = f'{b_:,.0f}'
    ax = axs[2]
    al = sorted({s['val'] for s in S if s['par'] == 'alpha'})
    c_ = [np.mean([s['rsa']['cost'] for s in S if s['par'] == 'alpha' and s['val'] == v]) for v in al]
    l_ = [np.mean([s['rsa']['p95'] for s in S if s['par'] == 'alpha' and s['val'] == v]) for v in al]
    ax.plot(c_, l_, '-^', color='black', ms=3.2, lw=1.0)
    offs = {0.0: (6, 2), 0.25: (6, -8), 0.5: (-36, 0), 1.0: (7, 3), 2.0: (7, -3)}
    for v, x, y in zip(al, c_, l_):
        ax.annotate(f'$w_L$={v:g}', (x, y), textcoords='offset points', xytext=offs.get(v, (5, 3)), fontsize=6)
        V[f'sens_alpha_cost_{v}'] = f'{x:,.0f}'; V[f'sens_alpha_p95_{v}'] = f'{y:.0f}'
    ax.set_xlabel('Monthly cost (USD)'); ax.set_ylabel('p95 interaction latency (ms)')
    ax.set_title('(c) latency weight', fontsize=7.5); ax.grid(lw=0.3, color='#CCCCCC')
    xl = ax.get_xlim(); ax.set_xlim(xl[0], xl[1] + 0.25 * (xl[1] - xl[0]))
    for v in sorted({s['val'] for s in S if s['par'] == 'lat_scale'}):
        x = [s for s in S if s['par'] == 'lat_scale' and s['val'] == v]
        V[f'sens_lat_{v}_cost'] = f'{np.mean([s["rsa"]["cost"] for s in x]):,.0f}'
        V[f'sens_lat_{v}_far'] = f'{100 * np.mean([s["rsa"]["frac"][3] for s in x]):.0f}'
        V[f'sens_lat_{v}_J_gain'] = f'{100 * np.mean([1 - s["rsa"]["J"] / s["pattern"]["J"] for s in x]):.1f}'
    fig.subplots_adjust(top=0.88, bottom=0.18, left=0.095, right=0.975)
    fig.savefig('figures/fig5_sensitivity.png', dpi=400)

# ----------------------------------------------------------- scalability
if os.path.exists('results/placement_scale.json'):
    SC = json.load(open('results/placement_scale.json'))
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.35), gridspec_kw=dict(wspace=0.6))
    tiers = []
    for s in SC:
        if s['tier'] not in tiers:
            tiers.append(s['tier'])
    ns = [next(s['n'] for s in SC if s['tier'] == t) for t in tiers]
    ax = axs[0]
    for B, ls, mk in [(5.0, ':', 'o'), (20.0, '--', 's'), (60.0, '-', '^')]:
        y = [np.mean([s['J_sa'] - s['J_rsa'] for s in SC if s['tier'] == t and s['B'] == B]) for t in tiers]
        ax.plot(ns, y, ls=ls, marker=mk, color='black', ms=3, lw=0.9, label=f'{B:g} s', mfc='white')
    ax.axhline(0, color='#888888', lw=0.6)
    ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=1.0); ax.set_xlabel('Migration units'); ax.set_ylabel('$J_{SA}-J_{RSA}$ (symlog)')
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([-1, 0, 1, 10, 100])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(['-1', '0', '1', '10', '100']); ax.set_ylim(-3, 900)
    ax.legend(fontsize=5.8, loc='lower center', bbox_to_anchor=(0.5, 1.10), ncol=3, handlelength=1.6, columnspacing=0.8)
    ax.set_title('(a) gain over annealing', fontsize=7, pad=2)
    ax = axs[1]
    tc = [np.mean([s['t_core'] for s in SC if s['tier'] == t]) for t in tiers]
    ax.plot(ns, tc, '-^', color='black', ms=3, lw=0.9)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Migration units'); ax.set_ylabel('Relaxation time (s)')
    ax.set_title('(b) 200 relaxation steps', fontsize=7, pad=2)
    for a_ in axs:
        a_.xaxis.set_major_locator(FixedLocator([200, 1000, 5000])); a_.xaxis.set_minor_locator(NullLocator())
        a_.set_xticklabels(['200', '1000', '5000'])
    fig.subplots_adjust(top=0.78, bottom=0.2, left=0.15, right=0.96)
    fig.savefig('figures/fig6_scaling.png', dpi=400)
    for s in SC:
        V[f'sc_{s["tier"]}_{int(s["B"])}_rsa'] = f'{s["J_rsa"]:.3f}'
        V[f'sc_{s["tier"]}_{int(s["B"])}_sa'] = f'{s["J_sa"]:.3f}'
        V[f'sc_{s["tier"]}_n'] = str(s['n'])
        V[f'sc_{s["tier"]}_tc'] = f'{s["t_core"]:.1f}'
        V[f'sc_{s["tier"]}_{int(s["B"])}_pat'] = f'{s["J_pattern"]:.3f}'

# ----------------------------------------------------------- main figure
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.3, width_ratios=[1.35, 1]))
ax = axs[0]
order = ['rehost', 'replatform', 'greedy', 'pattern', 'louvain', 'spectral', 'SA', 'RSA']
data = [np.minimum(A[m]['J'] / A['rehost']['J'], 3.0) for m in order]
bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                flierprops=dict(marker='o', ms=2.2, mfc='white', mec='black', mew=0.5),
                medianprops=dict(color='black', lw=1.1), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
for i, b in enumerate(bp['boxes']):
    b.set_facecolor(['#FFFFFF', '#E6E6E6', '#E6E6E6', '#C8C8C8', '#C8C8C8', '#C8C8C8', '#909090', '#404040'][i]); b.set_linewidth(0.7)
ax.set_xticks(range(1, len(order) + 1))
ax.set_xticklabels(['Rehost', 'Replatform', 'Greedy', 'Practitioner', 'Louvain', 'Spectral', 'SA', 'RSA'], fontsize=6.3, rotation=35, ha='right')
ax.axhline(1.0, color='#888888', lw=0.6, ls='--')
ax.set_ylabel('$J$ relative to rehost (capped at 3)'); ax.set_title('(a) objective over 40 applications', fontsize=7.5)
ax.grid(axis='y', lw=0.3, color='#CCCCCC'); ax.set_axisbelow(True)
ax = axs[1]
mk = {'rehost': 's', 'replatform': 'D', 'greedy': 'v', 'pattern': 'o', 'louvain': 'p', 'spectral': 'h', 'SA': 'P', 'RSA': '^'}
for m in order:
    x = np.median(A[m]['cost']); y = np.median(A[m]['p95'])
    ax.scatter([x], [y], marker=mk[m], s=26, c='black' if m in ('RSA',) else ('#808080' if m == 'SA' else 'white'),
               edgecolors='black', linewidths=0.7, zorder=3, label=NAME[m])
ax.set_xscale('log'); ax.set_xlabel('Median monthly cost (USD)')
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_major_locator(FixedLocator([300, 500, 800, 1200])); ax.set_xticklabels(['300', '500', '800', '1200']); ax.set_ylabel('Median p95 latency (ms)')
ax.set_title('(b) cost and tail latency', fontsize=7.5); ax.grid(lw=0.3, color='#CCCCCC')
ax.legend(fontsize=5.6, loc='upper left', bbox_to_anchor=(1.01, 1.0), handletextpad=0.3, labelspacing=0.6)
fig.subplots_adjust(top=0.88, bottom=0.25, left=0.07, right=0.80)
fig.savefig('figures/fig4_placement.png', dpi=400)

json.dump(V, open('results/values.json', 'w'), indent=0)
print({k: V[k] for k in ['pl_RSA_J', 'pl_SA_J', 'pl_pattern_J', 'pl_rehost_J', 'p_SA', 'win_SA', 'loss_SA', 'save_rehost_med',
                         'save_pattern_med', 'friedman_p', 'seedsd_SA', 'seedsd_RSA', 'p_sd', 'worst_SA', 'worst_RSA', 'p_worst']})
