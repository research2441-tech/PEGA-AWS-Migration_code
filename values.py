"""Every number quoted in the manuscript is computed here from the result files."""
import json, os
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare

V = {}
B = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def f(x, d=3):
    return f'{x:.{d}f}'


def pct(x, d=1):
    return f'{100 * x:.{d}f}'


# ---------------------------------------------------------------- resolution
R = json.load(open('results/resolution.json'))
base = [r for r in R if r['regime'] == 'base']
deep = [r for r in R if r['regime'] == 'deep']
V['n_apps'] = len(R)
V['n_tables_all'] = f"{sum(r['n_refs'] for r in R):,}"
V['rules_max'] = f"{max(r['n_rules'] for r in R):,}"
for k in ['T0', 'T1', 'T2', 'A1', 'A2', 'A3', 'A4', 'A5', 'RPC']:
    for nm, grp in [('base', base), ('deep', deep)]:
        V[f'fid_{k}_{nm}'] = pct(np.mean([r[k]['fid'] for r in grp]))
        V[f'fidsd_{k}_{nm}'] = pct(np.std([r[k]['fid'] for r in grp]))
        V[f'tr_{k}_{nm}'] = pct(np.mean([r[k]['trace'] for r in grp]))
        V[f'trsd_{k}_{nm}'] = pct(np.std([r[k]['trace'] for r in grp]))
        V[f'err_{k}_{nm}'] = pct(np.mean([r[k]['tables_err'] / r['n_refs'] for r in grp]))
    for t in 'SML':
        g = [r for r in base if r['tier'] == t]
        V[f'fid_{k}_{t}'] = pct(np.mean([r[k]['fid'] for r in g]))
        V[f'tr_{k}_{t}'] = pct(np.mean([r[k]['trace'] for r in g]))
V['tr_T2_min'] = pct(min(r['T2']['trace'] for r in R))
V['tr_T2_max'] = pct(max(r['T2']['trace'] for r in R))
sz = np.array(sum([r['RPC']['size'] for r in R], []))
V['rpc_entries_mean'] = f(sz[:, 2].mean(), 2)
V['rpc_entries_max'] = str(int(sz[:, 2].max()))
V['rpc_compile_ms'] = f(1000 * np.mean([r['RPC']['t_compile'] for r in R]), 1)
V['rpc_compile_ms_max'] = f(1000 * max(r['RPC']['t_compile'] for r in R), 1)
cells_all = sum([r['cells'] for r in R], [])
V['cells_med'] = str(int(np.median(cells_all)))
V['cells_p90'] = str(int(np.percentile(cells_all, 90)))
V['cells_max'] = str(int(max(cells_all)))
V['wil_p_res'] = '%.1e' % wilcoxon([r['RPC']['fid'] for r in base], [r['T2']['fid'] for r in base]).pvalue
for t in 'SML':
    g = [r for r in base if r['tier'] == t]
    V[f'rules_{t}'] = f"{int(np.mean([r['n_rules'] for r in g])):,}"
    V[f'refs_{t}'] = str(int(np.mean([r['n_refs'] for r in g])))
    V[f'cls_{t}'] = str(int(np.mean([r['n_classes'] for r in g])))
V['rules_deep'] = f"{int(np.mean([r['n_rules'] for r in deep])):,}"
V['refs_deep'] = str(int(np.mean([r['n_refs'] for r in deep])))
V['cls_deep'] = str(int(np.mean([r['n_classes'] for r in deep])))

# ------------------------------------------------------------- certification
for mode in ['main', 'stress']:
    C = json.load(open(f'results/certify_{mode}.json'))
    ms = [m for c in C for m in c['mutants'] if m['p'] > 0]
    tot = sum(len(c['mutants']) for c in C)
    V[f'mut_{mode}'] = f'{tot:,}'
    V[f'kill_{mode}'] = f'{len(ms):,}'
    V[f'eqm_{mode}'] = f'{tot - len(ms):,}'
    for s in ['OP', 'BV', 'PC']:
        sc = np.mean([np.mean(m[s], 0) for m in ms], 0)
        for i, b in enumerate(B):
            V[f'ms_{s}_{b}_{mode}'] = pct(sc[i])
    rare = [m for m in ms if m['p'] < 0.01]
    V[f'rare_n_{mode}'] = f'{len(rare):,}'
    for s in ['OP', 'BV', 'PC']:
        V[f'rare_{s}_{mode}'] = pct(np.mean([np.mean(m[s], 0)[-1] for m in rare]))
    tags = sorted({m['tag'] for m in ms})
    for t in tags:
        mm = [m for m in ms if m['tag'] == t]
        key = t.split('-')[0]
        V[f'op_n_{key}_{mode}'] = f'{len(mm):,}'
        V[f'op_p_{key}_{mode}'] = '%.4f' % np.median([m['p'] for m in mm])
        for s in ['OP', 'BV', 'PC']:
            for i in (4, 6, 8):
                V[f'op_{s}_{B[i]}_{key}_{mode}'] = pct(np.mean([np.mean(m[s], 0)[i] for m in mm]))
    fc = np.mean([np.mean(m['falsecert'], 0) for m in ms], 0)
    V[f'falsecert_max_{mode}'] = '%.1e' % fc.max()
    bo = np.array([[c['bound_op'][str(b)] for b in B] for c in C]).mean(0)
    bp = np.array([[c['bound_pc'][str(b)] for b in B] for c in C]).mean(0)
    for i, b in enumerate(B):
        V[f'bop_{b}_{mode}'] = '%.2e' % bo[i]
        V[f'bpc_{b}_{mode}'] = '%.2e' % bp[i]
    nc = sum([c['ncells'] for c in C], [])
    V[f'nc_med_{mode}'] = str(int(np.median(nc)))
    V[f'nc_max_{mode}'] = f'{int(max(nc)):,}'
    V[f'nc_le256_{mode}'] = pct(np.mean(np.array(nc) <= 256))
    V[f'cert_time_{mode}'] = f(np.mean([c['time'] for c in C]), 1)
    V[f'tables_{mode}'] = f'{sum(c["n_tables"] for c in C):,}'
    # test budget for sampling-only certification at epsilon = 1e-3 with Bonferroni alpha/T
    T = np.mean([c['n_tables'] for c in C])
    V[f'n_cp_1e3_{mode}'] = f'{int(np.ceil(np.log(0.05 / T) / np.log(1 - 1e-3))):,}'

json.dump(V, open('results/values_partial.json', 'w'), indent=0)
print(len(V))

# ------------------------------------------------------------- corpus table
from exp_common import CORPUS, load
from costmodel import build_units
acc = {}
for t, s, r in CORPUS:
    app = load(t, s, r); G = build_units(app, s)
    key = t if r == 'base' else 'deep'
    acc.setdefault(key, []).append((sum(1 for x in app.rules if not x.is_base) / len(app.rules), G.n, len(G.E),
                                    sum(c.rate for c in app.case_types) / 1000))
for key, v in acc.items():
    v = np.array(v).mean(0)
    V[f'circ_{key}'] = pct(v[0]); V[f'units_{key}'] = str(int(round(v[1]))); V[f'edges_{key}'] = str(int(round(v[2])))
    V[f'cases_{key}'] = str(int(round(v[3])))
drops = {k: 100 - float(V[f'tr_{k}_base']) for k in ['A2', 'A3', 'A5']}
V['tr_A5_base_drop'] = f'{min(drops.values()):.0f}'
V['tr_A3_base_drop'] = f'{max(drops.values()):.0f}'
json.dump(V, open('results/values_partial.json', 'w'), indent=0)
print('corpus', V['units_L'], V['cases_L'], V['tr_A5_base_drop'], V['tr_A3_base_drop'])
