"""E5: mutation detection and certified divergence bounds: operational
sampling (OP), boundary-value sampling (BV) and partition-complete
differential certification (PCDC)."""
import json, sys, time
import numpy as np
from exp_common import CORPUS, load
from pegasynth import generate_app, sample_contexts
from resolution import Resolver, index_rules, references, run_choice
from equivalence import (mutants_for, union_partition, exact_divergence, tests_bv, tests_pcdc,
                         pcdc_plan, cp_upper)

BUDGETS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
ALPHA = 0.05
REPEATS = 2
mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
if mode == 'main':
    corpus = [(t, s, r, 1.0) for t, s, r in CORPUS]
else:   # stress: heavy circumstancing, deep hierarchies
    corpus = [('M', 200 + s, 'deep', 4.0) for s in range(6)]


def first_fail(f, state, tests):
    for i, c in enumerate(tests):
        if f(c) != run_choice(state, c):
            return i
    return 10 ** 9


out = []
for tier, seed, regime, cd in corpus:
    app = generate_app(tier, seed, circ_density=cd, regime=regime)
    idx = index_rules(app); R = Resolver(app); refs = references(app)
    rng = np.random.default_rng(1000 + seed)
    T = len(refs)
    a_t = ALPHA / T
    w = np.array(list(refs.values())); w = w / w.sum()
    bnd_op = {B: cp_upper(B, a_t) for B in BUDGETS}
    bnd_pc = {B: 0.0 for B in BUDGETS}
    muts = []
    ncells = []
    t0 = time.time()
    for ti, ((rt, nm, cl), wt) in enumerate(zip(refs, w)):
        base, ms = mutants_for(app, idx, rt, nm, cl, rng)
        f = lambda ctx, rt=rt, nm=nm, cl=cl: R(rt, nm, cl, ctx)
        # certification of the correct (RPC) table
        clb, pb, bb = union_partition(app, idx, rt, nm, [base])
        ncells.append(len(clb))
        for B in BUDGETS:
            bnd_pc[B] += wt * pcdc_plan(clb, B, a_t)[2]
        if not ms:
            continue
        clp, props, br = union_partition(app, idx, rt, nm, [base] + [m for _, m in ms])
        for tag, m in ms:
            pdv = exact_divergence(f, m, clp)
            if pdv <= 0:
                muts.append(dict(tag=tag, p=0.0)); continue
            rec = dict(tag=tag, p=pdv, ncell=len(clp), OP=[], BV=[], PC=[])
            for rep in range(REPEATS):
                r2 = np.random.default_rng(seed * 7919 + ti * 31 + rep)
                op = sample_contexts(app, BUDGETS[-1], r2)
                bv = tests_bv(app, BUDGETS[-1], r2, br)
                ffo, ffb = first_fail(f, m, op), first_fail(f, m, bv)
                rec['OP'].append([int(ffo < B) for B in BUDGETS])
                rec['BV'].append([int(ffb < B) for B in BUDGETS])
                pcs = []
                for B in BUDGETS:
                    if len(clp) <= B:
                        pcs.append(1)
                    else:
                        tests, _ = tests_pcdc(app, clp, props, br, B, r2, a_t)
                        pcs.append(int(first_fail(f, m, tests) < B))
                rec['PC'].append(pcs)
                # false certification by OP: survived yet true divergence above the bound
                rec.setdefault('falsecert', []).append([int(ffo >= B and pdv > bnd_op[B]) for B in BUDGETS])
            muts.append(rec)
    out.append(dict(tier=tier, seed=seed, regime=regime, cd=cd, n_tables=T, ncells=ncells,
                    bound_op=bnd_op, bound_pc=bnd_pc, mutants=muts, time=time.time() - t0))
    kill = [m for m in muts if m['p'] > 0]
    print(tier, seed, regime, cd, 'tables', T, 'mutants', len(muts), 'killable', len(kill),
          'cells max', max(ncells), 'PC256', np.mean([np.mean(m['PC'], 0)[-1] for m in kill]).round(3),
          'OP256', np.mean([np.mean(m['OP'], 0)[-1] for m in kill]).round(3), round(time.time() - t0, 1), flush=True)
json.dump(out, open(f'results/certify_{mode}.json', 'w'))
