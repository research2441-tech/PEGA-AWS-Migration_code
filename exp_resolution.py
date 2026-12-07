"""E1: resolution fidelity (exact, over the context partition) and case-trace
equivalence for the translators and the RPC ablations."""
import json, time
import numpy as np
from exp_common import CORPUS, load
from pegasynth import sample_contexts
from resolution import (Resolver, Translator, index_rules, references, exact_agreement, run_case,
                        table_atoms, n_cells)

KINDS = ['T0', 'T1', 'T2', 'A1', 'A2', 'A3', 'A4', 'A5', 'RPC']
out = []
for tier, seed, regime in CORPUS:
    app = load(tier, seed, regime)
    idx = index_rules(app); R = Resolver(app); refs = references(app)
    rmap = {r.iid: r for r in app.rules}
    rng = np.random.default_rng(seed)
    rec = dict(tier=tier, seed=seed, regime=regime, n_rules=len(app.rules), n_refs=len(refs),
               n_classes=len(app.classes), n_ct=len(app.case_types))
    rec['cells'] = [n_cells(app, *table_atoms(app, idx, rt, nm)) for (rt, nm, cl) in refs]
    ctxs = sample_contexts(app, 1500, rng)
    ref_traces = {ct.name: [run_case(app, ct, c, R, rmap) for c in ctxs] for ct in app.case_types}
    rates = np.array([ct.rate for ct in app.case_types])
    for kd in KINDS:
        T = Translator(app, kd)
        t0 = time.time()
        for (rt, nm, cl) in refs:
            T.table(rt, nm, cl)
        tcomp = time.time() - t0
        w = np.array(list(refs.values()))
        a = np.array([exact_agreement(app, idx, R, T, rt, nm, cl) for (rt, nm, cl) in refs])
        tr = []
        for ct in app.case_types:
            tr.append(np.mean([run_case(app, ct, c, T, rmap) == rt_ for c, rt_ in zip(ctxs, ref_traces[ct.name])]))
        rec[kd] = dict(fid=float((w * a).sum() / w.sum()), tables_err=int((a < 1 - 1e-12).sum()),
                       trace=float((rates * np.array(tr)).sum() / rates.sum()), t_compile=tcomp,
                       size=[list(x) for x in T.sizes])
    out.append(rec)
    print(tier, seed, regime, {k: round(rec[k]['fid'], 3) for k in KINDS},
          {k: round(rec[k]['trace'], 3) for k in ['T2', 'RPC']}, flush=True)
json.dump(out, open('results/resolution.json', 'w'))
