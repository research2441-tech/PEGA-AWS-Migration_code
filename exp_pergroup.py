"""Per-access-group fidelity of static flattening and its two ingredients (A4, A5), and a worked example."""
import json
import numpy as np
from exp_common import CORPUS, load
from resolution import (Resolver, Translator, index_rules, references, table_atoms, cells, compile_choice)

out = {}
for kd in ['T2', 'A4', 'A5']:
    out[kd] = {ag: [] for ag in ['PROD', 'PILOT', 'LEGACY']}
for tier, seed, regime in [c for c in CORPUS if c[2] == 'base']:
    app = load(tier, seed, regime); idx = index_rules(app); R = Resolver(app); refs = references(app)
    w = np.array(list(refs.values())); w = w / w.sum()
    for kd in ['T2', 'A4', 'A5']:
        T = Translator(app, kd)
        acc = {ag: 0.0 for ag in app.access_groups}
        for ((rt, nm, cl), wt) in zip(refs, w):
            props, br = table_atoms(app, idx, rt, nm)
            num = {ag: 0.0 for ag in app.access_groups}; den = {ag: 0.0 for ag in app.access_groups}
            for ctx, p in cells(app, props, br):
                den[ctx['ag']] += p
                if R(rt, nm, cl, ctx) == T(rt, nm, cl, ctx):
                    num[ctx['ag']] += p
            for ag in acc:
                acc[ag] += wt * num[ag] / den[ag]
        for ag in acc:
            out[kd][ag].append(acc[ag])
res = {kd: {ag: float(np.mean(v)) for ag, v in d.items()} for kd, d in out.items()}
print(res)
# worked example: a family with a circumstance, a withdrawn version and differing group branches
app = load('M', 1, 'base'); idx = index_rules(app); refs = references(app)
best = None
for (rt, nm, cl) in refs:
    fam = idx[(rt, nm)]
    st, _, _ = compile_choice(app, idx, rt, nm, cl)
    score = (any(r.avail == 'Withdrawn' for r in fam), any(r.circ for r in fam), any(r.circ_date for r in fam),
             -len(fam))
    if len(st['Choices']) <= 9 and len(fam) <= 12 and (best is None or score > best[0]):
        best = (score, rt, nm, cl, st, fam)
_, rt, nm, cl, st, fam = best
ex = dict(rtype=rt, name=nm, cls=cl, ancestry=__import__('pegasynth').ancestors(cl, app.classes),
          instances=[dict(iid=r.iid, cls=r.cls, rs=r.ruleset, ver=f'{r.major:02d}-{r.minor:02d}', avail=r.avail,
                          circ=r.circ, cdate=r.circ_date, rng=r.date_range) for r in fam],
          choice=st, caps=app.access_groups)
json.dump(dict(pergroup=res, example=ex), open('results/pergroup.json', 'w'), indent=1, default=str)
print(rt, nm, cl, len(fam), len(st['Choices']))
