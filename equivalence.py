"""Partition-complete differential certification (PCDC) of compiled dispatch
tables, migration-fault mutants, and comparison test strategies."""
import copy
import numpy as np
from pegasynth import WINDOW, sample_contexts
from resolution import (Translator, Resolver, index_rules, references, table_atoms, cells,
                        run_choice, compile_choice, NONE, BLOCKED)


# ---------------------------------------------------------------- mutants
def _numeric_consts(state):
    out = set()

    def walk(x):
        if isinstance(x, dict):
            for kk, vv in x.items():
                if kk.startswith('Numeric'):
                    out.add(int(vv))
                walk(vv)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk(state)
    return out


def _atoms(ch):
    return ch['And'] if 'And' in ch else [ch]


def mutants_for(app, idx, rtype, name, cls, rng):
    """Migration-fault mutants of the RPC Choice state of one dispatch table."""
    base, _, _ = compile_choice(app, idx, rtype, name, cls)
    out = []
    chs = base['Choices']
    # M1 precedence inversion between adjacent entries of the same access-group block
    pairs = [i for i in range(len(chs) - 1)
             if _atoms(chs[i])[0].get('StringEquals') == _atoms(chs[i + 1])[0].get('StringEquals')]
    if pairs:
        i = pairs[int(rng.integers(len(pairs)))]
        m = copy.deepcopy(base)
        m['Choices'][i], m['Choices'][i + 1] = m['Choices'][i + 1], m['Choices'][i]
        out.append(('M1-precedence', m))
    # M2 inclusive/exclusive date boundary
    dated = [(i, j) for i, c in enumerate(chs) for j, a in enumerate(_atoms(c)) if a['Variable'] == '$.t']
    if dated:
        i, j = dated[int(rng.integers(len(dated)))]
        m = copy.deepcopy(base)
        a = _atoms(m['Choices'][i])[j]
        if 'NumericGreaterThanEquals' in a:
            a['NumericGreaterThan'] = a.pop('NumericGreaterThanEquals')
        else:
            a['NumericLessThanEquals'] = a.pop('NumericLessThan')
        out.append(('M2-boundary', m))
    # M3 dropped circumstance variant
    guarded = [i for i, c in enumerate(chs) if 'And' in c]
    if guarded:
        i = guarded[int(rng.integers(len(guarded)))]
        m = copy.deepcopy(base)
        del m['Choices'][i]
        out.append(('M3-dropped', m))
    # M4 wrong circumstance value
    valued = [(i, j) for i, c in enumerate(chs) for j, a in enumerate(_atoms(c))
              if a['Variable'] not in ('$.t', '$.ag')]
    if valued:
        i, j = valued[int(rng.integers(len(valued)))]
        m = copy.deepcopy(base)
        a = _atoms(m['Choices'][i])[j]
        vals = app.props[a['Variable'][2:]][0]
        alt = [v for v in vals if v != a['StringEquals']]
        a['StringEquals'] = alt[int(rng.integers(len(alt)))]
        out.append(('M4-value', m))
    # whole-table faults
    for tag, kw in [('M5-withdrawn', dict(withdrawn=False)), ('M6-agmap', dict(ags=['PROD'])),
                    ('M7-pattern', dict(pattern=False)), ('M8-frozen-date', dict(dyn_date=False))]:
        m, _, _ = compile_choice(app, idx, rtype, name, cls, **kw)
        if m != base:
            out.append((tag, m))
    return base, out


# ---------------------------------------------------------- partitions
def union_partition(app, idx, rtype, name, states):
    extra = set()
    for s in states:
        for c in _numeric_consts(s):
            extra.update((c, c + 1))
    props, breaks = table_atoms(app, idx, rtype, name, extra)

    def walk(x):
        if isinstance(x, dict):
            if 'StringEquals' in x and x.get('Variable') not in ('$.ag', '$.t'):
                props[x['Variable'][2:]].add(x['StringEquals'])
            for vv in x.values():
                walk(vv)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    for s_ in states:
        walk(s_)
    cl = list(cells(app, props, breaks))
    cl.sort(key=lambda x: -x[1])
    return cl, props, breaks


def exact_divergence(ref_fn, state, cl):
    return float(sum(p for ctx, p in cl if ref_fn(ctx) != run_choice(state, ctx)))


# -------------------------------------------------------- test strategies
def tests_op(app, B, rng):
    return sample_contexts(app, B, rng)


def tests_bv(app, B, rng, breaks):
    ctxs = sample_contexts(app, B, rng)
    bk = [b for b in breaks if 0 < b < WINDOW]
    for c in ctxs:
        if bk and rng.random() < 0.5:
            c['t'] = int(np.clip(bk[int(rng.integers(len(bk)))] + int(rng.integers(-1, 2)), 0, WINDOW - 1))
    return ctxs


def cp_upper(n, alpha):
    """One-sided Clopper-Pearson upper bound for zero failures in n trials."""
    return 1.0 if n <= 0 else 1.0 - alpha ** (1.0 / n)


def pcdc_plan(cl, B, alpha):
    """Choose how many top-probability cells to enumerate (k) and how many
    residual samples to draw (B-k) to minimise the certified bound."""
    n = len(cl)
    if n <= B:
        return n, 0, 0.0
    mass = np.array([p for _, p in cl])
    resid = 1.0 - np.concatenate([[0.0], np.cumsum(mass)])   # resid[k] = mass outside top-k
    best = (np.inf, 0)
    for k in range(0, B + 1):
        b = resid[k] * cp_upper(B - k, alpha) if B - k > 0 else resid[k]
        if b < best[0]:
            best = (b, k)
    return best[1], B - best[1], best[0]


def _cell_key(ctx, props, breaks):
    t = ctx['t']
    iv = int(np.searchsorted(breaks, t, side='right') - 1)
    key = [ctx['ag'], iv]
    for p in sorted(props):
        v = ctx[p]
        key.append(v if v in props[p] else '__other__')
    return tuple(key)


def tests_pcdc(app, cl, props, breaks, B, rng, alpha):
    k, m, bound = pcdc_plan(cl, B, alpha)
    tests = [ctx for ctx, _ in cl[:k]]
    if m > 0:
        top = {_cell_key(ctx, props, breaks) for ctx, _ in cl[:k]}
        got = 0
        while got < m:
            for c in sample_contexts(app, 4 * m, rng):
                if _cell_key(c, props, breaks) not in top:
                    tests.append(c); got += 1
                    if got >= m:
                        break
    return tests, bound
