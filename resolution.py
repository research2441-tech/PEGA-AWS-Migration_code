"""Rule resolution: reference interpreter, resolution-preserving compilation
(RPC) to Amazon States Language Choice states, baseline translators, and the
finite context partition used for exact fidelity and certification.
"""
import itertools
from collections import defaultdict
import numpy as np
from pegasynth import ancestors, WINDOW

BLOCKED = -1
NONE = -2


def index_rules(app):
    idx = defaultdict(list)
    for r in app.rules:
        idx[(r.rtype, r.name)].append(r)
    return idx


def matches(r, ctx, t=None):
    tt = ctx['t'] if t is None else t
    for p, v in r.circ:
        if ctx.get(p) != v:
            return False
    if r.circ_date is not None and tt < r.circ_date:
        return False
    if r.date_range is not None and not (r.date_range[0] <= tt < r.date_range[1]):
        return False
    return True


def _rank_key(r, anc_pos, rs_pos, order='class'):
    k_cls, k_rs = anc_pos[r.cls], rs_pos[r.ruleset]
    circ_key = (0 if r.circ else 1, -len(r.circ),
                0 if r.circ_date is not None else 1, -(r.circ_date or 0),
                0 if r.date_range is not None else 1)
    head = (k_cls, k_rs) if order == 'class' else (k_rs, k_cls)
    return head + circ_key + (-r.major, -r.minor)


def _guard_key(r):
    return (r.cls, r.ruleset, r.circ, r.circ_date, r.date_range, r.major)


def candidate_list(app, idx, rtype, name, cls, caps, pattern=True, withdrawn=True, circ=True,
                   order='class', anc_cache=None):
    """Steps 1-6 of rule resolution for one requestor's ruleset caps: returns
    the ranked candidate list truncated after the first base rule."""
    key = (cls, pattern)
    if anc_cache is not None and key in anc_cache:
        anc = anc_cache[key]
    else:
        anc = ancestors(cls, app.classes, use_pattern=pattern)
        if anc_cache is not None:
            anc_cache[key] = anc
    anc_pos = {c: i for i, c in enumerate(anc)}
    rs_pos = {rs: i for i, rs in enumerate(app.rulesets)}
    c = []
    for r in idx.get((rtype, name), []):
        if r.avail == 'NotAvailable':
            continue
        cap = caps.get(r.ruleset)
        if cap is None or r.major != cap[0] or r.minor > cap[1]:
            continue
        if r.cls not in anc_pos:
            continue
        if not circ and not r.is_base:
            continue
        c.append(r)
    if withdrawn:
        wd = [r for r in c if r.avail == 'Withdrawn']
        if wd:
            drop = set()
            for w in wd:
                gk = _guard_key(w)
                for r in c:
                    if _guard_key(r) == gk and r.minor <= w.minor:
                        drop.add(r.iid)
            c = [r for r in c if r.iid not in drop]
    else:
        c = [r for r in c if True]
    c.sort(key=lambda r: _rank_key(r, anc_pos, rs_pos, order))
    out = []
    for r in c:
        out.append(r)
        if r.is_base:
            break
    return out


def pick(cands, ctx, t=None, ignore_withdrawn_flag=True):
    for r in cands:
        if matches(r, ctx, t):
            if r.avail == 'Blocked':
                return BLOCKED
            return r.iid
    return NONE


class Resolver:
    """Reference semantics: Pega rule resolution evaluated at run time."""

    def __init__(self, app):
        self.app, self.idx, self.cache, self.anc = app, index_rules(app), {}, {}

    def __call__(self, rtype, name, cls, ctx):
        k = (rtype, name, cls, ctx['ag'])
        if k not in self.cache:
            self.cache[k] = candidate_list(self.app, self.idx, rtype, name, cls,
                                           self.app.access_groups[ctx['ag']], anc_cache=self.anc)
        return pick(self.cache[k], ctx)


# ---------------------------------------------------------------- RPC compiler
def _resolve_static(app, idx, rtype, name, cls, ag, pattern=True, withdrawn=True, order='class'):
    """Independent ahead-of-time ranking used by the compiler. Groups the
    candidates class by class and ruleset by ruleset (nested scan) instead of
    a global sort, so that the compiled artefact is not produced by the code
    path of the reference interpreter."""
    caps = app.access_groups[ag]
    anc = ancestors(cls, app.classes, use_pattern=pattern)
    fam = [r for r in idx.get((rtype, name), [])
           if r.avail != 'NotAvailable' and r.ruleset in caps
           and r.major == caps[r.ruleset][0] and r.minor <= caps[r.ruleset][1]]
    if withdrawn:
        masked = set()
        for w in fam:
            if w.avail == 'Withdrawn':
                for r in fam:
                    if _guard_key(r) == _guard_key(w) and r.minor <= w.minor:
                        masked.add(r.iid)
        fam = [r for r in fam if r.iid not in masked]
    outer, inner = (anc, app.rulesets) if order == 'class' else (app.rulesets, anc)
    entries = []
    for a in outer:
        for b in inner:
            c_, rs_ = (a, b) if order == 'class' else (b, a)
            bucket = [r for r in fam if r.cls == c_ and r.ruleset == rs_]
            if not bucket:
                continue
            circ = sorted([r for r in bucket if r.circ], key=lambda r: (-len(r.circ), -r.minor))
            cdate = sorted([r for r in bucket if not r.circ and r.circ_date is not None],
                           key=lambda r: (-r.circ_date, -r.minor))
            rng_ = sorted([r for r in bucket if not r.circ and r.circ_date is None and r.date_range],
                          key=lambda r: -r.minor)
            # circumstanced entries that also carry dates keep their dates in the guard
            base = sorted([r for r in bucket if r.is_base], key=lambda r: -r.minor)
            for r in circ + cdate + rng_:
                entries.append(r)
            if base:
                entries.append(base[0])
                return entries
    return entries


def _guard_of(r):
    g = []
    for p, v in r.circ:
        g.append({'Variable': f'$.{p}', 'StringEquals': v})
    if r.circ_date is not None:
        g.append({'Variable': '$.t', 'NumericGreaterThanEquals': r.circ_date})
    if r.date_range is not None:
        g.append({'Variable': '$.t', 'NumericGreaterThanEquals': r.date_range[0]})
        g.append({'Variable': '$.t', 'NumericLessThan': r.date_range[1]})
    return g


def compile_choice(app, idx, rtype, name, cls, ags=None, pattern=True, withdrawn=True,
                   order='class', dyn_date=True, t_freeze=0):
    """Emit an Amazon States Language Choice state dispatching on the access
    group and the circumstance guards. Shadowed entries (same guard as an
    earlier entry) are removed; the base rule becomes the branch default."""
    ags = list(app.access_groups) if ags is None else ags
    choices = []
    n_raw = n_kept = 0
    for ag in app.access_groups:
        src_ag = ag if ag in ags else ags[0]
        entries = _resolve_static(app, idx, rtype, name, cls, src_ag, pattern, withdrawn, order)
        n_raw += len(entries)
        seen = set()
        for r in entries:
            g = _guard_of(r)
            if not dyn_date:   # freeze date conditions at migration time
                g2 = []
                ok = True
                for a in g:
                    if a['Variable'] == '$.t':
                        if 'NumericGreaterThanEquals' in a and not t_freeze >= a['NumericGreaterThanEquals']:
                            ok = False
                        if 'NumericLessThan' in a and not t_freeze < a['NumericLessThan']:
                            ok = False
                    else:
                        g2.append(a)
                if not ok:
                    continue
                g = g2
            gk = repr(g)
            if gk in seen:
                continue
            seen.add(gk)
            target = 'BLOCKED' if r.avail == 'Blocked' else f'R{r.iid}'
            cond = [{'Variable': '$.ag', 'StringEquals': ag}] + g
            choices.append({'And': cond, 'Next': target} if len(cond) > 1 else dict(cond[0], Next=target))
            n_kept += 1
            if not g:
                break
    return {'Type': 'Choice', 'Choices': choices, 'Default': 'NONE'}, n_raw, n_kept


def _eval_rule(rule, ctx):
    if 'And' in rule:
        return all(_eval_rule(x, ctx) for x in rule['And'])
    v = ctx.get(rule['Variable'][2:])
    if 'StringEquals' in rule:
        return v == rule['StringEquals']
    if 'NumericGreaterThanEquals' in rule:
        return v >= rule['NumericGreaterThanEquals']
    if 'NumericLessThan' in rule:
        return v < rule['NumericLessThan']
    if 'NumericGreaterThan' in rule:
        return v > rule['NumericGreaterThan']
    if 'NumericLessThanEquals' in rule:
        return v <= rule['NumericLessThanEquals']
    raise ValueError(rule)


def run_choice(state, ctx):
    """Interpreter for the emitted ASL Choice state (target semantics)."""
    for ch in state['Choices']:
        if _eval_rule(ch, ctx):
            nx = ch['Next']
            return BLOCKED if nx == 'BLOCKED' else int(nx[1:])
    return NONE


# ------------------------------------------------------------- translators
class Translator:
    """Callable f(rtype, name, cls, ctx) -> instance id, built per app."""

    def __init__(self, app, kind):
        self.app, self.kind, self.idx = app, kind, index_rules(app)
        self.cache = {}
        self.sizes = []

    def table(self, rtype, name, cls):
        k = (rtype, name, cls)
        if k in self.cache:
            return self.cache[k]
        app, idx, kd = self.app, self.idx, self.kind
        if kd == 'T0':
            tab = self._name_direct(rtype, name, cls)
        elif kd == 'T1':
            c = candidate_list(app, idx, rtype, name, cls, app.access_groups['PROD'], pattern=False,
                               withdrawn=False, circ=False)
            r = c[0] if c else None
            d = 'NONE' if r is None else ('BLOCKED' if r.avail == 'Blocked' else f'R{r.iid}')
            tab = {'Type': 'Choice', 'Choices': [], 'Default': d}
            self.sizes.append((len(c), 1, 1))
        else:
            cfg = dict(RPC=dict(), A1=dict(pattern=False), A2=dict(withdrawn=False),
                       A3=dict(order='ruleset'), A4=dict(ags=['PROD']), A5=dict(dyn_date=False),
                       T2=dict(ags=['PROD'], dyn_date=False))[kd]
            circ = cfg.pop('circ', True)
            st, nr, nk = compile_choice(app, idx, rtype, name, cls, **cfg)
            if not circ:   # T1 drops every circumstanced branch: keep only unguarded entries
                st = dict(st, Choices=[c for c in st['Choices'] if 'And' not in c])
            self.sizes.append((nr, nk, len(st['Choices'])))
            tab = st
        self.cache[k] = tab
        return tab

    def _name_direct(self, rtype, name, cls):
        chain = []
        c = cls
        while c is not None:
            chain.append(c)
            c = self.app.classes[c].directed
        fam = self.idx.get((rtype, name), [])
        for c in chain:
            b = [r for r in fam if r.cls == c and r.is_base]
            if b:
                r = max(b, key=lambda r: (r.major, r.minor))
                return {'Type': 'Choice', 'Choices': [], 'Default': f'R{r.iid}'}
        return {'Type': 'Choice', 'Choices': [], 'Default': 'NONE'}

    def __call__(self, rtype, name, cls, ctx):
        st = self.table(rtype, name, cls)
        if not st['Choices']:
            d = st['Default']
            return NONE if d == 'NONE' else (BLOCKED if d == 'BLOCKED' else int(d[1:]))
        return run_choice(st, ctx)


# ------------------------------------------------------ context partition
def table_atoms(app, idx, rtype, name, extra_breaks=()):
    props, breaks = defaultdict(set), {0, WINDOW}
    for r in idx.get((rtype, name), []):
        for p, v in r.circ:
            props[p].add(v)
        if r.circ_date is not None:
            breaks.add(r.circ_date)
        if r.date_range is not None:
            breaks.update(r.date_range)
    for b in extra_breaks:
        if 0 <= b <= WINDOW:
            breaks.add(int(b))
    return props, sorted(b for b in breaks if 0 <= b <= WINDOW)


def cells(app, props, breaks):
    """Finite partition of the context space induced by the guard atoms.
    Yields (context representative, probability). Every translator and the
    reference are constant on each cell because they read the context only
    through these atoms."""
    ags = list(app.access_groups)
    dims = []
    for p in sorted(props):
        vals, probs = app.props[p]
        mention = [v for v in vals if v in props[p]]
        other = [v for v in vals if v not in props[p]]
        opts = [(v, float(probs[vals.index(v)])) for v in mention]
        if other:
            opts.append((other[0], float(sum(probs[vals.index(v)] for v in other))))
        dims.append((p, opts))
    ivs = [(breaks[i], (breaks[i + 1] - breaks[i]) / WINDOW) for i in range(len(breaks) - 1) if breaks[i + 1] > breaks[i]]
    for ag in ags:
        wa = app.ag_weights[ag]
        for combo in itertools.product(*[d[1] for d in dims]) if dims else [()]:
            pc = wa
            ctx = {'ag': ag}
            for (p, _), (v, pv) in zip(dims, combo):
                ctx[p] = v
                pc *= pv
            for t0, pt in ivs:
                c = dict(ctx)
                c['t'] = t0
                yield c, pc * pt


def n_cells(app, props, breaks):
    n = len(app.access_groups)
    for p in props:
        vals = app.props[p][0]
        n *= len(props[p]) + (1 if any(v not in props[p] for v in vals) else 0)
    return n * max(1, len(breaks) - 1)


def references(app):
    """All (rtype, name, cls, monthly invocation weight) of the application."""
    refs = defaultdict(float)
    for ct in app.case_types:
        for stage in ct.stages:
            for st in stage:
                refs[(st.ref[0], st.ref[1], ct.cls)] += ct.rate
                if st.sla:
                    refs[(st.sla[0], st.sla[1], ct.cls)] += ct.rate
                if st.alt:
                    refs[(st.alt[0], st.alt[1], ct.cls)] += 0.5 * ct.rate
    return refs


def exact_agreement(app, idx, f, g, rtype, name, cls, extra_breaks=()):
    props, breaks = table_atoms(app, idx, rtype, name, extra_breaks)
    agree = 0.0
    for ctx, p in cells(app, props, breaks):
        if f(rtype, name, cls, ctx) == g(rtype, name, cls, ctx):
            agree += p
    return agree


def run_case(app, ct, ctx, f, rmap=None):
    if rmap is None:
        rmap = {r.iid: r for r in app.rules}
    trace = []
    for stage in ct.stages:
        for st in stage:
            o = f(st.ref[0], st.ref[1], ct.cls, ctx)
            trace.append(o)
            if st.sla:
                trace.append(f(st.sla[0], st.sla[1], ct.cls, ctx))
            if st.kind == 'decide' and o >= 0:
                if rmap[o].out % 2 == 1:
                    trace.append(f(st.alt[0], st.alt[1], ct.cls, ctx))
            if o == BLOCKED or o == NONE:
                return tuple(trace)
    return tuple(trace)
