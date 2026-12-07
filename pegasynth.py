"""PegaSynth: generator of PEGA-style application rule bases.

The generator reproduces the structural features that decide rule resolution
in Pega Platform: pattern and directed class inheritance (framework and
implementation layers), ordered ruleset stacks with major/minor versions,
access groups with different version caps, rule availability (available,
not available, blocked, withdrawn), property and date circumstancing and
as-of date ranges. It also generates case types (stages, steps, assignments,
SLAs, decisions, data pages with connectors) and a monthly workload profile.

All distributions are design assumptions of the study; they are exposed as
parameters so that sensitivity can be tested.
"""
from dataclasses import dataclass, field
import numpy as np

WINDOW = 365  # days of the evaluation horizon after cut-over (day 0 = migration date)

TIERS = {
    #       case types, divisions, frameworks, props, extra shared rules
    'S': dict(n_ct=3, n_div=1, n_fw=1, n_props=3, n_shared=6, steps=(2, 4), stages=(3, 4), rate_med=8e3),
    'M': dict(n_ct=8, n_div=2, n_fw=2, n_props=4, n_shared=14, steps=(2, 5), stages=(3, 5), rate_med=2e4),
    'XL1': dict(n_ct=40, n_div=6, n_fw=4, n_props=5, n_shared=50, steps=(3, 5), stages=(4, 6), rate_med=3e4),
    'XL2': dict(n_ct=80, n_div=8, n_fw=5, n_props=5, n_shared=90, steps=(3, 5), stages=(4, 6), rate_med=3e4),
    'XL3': dict(n_ct=160, n_div=10, n_fw=6, n_props=5, n_shared=160, steps=(3, 5), stages=(4, 6), rate_med=3e4),
    'L': dict(n_ct=20, n_div=4, n_fw=3, n_props=5, n_shared=30, steps=(3, 5), stages=(4, 6), rate_med=3e4),
}


@dataclass
class RuleInst:
    iid: int
    rtype: str
    name: str
    cls: str
    ruleset: str
    major: int
    minor: int
    avail: str = 'Available'      # Available | NotAvailable | Blocked | Withdrawn
    circ: tuple = ()               # tuple of (prop, value) pairs (property / multi-variant)
    circ_date: int = None          # date circumstance: effective when t >= circ_date
    date_range: tuple = None       # as-of range (start, end): effective when start <= t < end
    out: int = 0                   # behaviour payload (decision output / branch selector)

    @property
    def is_base(self):
        return not self.circ and self.circ_date is None and self.date_range is None


@dataclass
class ClassDef:
    name: str
    pattern: bool = True
    directed: str = None


@dataclass
class Step:
    kind: str          # assign | auto | decide | dpage
    ref: tuple         # (rtype, name)
    sla: tuple = None  # (rtype, name) for assignments
    alt: tuple = None  # alternative auto step ref for decisions (branch target)
    java: bool = False
    dur: float = 0.0   # seconds of compute
    payload_kb: float = 10.0
    wait_h: float = 0.0


@dataclass
class CaseType:
    name: str
    cls: str
    stages: list
    rate: float        # cases per month


@dataclass
class App:
    name: str
    tier: str
    classes: dict
    rulesets: list                       # precedence order, highest first
    access_groups: dict                  # ag -> dict(ruleset -> (major, minor cap))
    ag_weights: dict
    props: dict                          # prop -> (values, probs)
    rules: list
    case_types: list
    shared_refs: list = field(default_factory=list)
    seed: int = 0


def _ancestors_pattern_prefix(name, classes):
    parts = name.rstrip('-').split('-')
    out = []
    for k in range(len(parts) - 1, 0, -1):
        p = '-'.join(parts[:k]) + '-'
        if p in classes:
            out.append(p)
    return out


def ancestors(cname, classes, use_pattern=True, _seen=None):
    """Pega-style class search order: the class, its pattern (name prefix)
    parents when pattern inheritance is enabled, then the directed parent's
    ancestry. Duplicates keep their first position."""
    seen = [] if _seen is None else _seen
    if cname is None or cname in seen:
        return seen
    seen.append(cname)
    c = classes[cname]
    if use_pattern and c.pattern:
        for p in _ancestors_pattern_prefix(cname, classes):
            if p not in seen:
                seen.append(p)
    if c.directed is not None:
        ancestors(c.directed, classes, use_pattern, seen)
    return seen


def generate_app(tier='M', seed=0, circ_density=1.0, regime='base'):
    """Generate one application. regime='deep' gives deeper hierarchies and
    heavier circumstancing (held-out generalisation regime)."""
    rng = np.random.default_rng(seed)
    T = dict(TIERS[tier])
    if regime == 'deep':
        circ_density *= 1.8
    classes = {}

    def add(name, directed=None, pattern=True):
        classes[name] = ClassDef(name, pattern, directed)

    add('@baseclass')
    add('Work-', '@baseclass', pattern=False)
    add('Work-Cover-', 'Work-')
    # framework layer(s)
    fws = []
    for f in range(T['n_fw']):
        fw = f'FW{f}-'
        add(fw, '@baseclass')
        add(fw + 'Work-', 'Work-Cover-')
        fws.append(fw)
    org = 'ORG-'
    add(org, '@baseclass')
    add(org + 'Work-', 'Work-Cover-')
    rulesets = []
    case_types = []
    ct_classes = []
    n_ct = T['n_ct']
    for d in range(T['n_div']):
        div = f'{org}D{d}-'
        add(div, org)
        add(div + 'Work-', org + 'Work-')
        app = f'{div}A{d}-'
        add(app, div)
        add(app + 'Work-', div + 'Work-')
    # case type classes: implementation classes, directed parent often in a framework
    for k in range(n_ct):
        d = k % T['n_div']
        app = f'{org}D{d}-A{d}-'
        fw = fws[k % len(fws)]
        fwcls = f'{fw}Work-C{k % 4}-'
        if fwcls not in classes:
            add(fwcls, fw + 'Work-')
        cname = f'{app}Work-CT{k}-'
        p_fw = 0.65 if regime == 'base' else 0.85
        directed = fwcls if rng.random() < p_fw else app + 'Work-'
        add(cname, directed, pattern=True)
        ct_classes.append(cname)
        if regime == 'deep' and rng.random() < 0.5:
            sub = cname + 'Sub-'
            add(sub, cname)
            ct_classes[-1] = sub
    # some classes switch pattern inheritance off
    for cn, c in classes.items():
        if cn.endswith('Work-') and cn.startswith('ORG-D') and rng.random() < 0.15:
            c.pattern = False

    # rulesets, precedence order (application first, framework last)
    rulesets = [f'App{d}RS' for d in range(T['n_div'])] + ['DivRS', 'OrgRS'] + [f'FW{f}RS' for f in range(T['n_fw'])]
    # access groups and caps
    def caps(kind):
        out = {}
        for rs in rulesets:
            if kind == 'prod':
                out[rs] = (2, 3)
            elif kind == 'pilot':
                out[rs] = (2, 5) if rs.startswith('App') or rs == 'DivRS' else (2, 3)
            else:  # legacy users still on the previous major
                out[rs] = (1, 5) if rs.startswith('App') else (2, 3)
        return out
    access_groups = {'PROD': caps('prod'), 'PILOT': caps('pilot'), 'LEGACY': caps('legacy')}
    ag_w = np.array([0.80, 0.12, 0.08])
    ag_weights = dict(zip(access_groups, ag_w))

    # case properties used by circumstancing
    prop_names = ['Tier', 'Region', 'Channel', 'Product', 'Segment', 'Risk'][:T['n_props']]
    props = {}
    for p in prop_names:
        nv = int(rng.integers(3, 6))
        vals = [f'{p[0]}{i}' for i in range(nv)]
        probs = rng.dirichlet(np.ones(nv) * 1.5)
        props[p] = (vals, probs)

    rules = []
    iid = [0]

    def new_rule(rtype, name, cls, rs, ver, **kw):
        r = RuleInst(iid[0], rtype, name, cls, rs, ver[0], ver[1], **kw)
        r.out = int(rng.integers(0, 1000))
        iid[0] += 1
        rules.append(r)
        return r

    def app_rs_for(cls):
        if cls.startswith('ORG-D'):
            d = int(cls.split('-')[1][1:])
            return f'App{d}RS'
        if cls.startswith('FW'):
            return f'FW{cls[2]}RS'
        return 'OrgRS'

    def populate(rtype, name, ct_cls):
        """Create the family of instances for one rule name visible from ct_cls."""
        anc = ancestors(ct_cls, classes)
        # base definition high in the hierarchy (framework / org / work)
        base_candidates = [c for c in anc if c.startswith('FW') or c in ('ORG-Work-', 'Work-Cover-')]
        base_cls = base_candidates[int(rng.integers(len(base_candidates)))] if base_candidates else anc[-1]
        brs = app_rs_for(base_cls) if base_cls.startswith(('FW', 'ORG')) else 'OrgRS'
        for mi in range(1, int(rng.integers(2, 4)) + 1):
            new_rule(rtype, name, base_cls, brs, (2, mi))
        new_rule(rtype, name, base_cls, brs, (1, int(rng.integers(1, 6))))
        # overrides at implementation layers
        layers = [c for c in anc if c.startswith('ORG-D')]
        for c in layers:
            if rng.random() < 0.45:
                rs = app_rs_for(c) if rng.random() < 0.8 else 'DivRS'
                for mi in sorted(set(rng.integers(1, 6, size=int(rng.integers(1, 3))))):
                    new_rule(rtype, name, c, rs, (2, int(mi)))
                if rng.random() < 0.5:
                    new_rule(rtype, name, c, rs, (1, int(rng.integers(1, 6))))
        # circumstanced variants
        targets = [c for c in anc[:4]]
        nvar = rng.poisson(1.2 * circ_density)
        for _ in range(int(nvar)):
            c = targets[int(rng.integers(len(targets)))]
            rs = app_rs_for(c) if c.startswith(('ORG', 'FW')) else 'OrgRS'
            kind = rng.random()
            ver = (2, int(rng.integers(1, 6)))
            if kind < 0.55:
                p = prop_names[int(rng.integers(len(prop_names)))]
                v = props[p][0][int(rng.integers(len(props[p][0])))]
                new_rule(rtype, name, c, rs, ver, circ=((p, v),))
            elif kind < 0.70:
                ps = rng.choice(prop_names, size=2, replace=False)
                cc = tuple((p, props[p][0][int(rng.integers(len(props[p][0])))]) for p in ps)
                new_rule(rtype, name, c, rs, ver, circ=cc)
            elif kind < 0.85:
                new_rule(rtype, name, c, rs, ver, circ_date=int(rng.integers(20, WINDOW - 20)))
            else:
                a = int(rng.integers(0, WINDOW - 60))
                new_rule(rtype, name, c, rs, ver, date_range=(a, a + int(rng.integers(30, 150))))
        # availability noise among non-base-version instances of this family
        fam = [r for r in rules if r.name == name and r.rtype == rtype]
        for r in fam:
            u = rng.random()
            if u < 0.06:
                r.avail = 'NotAvailable'
            elif u < 0.12 and r.major == 2 and r.minor >= 2:
                r.avail = 'Withdrawn'
            elif u < 0.125:
                r.avail = 'Blocked'

    # case types
    shared_refs = []
    for s in range(T['n_shared']):
        kind = ['Rule-Declare-Pages', 'Rule-Obj-Activity'][s % 2]
        shared_refs.append((kind, f'Shared{s}'))
    created = set()

    def ensure(rtype, name, cls):
        if (rtype, name, cls) in created:
            return
        created.add((rtype, name, cls))
        populate(rtype, name, cls)

    for k, cls in enumerate(ct_classes):
        stages = []
        nst = int(rng.integers(T['stages'][0], T['stages'][1] + 1))
        for s in range(nst):
            steps = []
            nsteps = int(rng.integers(T['steps'][0], T['steps'][1] + 1))
            for j in range(nsteps):
                u = rng.random()
                tag = f'CT{k}S{s}J{j}'
                if j == 0 or u < 0.25:
                    st = Step('assign', ('Rule-Obj-FlowAction', 'FA_' + tag), sla=('Rule-Obj-ServiceLevel', 'SLA_' + tag),
                              wait_h=float(rng.lognormal(np.log(6), 1.0)), payload_kb=float(rng.lognormal(np.log(12), 1.0)))
                    ensure(*st.ref, cls); ensure(*st.sla, cls)
                elif u < 0.50:
                    st = Step('auto', ('Rule-Obj-Activity', 'ACT_' + tag), java=bool(rng.random() < 0.22),
                              dur=float(rng.lognormal(np.log(0.08), 0.8)), payload_kb=float(rng.lognormal(np.log(15), 1.1)))
                    ensure(*st.ref, cls)
                elif u < 0.75:
                    alt = ('Rule-Obj-Activity', 'ALT_' + tag)
                    st = Step('decide', ('Rule-Declare-DecisionTable', 'DT_' + tag), alt=alt,
                              dur=float(rng.lognormal(np.log(0.012), 0.5)), payload_kb=float(rng.lognormal(np.log(8), 1.0)))
                    ensure(*st.ref, cls); ensure(*alt, cls)
                else:
                    sr = shared_refs[int(rng.integers(len(shared_refs)))] if rng.random() < 0.6 else ('Rule-Declare-Pages', 'DP_' + tag)
                    st = Step('dpage', sr, dur=float(rng.lognormal(np.log(0.25), 0.7)),
                              payload_kb=float(rng.lognormal(np.log(25), 1.3)))
                    ensure(*st.ref, cls)
                # 4% of steps carry large documents (exceed state payload limits)
                if rng.random() < 0.04:
                    st.payload_kb = float(rng.uniform(300, 2000))
                steps.append(st)
            stages.append(steps)
        rate = float(rng.lognormal(np.log(T['rate_med']), 1.0))
        case_types.append(CaseType(f'CT{k}', cls, stages, rate))

    return App(f'{tier}-{seed}', tier, classes, rulesets, access_groups, ag_weights, props, rules,
               case_types, shared_refs, seed)


def sample_contexts(app, n, rng):
    ags = list(app.access_groups)
    w = np.array([app.ag_weights[a] for a in ags])
    ag_idx = rng.choice(len(ags), size=n, p=w / w.sum())
    out = []
    pv = {p: rng.choice(len(v[0]), size=n, p=v[1]) for p, v in app.props.items()}
    t = rng.integers(0, WINDOW, size=n)
    for i in range(n):
        out.append(dict(ag=ags[ag_idx[i]], t=int(t[i]), **{p: app.props[p][0][pv[p][i]] for p in app.props}))
    return out
