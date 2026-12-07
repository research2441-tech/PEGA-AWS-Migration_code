"""Migration-unit graph, AWS price model, latency model and plan evaluator.

Prices: US East (N. Virginia), list prices read from the AWS pricing pages in
December 2026 (Step Functions, Lambda, Fargate, DynamoDB on-demand, EKS,
EventBridge). Latency overheads are modelling assumptions (Table III of the
manuscript) and are varied in the sensitivity study.
"""
import numpy as np
from dataclasses import dataclass, field

SUB = ['SFN-STD', 'SFN-EXP', 'LAMBDA', 'FARGATE', 'RETAIN']
S_STD, S_EXP, S_LAM, S_FAR, S_RET = range(5)
SEC_MONTH = 730 * 3600.0

PRICE = dict(
    sfn_transition=0.000025,      # $ per Standard state transition
    exp_request=1.00e-6,          # $ per Express request
    exp_gbs=0.00001667,           # $ per Express GB-second (first tier)
    lam_request=0.20e-6,          # $ per Lambda request
    lam_gbs=0.0000166667,         # $ per Lambda GB-second (x86, first tier)
    far_vcpu_h=0.04048,           # $ per Fargate vCPU-hour (Linux/x86)
    far_gb_h=0.00445,             # $ per Fargate GB-hour
    ddb_wru=0.625e-6,             # $ per DynamoDB on-demand write request unit
    ddb_rru=0.125e-6,             # $ per DynamoDB on-demand read request unit
    eks_h=0.10,                   # $ per EKS cluster-hour (standard support)
    event=1.00e-6,                # $ per EventBridge event / Scheduler invocation
)

LAT = dict(o_dst=np.array([35.0, 12.0, 10.0, 3.0, 6.0]),   # invocation overhead into substrate (ms)
           o_int=np.array([25.0, 8.0, 0.3, 0.3, 0.3]),     # same group, same substrate (ms)
           net=3.0, ser=0.02, cold=250.0, idle_min=10.0)

# Pega-on-EKS footprint for retained units: pods of 4 vCPU / 12 GB on Fargate, min 3
PEGA_POD = dict(vcpu=4.0, gb=12.0, min_pods=3, util=0.5)
FAR_TASK = dict(vcpu=1.0, gb=2.0, min_tasks=2, util=0.6)
PEAK = 3.0


@dataclass
class UnitGraph:
    n: int
    kind: list
    ct: np.ndarray            # owning case type index (-1 for shared)
    rate: np.ndarray          # invocations / month
    dur: np.ndarray           # compute seconds per invocation
    mem: np.ndarray           # GB
    payload: np.ndarray       # KB
    trans: np.ndarray         # Standard state transitions per invocation
    feas: np.ndarray          # n x 5 bool
    flow_of: np.ndarray       # index of the orchestrating flow unit (-1 for flows/shared)
    stateful: np.ndarray      # writes case state (bool)
    E: np.ndarray             # m x 2 edges (caller, callee)
    e_rate: np.ndarray
    e_pay: np.ndarray
    paths: list               # interactions: (weight, list of edge ids)
    n_ct: int
    names: list = field(default_factory=list)


def build_units(app, seed=0):
    rng = np.random.default_rng(seed + 7)
    kind, ct, rate, dur, mem, pay, trans, flow_of, names = [], [], [], [], [], [], [], [], []
    shared = {}
    E, er, ep = [], [], []

    def unit(k, c, r, d, m, p, tr, fo, nm):
        kind.append(k); ct.append(c); rate.append(r); dur.append(d); mem.append(m)
        pay.append(p); trans.append(tr); flow_of.append(fo); names.append(nm)
        return len(kind) - 1

    paths = []
    shared_acts = [s for s in app.shared_refs if s[0] == 'Rule-Obj-Activity']
    for ci, c in enumerate(app.case_types):
        steps = [s for st in c.stages for s in st]
        f = unit('flow', ci, c.rate, 0.005, 0.25, 8.0, 2.0 * len(steps) + 2, -1, f'{c.name}.flow')
        seg = []
        for j, st in enumerate(steps):
            if st.kind == 'assign':
                if seg:
                    paths.append((c.rate, seg))
                seg = []
                u = unit('wait', ci, c.rate, 0.0, 0.25, st.payload_kb, 2.0, f, f'{c.name}.{st.ref[1]}')
                E.append((f, u)); er.append(c.rate); ep.append(st.payload_kb)
                t = unit('timer', ci, c.rate, 0.002, 0.125, 2.0, 2.0, f, f'{c.name}.{st.sla[1]}')
                E.append((f, t)); er.append(c.rate); ep.append(2.0)
                continue
            if st.kind == 'dpage' and st.ref[1].startswith('Shared'):
                key = st.ref
                if key not in shared:
                    shared[key] = unit('dpage', -1, 0.0, st.dur, 0.5, st.payload_kb, 0.0, -1, f'shared.{st.ref[1]}')
                u = shared[key]
                rate[u] += c.rate
            else:
                k = {'auto': 'auto', 'decide': 'decide', 'dpage': 'dpage'}[st.kind]
                m = 1.0 if st.java else 0.5
                u = unit(k, ci, c.rate, st.dur, m, st.payload_kb, 1.0, f, f'{c.name}.{st.ref[1]}')
                if st.java:
                    kind[u] = 'auto_java'
            E.append((f, u)); er.append(c.rate); ep.append(pay[u]); seg.append(len(E) - 1)
            if st.kind == 'decide':
                a = unit('auto', ci, 0.5 * c.rate, float(rng.lognormal(np.log(0.06), 0.7)), 0.5,
                         st.payload_kb, 1.0, f, f'{c.name}.{st.alt[1]}')
                E.append((f, a)); er.append(0.5 * c.rate); ep.append(st.payload_kb); seg.append(len(E) - 1)
            if st.kind == 'auto' and shared_acts and rng.random() < 0.35:
                key = shared_acts[int(rng.integers(len(shared_acts)))]
                if key not in shared:
                    shared[key] = unit('auto', -1, 0.0, float(rng.lognormal(np.log(0.05), 0.6)), 0.5, 10.0, 0.0, -1,
                                       f'shared.{key[1]}')
                s_ = shared[key]
                rate[s_] += c.rate
                E.append((u, s_)); er.append(c.rate); ep.append(10.0); seg.append(len(E) - 1)
        if seg:
            paths.append((c.rate, seg))
    n = len(kind)
    feas = np.zeros((n, 5), bool)
    for i, k in enumerate(kind):
        if k == 'flow':
            feas[i] = [1, 0, 0, 1, 1]
        elif k == 'wait':
            feas[i] = [1, 0, 0, 1, 1]
        elif k == 'timer':
            feas[i] = [1, 0, 1, 0, 1]
        elif k == 'auto':
            feas[i] = [0, 0, 1, 1, 1]
        elif k == 'auto_java':
            feas[i] = [0, 0, 0, 1, 1]
        elif k == 'decide':
            feas[i] = [1, 1, 1, 1, 1]
        elif k == 'dpage':
            feas[i] = [0, 0, 1, 1, 1]
        if pay[i] > 256:                       # state payload limit (256 KiB)
            feas[i, S_STD] = feas[i, S_EXP] = False
        if pay[i] > 6000:                      # synchronous Lambda payload limit (6 MB)
            feas[i, S_LAM] = False
        if not feas[i].any():
            feas[i, S_RET] = True
    stateful = np.array([k in ('flow', 'wait', 'auto', 'auto_java', 'decide') for k in kind])
    return UnitGraph(n, kind, np.array(ct), np.array(rate), np.array(dur), np.array(mem), np.array(pay),
                     np.array(trans), feas, np.array(flow_of), stateful,
                     np.array(E, int).reshape(-1, 2), np.array(er), np.array(ep), paths, len(app.case_types), names)


def scale_workload(G, s):
    import copy
    H = copy.copy(G)
    H.rate = G.rate * s
    H.e_rate = G.e_rate * s
    H.paths = [(w * s, p) for w, p in G.paths]
    return H


# ------------------------------------------------------------ evaluator
def unit_var_cost(G):
    """n x 5 matrix of usage-proportional monthly cost per substrate."""
    C = np.zeros((G.n, 5))
    r, d, m = G.rate, G.dur, G.mem
    C[:, S_STD] = r * G.trans * PRICE['sfn_transition']
    dd = np.maximum(0.1, np.ceil(d / 0.1) * 0.1)
    C[:, S_EXP] = r * (PRICE['exp_request'] + 0.0625 * dd * PRICE['exp_gbs'])
    C[:, S_LAM] = r * (PRICE['lam_request'] + m * np.maximum(d, 0.001) * PRICE['lam_gbs'])
    timer = np.array([k == 'timer' for k in G.kind])
    C[timer, S_LAM] += r[timer] * PRICE['event']
    db = G.stateful * r * (PRICE['ddb_wru'] + PRICE['ddb_rru'])
    C[:, :4] += db[:, None]
    return C


def task_month(vcpu, gb):
    return 730 * (vcpu * PRICE['far_vcpu_h'] + gb * PRICE['far_gb_h'])


def p_cold(G):
    rpm = G.rate / (730 * 60.0)
    return np.exp(-rpm * LAT['idle_min'])


class Evaluator:
    def __init__(self, G, alpha=0.5, beta=0.3, gamma=5.0, rho=2.0, L_ref=100.0, C_ref=None, umax=None, lat_scale=1.0):
        self.G = G
        self.Cv = unit_var_cost(G)
        self.cpu = G.rate * G.dur * PEAK / SEC_MONTH          # average vCPU demand at peak factor
        self.pc = p_cold(G)
        self.alpha, self.beta, self.gamma, self.rho, self.L_ref = alpha, beta, gamma, rho, L_ref
        self.umax = umax if umax is not None else max(30, int(np.ceil(1.5 * G.n / max(1, G.n_ct))))
        self.lat_scale = lat_scale
        self.pw = np.array([w for w, _ in G.paths]) if G.paths else np.zeros(0)
        self.pw_n = self.pw / max(self.pw.sum(), 1e-12)
        # edge-to-path incidence
        m = len(G.E)
        self.P = np.zeros((len(G.paths), m))
        for i, (_, p) in enumerate(G.paths):
            self.P[i, p] = 1.0
        self.ewt = G.e_rate / max(G.e_rate.sum(), 1e-12)
        self.C_ref = C_ref if C_ref is not None else self.rehost_cost()
        self.sfn_state = np.array([k in ('wait', 'decide', 'timer') for k in G.kind])

    def rehost_cost(self):
        load = self.cpu.sum()
        pods = max(PEGA_POD['min_pods'], int(np.ceil(load / (PEGA_POD['util'] * PEGA_POD['vcpu']))))
        return 730 * PRICE['eks_h'] + pods * task_month(PEGA_POD['vcpu'], PEGA_POD['gb'])

    def cost(self, g, k):
        G = self.G
        c = self.Cv[np.arange(G.n), k].sum()
        far = k == S_FAR
        for grp in np.unique(g[far]):
            load = self.cpu[far & (g == grp)].sum()
            tasks = max(FAR_TASK['min_tasks'], int(np.ceil(load / (FAR_TASK['util'] * FAR_TASK['vcpu']))))
            c += tasks * task_month(FAR_TASK['vcpu'], FAR_TASK['gb'])
        ret = k == S_RET
        if ret.any():
            load = self.cpu[ret].sum()
            pods = max(PEGA_POD['min_pods'], int(np.ceil(load / (PEGA_POD['util'] * PEGA_POD['vcpu']))))
            c += 730 * PRICE['eks_h'] + pods * task_month(PEGA_POD['vcpu'], PEGA_POD['gb'])
        u, v = G.E[:, 0], G.E[:, 1]
        cross = g[u] != g[v]
        c += (G.e_rate * cross).sum() * PRICE['event']
        return c

    def hop(self, g, k, cold=None):
        G = self.G
        u, v = G.E[:, 0], G.E[:, 1]
        sg = g[u] == g[v]
        sk = k[u] == k[v]
        internal = sg & sk
        h = np.where(internal, LAT['o_int'][k[v]], LAT['o_dst'][k[v]])
        h = h + (~sg) * (LAT['net'] + LAT['ser'] * G.e_pay)
        pc = self.pc[v] if cold is None else cold[v]
        lam_call = (k[v] == S_LAM) & ~(internal)
        h = h + lam_call * pc * LAT['cold']
        h = h * self.lat_scale
        return h + G.dur[v] * 1000.0

    def latency(self, g, k):
        if len(self.G.paths) == 0:
            return 0.0
        li = self.P @ self.hop(g, k)
        return float((self.pw_n * li).sum())

    def violations(self, g, k):
        G = self.G
        v = 0
        idx = np.where(self.sfn_state & ((k == S_STD) | (k == S_EXP)) & (G.flow_of >= 0))[0]
        f = G.flow_of[idx]
        v += int(((g[idx] != g[f]) | (k[f] != S_STD)).sum())
        v += int((~G.feas[np.arange(G.n), k]).sum())
        mig = k != S_RET                       # retained units stay inside the PEGA cluster
        cnt = np.bincount(g[mig], minlength=g.max() + 1) if mig.any() else np.zeros(1)
        v += int(np.maximum(cnt - self.umax, 0).sum())
        lam_conc = self.cpu[k == S_LAM].sum()   # mean concurrent executions at peak
        v += int(lam_conc > 1000)
        return v

    def cut(self, g):
        u, v = self.G.E[:, 0], self.G.E[:, 1]
        return float((self.ewt * (g[u] != g[v])).sum())

    def J(self, g, k):
        return (self.cost(g, k) / self.C_ref + self.alpha * self.latency(g, k) / self.L_ref
                + self.beta * self.cut(g) + self.gamma * self.violations(g, k)
                + self.rho * float((k == S_RET).mean()))

    def report(self, g, k, mc=2000, seed=0):
        """Outcome metrics; p95 interaction latency by Monte Carlo over cold
        starts and log-normal overhead jitter."""
        rng = np.random.default_rng(seed)
        G = self.G
        out = dict(cost=self.cost(g, k), lat_mean=self.latency(g, k), cut=self.cut(g),
                   viol=self.violations(g, k), J=self.J(g, k),
                   n_services=len(np.unique(g[k != S_RET])) + int((k == S_RET).any()),
                   retained=float((k == S_RET).mean()),
                   frac=[float((k == s).mean()) for s in range(5)])
        if len(G.paths):
            idx = rng.choice(len(G.paths), size=mc, p=self.pw_n)
            lat = np.zeros(mc)
            base_nocold = self._hop_parts(g, k)
            for j in range(mc):
                cold = rng.random(G.n) < self.pc
                jit = rng.lognormal(0.0, 0.3, size=len(G.E))
                h = base_nocold[0] * jit + base_nocold[1] * cold[G.E[:, 1]] * jit + base_nocold[2]
                lat[j] = h[G.paths[idx[j]][1]].sum()
            out['p95'] = float(np.percentile(lat, 95))
            out['p50'] = float(np.percentile(lat, 50))
        else:
            out['p95'] = out['p50'] = 0.0
        return out

    def _hop_parts(self, g, k):
        G = self.G
        u, v = G.E[:, 0], G.E[:, 1]
        sg = g[u] == g[v]
        sk = k[u] == k[v]
        internal = sg & sk
        h = np.where(internal, LAT['o_int'][k[v]], LAT['o_dst'][k[v]]) + (~sg) * (LAT['net'] + LAT['ser'] * G.e_pay)
        coldpart = ((k[v] == S_LAM) & ~internal) * LAT['cold']
        return h * self.lat_scale, coldpart * self.lat_scale, G.dur[v] * 1000.0
