"""Service-group and substrate placement: constraint-masked straight-through
Gumbel-softmax optimisation (CDP) and the comparison methods."""
import time
import numpy as np
import networkx as nx
import torch
from costmodel import (S_STD, S_EXP, S_LAM, S_FAR, S_RET, LAT, PRICE, FAR_TASK, PEGA_POD,
                       task_month)

torch.set_num_threads(1)


# ------------------------------------------------------------ helpers
def ct_groups(G):
    """Group = owning case type; shared units go to one shared group."""
    g = G.ct.copy()
    g[g < 0] = G.n_ct
    return g


def pattern_substrates(G):
    """Practitioner mapping of PEGA constructs to AWS services."""
    k = np.full(G.n, S_LAM)
    for i, kd in enumerate(G.kind):
        if kd in ('flow', 'wait', 'timer'):
            k[i] = S_STD
        elif kd == 'decide':
            k[i] = S_STD
        elif kd == 'auto_java':
            k[i] = S_FAR
        else:
            k[i] = S_LAM
        if not G.feas[i, k[i]]:
            k[i] = [s for s in (S_LAM, S_FAR, S_RET) if G.feas[i, s]][0]
    return k


def repair(G, g, k, ev):
    """Project a plan onto the co-location constraints: an SFN state lives in
    its flow's state machine; when the flow is not on Standard, the state is
    moved to the cheapest feasible task substrate."""
    g, k = g.copy(), k.copy()
    for i in range(G.n):
        if not G.feas[i, k[i]]:
            opts = np.where(G.feas[i])[0]
            k[i] = opts[np.argmin(ev.Cv[i, opts])]
    sfn = np.where(ev.sfn_state & ((k == S_STD) | (k == S_EXP)) & (G.flow_of >= 0))[0]
    for i in sfn:
        f = G.flow_of[i]
        if k[f] == S_STD:
            g[i] = g[f]
        else:
            opts = [s for s in (S_LAM, S_FAR, S_RET) if G.feas[i, s]]
            if opts:
                k[i] = opts[int(np.argmin(ev.Cv[i, opts]))]
            else:
                g[i] = g[f]
    return g, k


def runtime_vectors(G, ev):
    """Per-unit substrate under each group runtime: serverless options mask,
    container substrate, retained substrate."""
    srv = G.feas[:, [S_STD, S_EXP, S_LAM]].copy()
    con = np.where(G.feas[:, S_FAR], S_FAR, np.where(G.feas[:, S_LAM], S_LAM, S_RET))
    srv_fb = np.where(G.feas[:, S_FAR], S_FAR, S_RET)          # when no serverless option exists
    return srv, con, srv_fb


def set_group_runtime(G, ev, g, k, grp, rt):
    """Move every unit of a group to runtime rt (0 serverless, 1 container, 2 retain)."""
    srv, con, srv_fb = ev._rtv if hasattr(ev, '_rtv') else runtime_vectors(G, ev)
    ev._rtv = (srv, con, srv_fb)
    k = k.copy()
    for u in np.where(g == grp)[0]:
        if rt == 2:
            k[u] = S_RET
        elif rt == 1:
            k[u] = con[u]
        else:
            opts = np.array([S_STD, S_EXP, S_LAM])[srv[u]]
            k[u] = opts[np.argmin(ev.Cv[u, opts])] if len(opts) else srv_fb[u]
    return k


def refine(G, g, k, ev, budget_s=10.0, seed=0, group_moves=True):
    """First-improvement local search over single-unit moves (substrate change
    or adoption of a neighbour's group)."""
    rng = np.random.default_rng(seed)
    nb = [[] for _ in range(G.n)]
    for a, b in G.E:
        nb[a].append(b); nb[b].append(a)
    best = ev.J(g, k)
    t0 = time.time()
    improved = True
    while improved and time.time() - t0 < budget_s:
        improved = False
        if group_moves:
            for grp in np.unique(g):
                for rt in range(3):
                    k2 = set_group_runtime(G, ev, g, k, grp, rt)
                    g2, k2 = repair(G, g, k2, ev)
                    j = ev.J(g2, k2)
                    if j < best - 1e-9:
                        best, g, k, improved = j, g2, k2, True
        for u in rng.permutation(G.n):
            if time.time() - t0 > budget_s:
                break
            cands = [(g[u], s) for s in np.where(G.feas[u])[0] if s != k[u]]
            cands += [(gg, k[u]) for gg in np.unique(g) if gg != g[u]]
            for gg, kk in cands:
                og, ok = g[u], k[u]
                g[u], k[u] = gg, kk
                j = ev.J(g, k)
                if j < best - 1e-9:
                    best = j
                    improved = True
                    break
                g[u], k[u] = og, ok
    return g, k


# ------------------------------------------------------------ baselines
def plan_rehost(G, ev):
    return np.zeros(G.n, int), np.full(G.n, S_RET)


def plan_replatform(G, ev):
    k = np.where(G.feas[:, S_FAR], S_FAR, np.where(G.feas[:, S_LAM], S_LAM, S_RET))
    return ct_groups(G), k


def plan_pattern(G, ev):
    g, k = ct_groups(G), pattern_substrates(G)
    return repair(G, g, k, ev)


def _nx_graph(G):
    H = nx.Graph()
    H.add_nodes_from(range(G.n))
    for (a, b), w in zip(G.E, G.e_rate):
        H.add_edge(int(a), int(b), weight=H.get_edge_data(a, b, {'weight': 0})['weight'] + float(w))
    return H


def plan_louvain(G, ev, seed=0):
    H = _nx_graph(G)
    comms = nx.community.louvain_communities(H, weight='weight', seed=seed)
    g = np.zeros(G.n, int)
    for i, c in enumerate(comms):
        g[list(c)] = i
    return repair(G, g, pattern_substrates(G), ev)


def plan_spectral(G, ev, seed=0):
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import eigsh
    from scipy.cluster.vq import kmeans2
    w = np.log1p(G.e_rate)
    A = coo_matrix((np.r_[w, w], (np.r_[G.E[:, 0], G.E[:, 1]], np.r_[G.E[:, 1], G.E[:, 0]])), shape=(G.n, G.n)).tocsr()
    d = np.asarray(A.sum(1)).ravel() + 1e-9
    Dm = diags(1 / np.sqrt(d))
    L = diags(np.ones(G.n)) - Dm @ A @ Dm
    kk = min(G.n_ct + 1, G.n - 2)
    vals, vecs = eigsh(L, k=kk, which='SM', tol=1e-4, maxiter=5000)
    X = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
    _, lab = kmeans2(X, kk, seed=seed, minit='++')
    return repair(G, lab.astype(int), pattern_substrates(G), ev)


def plan_greedy(G, ev, seed=0):
    g, _ = plan_louvain(G, ev, seed)
    k = np.array([np.where(G.feas[i])[0][np.argmin(np.where(G.feas[i], ev.Cv[i], np.inf)[G.feas[i]])]
                  for i in range(G.n)])
    return repair(G, g, k, ev)


def plan_sa(G, ev, budget_s=10.0, seed=0, init=None):
    rng = np.random.default_rng(seed)
    g, k = init if init is not None else plan_pattern(G, ev)
    g, k = g.copy(), k.copy()
    nb = [[] for _ in range(G.n)]
    for a, b in G.E:
        nb[a].append(b); nb[b].append(a)
    feas = [np.where(G.feas[i])[0] for i in range(G.n)]
    ng = int(max(g.max() + 1, G.n_ct + 2))
    cur = ev.J(g, k)
    best = (cur, g.copy(), k.copy())
    T0, T1 = 0.05, 1e-4
    t0 = time.time()
    it = 0
    while True:
        el = time.time() - t0
        if el > budget_s:
            break
        T = T0 * (T1 / T0) ** (el / budget_s)
        u = int(rng.integers(G.n))
        og, ok = g[u], k[u]
        r = rng.random()
        if r < 0.03:                         # group runtime move
            k_old = k.copy()
            k2 = set_group_runtime(G, ev, g, k, g[u], int(rng.integers(3)))
            g2, k2 = repair(G, g, k2, ev)
            j = ev.J(g2, k2)
            if j <= cur or rng.random() < np.exp(-(j - cur) / T):
                g, k, cur = g2, k2, j
                if j < best[0]:
                    best = (j, g.copy(), k.copy())
            it += 1
            continue
        if r < 0.45:
            k[u] = feas[u][int(rng.integers(len(feas[u])))]
        elif r < 0.9 and nb[u]:
            g[u] = g[nb[u][int(rng.integers(len(nb[u])))]]
        else:
            g[u] = int(rng.integers(ng))
        j = ev.J(g, k)
        if j <= cur or rng.random() < np.exp(-(j - cur) / T):
            cur = j
            if j < best[0]:
                best = (j, g.copy(), k.copy())
        else:
            g[u], k[u] = og, ok
        it += 1
    return best[1], best[2]


# ------------------------------------------------------------ CDP
class TorchObjective:
    def __init__(self, G, ev):
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.G, self.ev = G, ev
        self.Cv = f(np.where(np.isfinite(ev.Cv), ev.Cv, 0.0))
        self.cpu = f(ev.cpu)
        self.u = torch.tensor(G.E[:, 0], dtype=torch.long)
        self.v = torch.tensor(G.E[:, 1], dtype=torch.long)
        self.e_rate, self.e_pay = f(G.e_rate), f(G.e_pay)
        self.ewt = f(ev.ewt)
        self.pc = f(ev.pc)
        self.dur = f(G.dur)
        self.P = f(ev.P)
        self.pw = f(ev.pw_n)
        self.o_int, self.o_dst = f(LAT['o_int']), f(LAT['o_dst'])
        idx = np.where(ev.sfn_state & (G.flow_of >= 0))[0]
        self.s_idx = torch.tensor(idx, dtype=torch.long)
        self.s_flow = torch.tensor(G.flow_of[idx], dtype=torch.long)
        self.task = task_month(FAR_TASK['vcpu'], FAR_TASK['gb'])
        self.pod = task_month(PEGA_POD['vcpu'], PEGA_POD['gb'])

    def __call__(self, Yg, Yk, w_lat=True, w_viol=True):
        ev = self.ev
        eps = 1e-6
        c = (Yk * self.Cv).sum((1, 2))
        Af = Yg * Yk[..., S_FAR:S_FAR + 1]
        load = (Af * self.cpu[None, :, None]).sum(1)
        anyf = 1 - torch.exp(torch.log(1 - Af.clamp(max=1 - eps)).sum(1))
        tasks = anyf * FAR_TASK['min_tasks'] + torch.relu(load / (FAR_TASK['util'] * FAR_TASK['vcpu']) - FAR_TASK['min_tasks'])
        c = c + tasks.sum(1) * self.task
        aR = Yk[..., S_RET]
        anyR = 1 - torch.exp(torch.log(1 - aR.clamp(max=1 - eps)).sum(1))
        loadR = (aR * self.cpu).sum(1)
        pods = anyR * PEGA_POD['min_pods'] + torch.relu(loadR / (PEGA_POD['util'] * PEGA_POD['vcpu']) - PEGA_POD['min_pods'])
        c = c + anyR * 730 * PRICE['eks_h'] + pods * self.pod
        same_g = (Yg[:, self.u] * Yg[:, self.v]).sum(-1)
        cross = 1 - same_g
        c = c + (self.e_rate * cross).sum(1) * PRICE['event']
        J = c / ev.C_ref
        if w_lat:
            Ykv = Yk[:, self.v]
            sk = (Yk[:, self.u] * Ykv).sum(-1)
            internal = same_g * sk
            h = internal * (Ykv * self.o_int).sum(-1) + (1 - internal) * (Ykv * self.o_dst).sum(-1)
            h = h + cross * (LAT['net'] + LAT['ser'] * self.e_pay)
            h = h + Ykv[..., S_LAM] * (1 - internal) * self.pc[self.v] * LAT['cold']
            h = h * ev.lat_scale + self.dur[self.v] * 1000.0
            L = (h @ self.P.T * self.pw).sum(1)
            J = J + ev.alpha * L / ev.L_ref
        J = J + ev.beta * (self.ewt * cross).sum(1) + ev.rho * Yk[..., S_RET].mean(1)
        if w_viol:
            ys = Yk[:, self.s_idx]
            sfn = ys[..., S_STD] + ys[..., S_EXP]
            sg = (Yg[:, self.s_idx] * Yg[:, self.s_flow]).sum(-1)
            ok = sg * Yk[:, self.s_flow, S_STD]
            mig = (1 - Yk[..., S_RET]).unsqueeze(-1)
            V = (sfn * (1 - ok)).sum(1) + torch.relu((Yg * mig).sum(1) - ev.umax).sum(1)
            J = J + ev.gamma * V
        return J


def plan_cdp(G, ev, steps=300, restarts=6, lr=0.08, tau0=2.0, tau1=0.15, seed=0,
             st=True, mask=True, w_lat=True, w_viol=True, warm=True, anneal=True,
             refine_s=10.0, do_refine=True, eval_every=10):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t_start = time.time()
    obj = TorchObjective(G, ev)
    P = G.n_ct + 2
    R = restarts
    th_g = 0.01 * torch.randn(R, G.n, P)
    if warm:
        g0 = ct_groups(G)
        th_g[:, np.arange(G.n), g0] += 2.0
    th_k = torch.zeros(R, G.n, 5)
    if warm:
        k0 = pattern_substrates(G)
        th_k[:, np.arange(G.n), k0] += 1.0
    th_k += 0.01 * torch.randn(R, G.n, 5)
    th_g.requires_grad_(True); th_k.requires_grad_(True)
    M = torch.tensor(np.where(G.feas, 0.0, -1e4), dtype=torch.float32)
    opt = torch.optim.Adam([th_g, th_k], lr=lr)
    best = (np.inf, None, None)
    hist = []
    for t in range(steps):
        tau = tau0 * (tau1 / tau0) ** (t / max(1, steps - 1)) if anneal else tau1
        lk = th_k + (M if mask else 0.0)

        def gs(logits):
            gmb = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-9, 1 - 1e-9)))
            y = torch.softmax((logits + gmb) / tau, -1)
            if st:
                hard = torch.nn.functional.one_hot(y.argmax(-1), y.shape[-1]).float()
                y = hard - y.detach() + y
            return y
        Yg, Yk = gs(th_g), gs(lk)
        J = obj(Yg, Yk, w_lat, w_viol)
        loss = J.mean()
        opt.zero_grad()
        loss.backward()          # reverse-mode gradient to both logit sets
        opt.step()
        if t % eval_every == 0 or t == steps - 1:
            with torch.no_grad():
                gg = th_g.argmax(-1).numpy()
                kk = (th_k + M).argmax(-1).numpy()
            for r in range(R):
                gr, kr = repair(G, gg[r], kk[r], ev)
                j = ev.J(gr, kr)
                if j < best[0]:
                    best = (j, gr, kr)
            hist.append((t, float(loss.item()), best[0]))
    t_core = time.time() - t_start
    g, k = best[1], best[2]
    if do_refine:
        g, k = refine(G, g, k, ev, budget_s=refine_s, seed=seed)
    return g, k, dict(t_core=t_core, t_total=time.time() - t_start, hist=hist)


def plan_cdp_rt(G, ev, steps=300, restarts=6, lr=0.08, tau0=2.0, tau1=0.15, seed=0,
                st=True, mask=True, w_lat=True, w_viol=True, warm=True, anneal=True,
                refine_s=10.0, do_refine=True, eval_every=10):
    """CDP with group-runtime factorisation: every service group samples a
    runtime (serverless, container, retained); units of serverless groups
    sample a serverless substrate; container/retained substrates follow from
    the group. Fixed charges therefore enter the relaxation at group level."""
    torch.manual_seed(seed)
    t_start = time.time()
    obj = TorchObjective(G, ev)
    srv, con, srv_fb = runtime_vectors(G, ev)
    ev._rtv = (srv, con, srv_fb)
    P = G.n_ct + 2
    R = restarts
    n = G.n
    E5 = torch.eye(5)
    has_srv = torch.tensor(srv.any(1), dtype=torch.float32)[:, None]
    srv_map = torch.zeros(3, 5); srv_map[0, S_STD] = 1; srv_map[1, S_EXP] = 1; srv_map[2, S_LAM] = 1
    fb_vec = E5[torch.tensor(srv_fb)]
    con_vec = E5[torch.tensor(con)]
    ret_vec = E5[torch.full((n,), S_RET)]
    th_g = 0.01 * torch.randn(R, n, P)
    th_z = 0.01 * torch.randn(R, P, 3)
    th_s = 0.01 * torch.randn(R, n, 3)
    if warm:
        g0 = ct_groups(G)
        th_g[:, np.arange(n), g0] += 2.0
        for r in range(R):
            th_z[r, :, r % 3] += 1.5
        k0 = pattern_substrates(G)
        for u in range(n):
            if k0[u] in (S_STD, S_EXP, S_LAM):
                th_s[:, u, [S_STD, S_EXP, S_LAM].index(k0[u])] += 1.0
    for t_ in (th_g, th_z, th_s):
        t_.requires_grad_(True)
    Ms = torch.tensor(np.where(srv, 0.0, -1e4), dtype=torch.float32)
    opt = torch.optim.Adam([th_g, th_z, th_s], lr=lr)
    best = (np.inf, None, None)
    hist = []

    def gs(logits, tau):
        gmb = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-9, 1 - 1e-9)))
        y = torch.softmax((logits + gmb) / tau, -1)
        if st:
            hard = torch.nn.functional.one_hot(y.argmax(-1), y.shape[-1]).float()
            y = hard - y.detach() + y
        return y

    def compose(Yg, Z, Ys):
        Zu = torch.einsum('rnp,rpz->rnz', Yg, Z)
        S5 = Ys @ srv_map
        S5 = has_srv * S5 + (1 - has_srv) * fb_vec
        return Zu[..., 0:1] * S5 + Zu[..., 1:2] * con_vec + Zu[..., 2:3] * ret_vec

    def decode(r):
        gg = th_g[r].argmax(-1).numpy()
        zz = th_z[r].argmax(-1).numpy()
        ss = (th_s[r] + Ms).argmax(-1).numpy()
        k = np.empty(n, int)
        for u in range(n):
            z = zz[gg[u]]
            if z == 2:
                k[u] = S_RET
            elif z == 1:
                k[u] = con[u]
            else:
                k[u] = [S_STD, S_EXP, S_LAM][ss[u]] if srv[u].any() else srv_fb[u]
        return gg, k

    for t in range(steps):
        tau = tau0 * (tau1 / tau0) ** (t / max(1, steps - 1)) if anneal else tau1
        Yg = gs(th_g, tau)
        Z = gs(th_z, tau)
        Ys = gs(th_s + (Ms if mask else 0.0), tau)
        Yk = compose(Yg, Z, Ys)
        J = obj(Yg, Yk, w_lat, w_viol)
        loss = J.mean()
        opt.zero_grad()
        loss.backward()          # reverse-mode gradient through the composed placement
        opt.step()
        if t % eval_every == 0 or t == steps - 1:
            with torch.no_grad():
                for r in range(R):
                    gr, kr = repair(G, *decode(r), ev)
                    j = ev.J(gr, kr)
                    if j < best[0]:
                        best = (j, gr, kr)
            hist.append((t, float(loss.item()), best[0]))
    t_core = time.time() - t_start
    g, k = best[1], best[2]
    if do_refine:
        g, k = refine(G, g, k, ev, budget_s=refine_s, seed=seed)
    return g, k, dict(t_core=t_core, t_total=time.time() - t_start, hist=hist)


def plan_rsa(G, ev, budget_s=10.0, seed=0, relax='rt', polish=True, steps=200, **kw):
    """Relaxation-seeded annealing: the factorised straight-through Gumbel
    relaxation proposes a plan, annealing polishes it within the remaining
    time budget."""
    t0 = time.time()
    fn = plan_cdp_rt if relax == 'rt' else plan_cdp
    g, k, info = fn(G, ev, steps=steps, seed=seed, do_refine=False, **kw)
    info['J_relax'] = ev.J(g, k)
    if polish:
        g, k = plan_sa(G, ev, budget_s=max(0.1, budget_s - (time.time() - t0)), seed=seed, init=(g, k))
    info['t_total'] = time.time() - t0
    return g, k, info
