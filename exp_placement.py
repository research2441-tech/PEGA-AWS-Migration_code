"""E2-E4, E6, E7: placement comparison, ablation, sensitivity, robustness and
scalability."""
import json, sys, time
import numpy as np
from exp_common import CORPUS, load
from pegasynth import generate_app
from costmodel import build_units, Evaluator, scale_workload
from placement import (plan_rehost, plan_replatform, plan_pattern, plan_louvain, plan_spectral,
                       plan_greedy, plan_sa, plan_rsa)

mode = sys.argv[1] if len(sys.argv) > 1 else 'main'


def budget(G):
    return 4.0 + G.n / 100.0


def perturb_eval(G, g, k, sig, draws=8, seed=0):
    rng = np.random.default_rng(seed)
    js = []
    for _ in range(draws):
        f = rng.lognormal(-0.5 * sig ** 2, sig, size=G.n_ct + 1)
        H = scale_workload(G, 1.0)
        fu = np.where(G.ct >= 0, f[np.maximum(G.ct, 0)], f[-1])
        H.rate = G.rate * fu
        H.e_rate = G.e_rate * fu[G.E[:, 1]]
        H.paths = [(w * f[G.ct[G.E[p[0], 0]]] if len(p) else w, p) for w, p in G.paths]
        evh = Evaluator(H)
        js.append(evh.J(g, k))
    return float(np.mean(js))


if mode == 'main':
    import os
    out = json.load(open('results/placement_main.json')) if os.path.exists('results/placement_main.json') else []
    done = {(r['tier'], r['seed'], r['regime']) for r in out}
    for tier, seed, regime in CORPUS:
        if (tier, seed, regime) in done:
            continue
        app = load(tier, seed, regime)
        G = build_units(app, seed)
        ev = Evaluator(G)
        B = budget(G)
        rec = dict(tier=tier, seed=seed, regime=regime, n=G.n, m=len(G.E), budget=B, C_ref=ev.C_ref, res={})
        det = dict(rehost=plan_rehost, replatform=plan_replatform, pattern=plan_pattern,
                   louvain=plan_louvain, spectral=plan_spectral, greedy=plan_greedy)
        for nm, fn in det.items():
            t0 = time.time(); g, k = fn(G, ev); tt = time.time() - t0
            r = ev.report(g, k, mc=1500, seed=seed); r['time'] = tt
            r['J_pert05'] = perturb_eval(G, g, k, 0.5); r['J_pert10'] = perturb_eval(G, g, k, 1.0)
            rec['res'][nm] = [r]
        for nm in ['SA', 'RSA']:
            rec['res'][nm] = []
            for s in range(3):
                t0 = time.time()
                if nm == 'SA':
                    g, k = plan_sa(G, ev, budget_s=B, seed=s); info = {}
                else:
                    g, k, info = plan_rsa(G, ev, budget_s=B, seed=s)
                tt = time.time() - t0
                r = ev.report(g, k, mc=1500, seed=seed); r['time'] = tt
                r['J_relax'] = info.get('J_relax')
                if s == 0:
                    r['J_pert05'] = perturb_eval(G, g, k, 0.5); r['J_pert10'] = perturb_eval(G, g, k, 1.0)
                rec['res'][nm].append(r)
        out.append(rec)
        print(tier, seed, regime, G.n, {m: round(np.mean([x['J'] for x in v]), 3) for m, v in rec['res'].items()}, flush=True)
        json.dump(out, open('results/placement_main.json', 'w'))

elif mode == 'ablation':
    variants = {
        'RSA': dict(), 'relax-only': dict(polish=False), 'flat-relax': dict(relax='flat'),
        'soft (no ST)': dict(st=False), 'no anneal': dict(anneal=False), 'no mask': dict(mask=False),
        'no latency term': dict(w_lat=False), 'cold init': dict(warm=False)}
    out = []
    for tier, seed, regime in [c for c in CORPUS if c[0] == 'M' and c[2] == 'base']:
        app = load(tier, seed, regime); G = build_units(app, seed); ev = Evaluator(G); B = budget(G)
        rec = dict(seed=seed, n=G.n, res={})
        for vn, kw in variants.items():
            rec['res'][vn] = []
            for s in range(2):
                g, k, info = plan_rsa(G, ev, budget_s=B, seed=s, **kw)
                rec['res'][vn].append(dict(J=ev.J(g, k), J_relax=info['J_relax'], cost=ev.cost(g, k),
                                           lat=ev.latency(g, k), t_core=info['t_core']))
        rec['res']['SA'] = []
        for s in range(2):
            g, k = plan_sa(G, ev, budget_s=B, seed=s)
            rec['res']['SA'].append(dict(J=ev.J(g, k), cost=ev.cost(g, k), lat=ev.latency(g, k)))
        out.append(rec)
        print(seed, {m: round(np.mean([x['J'] for x in v]), 3) for m, v in rec['res'].items()}, flush=True)
        json.dump(out, open('results/placement_ablation.json', 'w'))

elif mode == 'sens':
    out = []
    apps = [c for c in CORPUS if c[0] == 'M' and c[2] == 'base'][:5]
    grid = dict(alpha=[0.0, 0.25, 0.5, 1.0, 2.0], rho=[0.0, 0.5, 1.0, 2.0, 4.0],
                scale=[0.1, 0.3, 1.0, 3.0, 10.0], lat_scale=[0.5, 1.0, 2.0])
    for tier, seed, regime in apps:
        app = load(tier, seed, regime); G0 = build_units(app, seed)
        for par, vals in grid.items():
            for v in vals:
                G = scale_workload(G0, v) if par == 'scale' else G0
                kw = {} if par == 'scale' else {par: v}
                ev = Evaluator(G, **kw)
                g, k, info = plan_rsa(G, ev, budget_s=budget(G), seed=0)
                r = ev.report(g, k, mc=800, seed=seed)
                gp, kp = plan_pattern(G, ev); rp = ev.report(gp, kp, mc=800, seed=seed)
                rr = ev.report(*plan_rehost(G, ev), mc=800, seed=seed)
                out.append(dict(seed=seed, par=par, val=v, rsa=r, pattern=rp, rehost=rr))
                print(seed, par, v, round(r['J'], 3), round(r['cost'], 1), round(r['p95'], 1), r['frac'], flush=True)
        json.dump(out, open('results/placement_sens.json', 'w'))

elif mode == 'scale':
    out = []
    for tier in ['M', 'L', 'XL1', 'XL2', 'XL3']:
        app = generate_app(tier, 0); G = build_units(app, 0); ev = Evaluator(G)
        for B in [5.0, 20.0, 60.0]:
            g, k, info = plan_rsa(G, ev, budget_s=B, seed=0)
            j_rsa = ev.J(g, k)
            g2, k2 = plan_sa(G, ev, budget_s=B, seed=0)
            j_sa = ev.J(g2, k2)
            gp, kp = plan_pattern(G, ev)
            out.append(dict(tier=tier, n=G.n, m=len(G.E), B=B, J_rsa=j_rsa, J_sa=j_sa, J_relax=info['J_relax'],
                            t_core=info['t_core'], J_pattern=ev.J(gp, kp)))
            print(tier, G.n, B, round(j_rsa, 3), round(j_sa, 3), round(info['J_relax'], 3), round(info['t_core'], 1), flush=True)
            json.dump(out, open('results/placement_scale.json', 'w'))
