"""Re-evaluate the replatform baseline with timers on EventBridge Scheduler + Lambda
(the container-only mapping has no timer substrate), overwriting that entry."""
import json, time, numpy as np
from exp_common import CORPUS, load
from costmodel import build_units, Evaluator, S_FAR, S_LAM, S_RET
from placement import ct_groups
from exp_placement import perturb_eval
M = json.load(open('results/placement_main.json'))
for rec in M:
    app = load(rec['tier'], rec['seed'], rec['regime']); G = build_units(app, rec['seed']); ev = Evaluator(G)
    k = np.where(G.feas[:, S_FAR], S_FAR, np.where(G.feas[:, S_LAM], S_LAM, S_RET))
    g = ct_groups(G)
    t0 = time.time(); r = ev.report(g, k, mc=1500, seed=rec['seed']); r['time'] = time.time() - t0
    r['J_pert05'] = perturb_eval(G, g, k, 0.5); r['J_pert10'] = perturb_eval(G, g, k, 1.0)
    rec['res']['replatform'] = [r]
json.dump(M, open('results/placement_main.json', 'w'))
print('ok', np.mean([r['res']['replatform'][0]['retained'] for r in M]))
