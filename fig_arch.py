"""Fig. 1: framework architecture (grayscale). Box geometry is declared once
and every arrow is attached to box edges, so arrows never cross a label."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.2})
W, H = 7.2, 4.05
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

B = {}


def box(key, x, y, w, h, title, lines=(), fill='#FFFFFF', lw=0.9, ls='-', tsize=7.4, bold=True):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.05', fc=fill, ec='black', lw=lw, ls=ls)
    ax.add_patch(p)
    B[key] = (x, y, w, h)
    ty = y + h - 0.13
    ax.text(x + w / 2, ty, title, ha='center', va='center', fontsize=tsize, weight='bold' if bold else 'normal')
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, ty - 0.165 * (i + 1), ln, ha='center', va='center', fontsize=6.3)


def edge(key, side, f=0.5):
    x, y, w, h = B[key]
    return {'l': (x, y + f * h), 'r': (x + w, y + f * h), 't': (x + f * w, y + h), 'b': (x + f * w, y)}[side]


def arrow(p, q, ls='-', lw=0.9, rad=0.0, text=None, toff=(0, 0.08), tsize=6.0, style='-|>'):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, lw=lw, ls=ls, color='black',
                        connectionstyle=f'arc3,rad={rad}', shrinkA=1.5, shrinkB=1.5)
    ax.add_patch(a)
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha='center', va='center',
                fontsize=tsize, style='italic', bbox=dict(fc='white', ec='none', pad=0.6))


def poly(pts, ls='-', lw=0.9, text=None, tpos=None, tsize=6.0):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color='black', lw=lw, ls=ls, solid_capstyle='butt')
    arrow(pts[-2], pts[-1], ls=ls, lw=lw)
    if text:
        ax.text(tpos[0], tpos[1], text, ha='center', va='center', fontsize=tsize, style='italic',
                bbox=dict(fc='white', ec='none', pad=0.6))



C = [0.06, 1.52, 2.98, 4.44, 5.90]
BW = 1.20
R1, R2, R3, BH = 2.85, 1.52, 0.18, 0.86
box('src', C[0], R1, BW, BH, 'PEGA application', ['class hierarchy,', 'rulesets, access groups,', 'circumstanced rules'], fill='#EDEDED')
box('rr', C[1], R1, BW, BH, 'Resolution model', ['availability, caps,', 'ancestry filters;', 'rank, withdrawn mask'])
box('rpc', C[2], R1, BW, BH, 'RPC compiler', ['per access group', 'guarded dispatch', 'to ASL Choice states'])
box('part', C[3], R1, BW, BH, 'Atom partition', ['source ∪ target', 'guard atoms', '→ finite cells'])
box('cert', C[4], R1, BW, BH, 'PCDC certificate', ['top-k cells +', 'residual samples,', 'Clopper–Pearson'])
box('wl', C[0], R2, BW, BH, 'Operational profile', ['case volumes,', 'context mix: groups,', 'values and dates'], fill='#EDEDED')
box('ug', C[1], R2, BW, BH, 'Unit graph', ['flows, waits, timers,', 'activities, decisions,', 'data pages, rates'])
box('relax', C[2], R2, BW, BH, 'Relaxation', ['group, runtime and', 'substrate logits;', 'ST Gumbel-softmax'])
box('obj', C[2], R3, BW, BH, 'Objective J', ['cost, latency,', 'coupling, retention,', 'quota penalties'])
box('sa', C[3], R3, BW, BH, 'Annealing polish', ['unit, group and', 'runtime moves;', 'co-location repair'])
box('out', C[4], R3, BW, BH, 'AWS deployment', ['Step Functions, Lambda,', 'Fargate, DynamoDB;', 'residual PEGA on EKS'], fill='#EDEDED')

# row 1: semantic pipeline
arrow(edge('src', 'r'), edge('rr', 'l'))
arrow(edge('rr', 'r'), edge('rpc', 'l'))
arrow(edge('rpc', 'r'), edge('part', 'l'))
arrow(edge('part', 'r'), edge('cert', 'l'))
# source semantics over the top channel
poly([edge('rr', 't'), (edge('rr', 't')[0], 3.90), (edge('part', 't')[0], 3.90), edge('part', 't')],
     text='source semantics (reference resolver)', tpos=(3.58, 3.90))
# counterexample feedback, dashed, below row 1
cx0 = edge('cert', 'b', 0.30); cx1 = edge('rpc', 'b', 0.72)
poly([cx0, (cx0[0], 2.62), (cx1[0], 2.62), cx1], ls='--', text='counterexample cell', tpos=(5.10, 2.62))
# compiled dispatch units feed the unit graph
d0 = edge('rpc', 'b', 0.22); d1 = edge('ug', 't', 0.62)
poly([d0, (d0[0], 2.55), (d1[0], 2.55), d1], text='dispatch units', tpos=(2.70, 2.55))
# input profile and unit graph
arrow(edge('wl', 'r'), edge('ug', 'l'))
arrow(edge('ug', 'r'), edge('relax', 'l'))
# relaxation <-> objective: hard sample down, dashed reverse-mode gradient up
arrow(edge('relax', 'b', 0.28), edge('obj', 't', 0.28), text='hard sample', toff=(-0.47, 0.0))
arrow(edge('obj', 't', 0.72), edge('relax', 'b', 0.72), ls='--', text='∇J (reverse mode)', toff=(0.63, 0.0))
arrow(edge('obj', 'r'), edge('sa', 'l'))
arrow(edge('sa', 'r'), edge('out', 'l'))
# certification gate
arrow(edge('cert', 'b', 0.70), edge('out', 't', 0.70), text='bound ≤ ε:\ncut over', toff=(0.0, -0.05))
fig.savefig('figures/fig1_architecture.png', dpi=400)
print('ok')
