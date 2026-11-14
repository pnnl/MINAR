# One-off analysis, 2026-11-10 ~08:14 (README, 'Configs and choices', step 4). Read-only; reads the 12
# continuation runs in checkpoints/multitask/_lr/ (3 configs x lr 1e-3 / 3e-4 / 1e-4 / 3e-5, from the
# 100-epoch final_model.pt) and writes figures/multitask_lr_noise.png plus a table of epoch-to-epoch noise.
'''Epoch-to-epoch noise of the learning-rate continuation runs (checkpoints/multitask/_lr/), read-only.'''
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # sequence_alignment_experiments/
T = ['lcs', 'sw', 'nw']
TITLES = {'lcs': 'LCS', 'sw': 'Smith-Waterman', 'nw': 'Needleman-Wunsch'}
CFGS = ['lam0.0001_a1_wb', 'lam0.0001_a0.25_wd0.001_wb', 'lam0_wd0']
LRS = ['1e-3', '3e-4', '1e-4', '3e-5']
# one-hue sequential ramp (blue), darker = larger learning rate
COL = {'1e-3': '#0d3f80', '3e-4': '#2a78d6', '1e-4': '#73a6e6', '3e-5': '#b4cff2'}
skip = int(sys.argv[1]) if len(sys.argv) > 1 else 2  # epochs dropped at the start (Adam moments warming up)

H = {}
for c in CFGS:
    for lr in LRS:
        p = os.path.join(HERE, 'checkpoints', 'multitask', '_lr', f'{c}_lr{lr}', 'seed_0', 'history.json')
        try:
            H[(c, lr)] = json.load(open(p))
        except (OSError, json.JSONDecodeError):
            pass

print(f'epochs done: ' + ', '.join(f'{c[:14]}/{lr}: {len(h["val"])}' for (c, lr), h in H.items()))
print(f'statistics over epochs {skip}.. of each continuation run (pts = percentage points)\n')
print(f"{'config':28s} {'lr':5s}  val acc mean (sd) LCS / SW / NW            test acc mean (sd) LCS / SW / NW           "
      f"mean |change| per epoch val SW/NW, test mean   val-NW range")
for c in CFGS:
    for lr in LRS:
        h = H.get((c, lr))
        if not h or len(h['val']) <= skip + 1:
            continue
        v = {t: 100 * np.array([e[t]['cell_acc'] for e in h['val'][skip:]]) for t in T}
        te = {t: 100 * np.array([e[t]['cell_acc'] for e in h['test'][skip:]]) for t in T}
        tm = np.mean([te[t] for t in T], axis=0)
        d = lambda x: np.mean(np.abs(np.diff(x)))  # noqa: E731
        print(f"{c:28s} {lr:5s}  " + ' / '.join(f"{v[t].mean():5.2f} ({v[t].std():4.2f})" for t in T) + '   '
              + ' / '.join(f"{te[t].mean():5.2f} ({te[t].std():4.2f})" for t in T)
              + f"   {d(v['sw']):4.2f} / {d(v['nw']):4.2f}, {d(tm):4.2f}   {v['nw'].min():.1f}-{v['nw'].max():.1f}")
    print()

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e5e5e2', 'grid.linewidth': 0.6, 'axes.edgecolor': '#898781',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.labelcolor': '#52514e'})
panels = [('val', 'sw', 'val SW acc'), ('val', 'nw', 'val NW acc'), ('test', None, 'mean test acc (OOD)')]
fig, axes = plt.subplots(len(panels), len(CFGS), figsize=(13, 8.5), constrained_layout=True, sharex=True)
for j, c in enumerate(CFGS):
    for i, (split, t, title) in enumerate(panels):
        ax = axes[i, j]
        for lr in LRS:
            h = H.get((c, lr))
            if not h:
                continue
            if t:
                y = [e[t]['cell_acc'] for e in h[split]]
            else:
                y = [np.mean([e[k]['cell_acc'] for k in T]) for e in h['test']]
            ax.plot(range(1, len(y) + 1), y, color=COL[lr], lw=1.8, label=f'lr {lr}')
        ax.set_title(f'{c}: {title}', fontsize=9)
        if i == len(panels) - 1:
            ax.set_xlabel('epoch after the 100-epoch run')
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle('Continuing from the final checkpoint at different learning rates (seed 0)')
out = os.path.join(HERE, 'figures', 'multitask_lr_noise')
for ext in ['png', 'pdf']:
    fig.savefig(f'{out}.{ext}', dpi=130)
print('saved', out + '.png')
