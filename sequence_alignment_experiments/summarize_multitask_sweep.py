'''
Summarize the multi-task elastic-net sweep (seed 0): evaluate every best_model.pt per task on val
(lengths 2-10) and test (first 100, lengths 10-30), report processor sparsity, choose a configuration,
and plot accuracy / sparsity vs lambda.

Selection rule: the sparsest configuration (fraction of processor weights with |w| < 1e-2) such that
  - for every task, val cell accuracy >= best lambda=0 baseline's - 0.5 points, and
  - mean test cell accuracy over tasks >= that baseline's;
otherwise the best mean test accuracy among lambda >= 1e-5.

    python summarize_multitask_sweep.py [--seed 0]
'''
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from MultiTaskComputationGraph import TASKS, batches_by_steps, split_metrics
from model.MultiTaskDPGNN import MultiTaskDPGNN
from train_multitask_dpgnn import bias_sparsity, sparsity

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA_STYLE = {0.0: ('#2a78d6', 'L2 only (α=0)'), 0.5: ('#eb6834', 'L1+L2 (α=0.5)'), 1.0: ('#1baf7a', 'L1 only (α=1)')}
TITLES = {'lcs': 'LCS', 'sw': 'Smith-Waterman', 'nw': 'Needleman-Wunsch'}


@torch.no_grad()
def evaluate(model, splits):
    return {s: {t: split_metrics([model(b, t).flatten() for b in bs], bs, t) for t in TASKS} for s, bs in splits.items()}


def load_splits(n_test=100):
    return {'val': batches_by_steps(torch.load(os.path.join(HERE, 'data/val_alignments.pt'), weights_only=False), 'cpu'),
            'test': batches_by_steps(torch.load(os.path.join(HERE, 'data/test_alignments.pt'),
                                                weights_only=False)[:n_test], 'cpu')}


def evaluate_config(d, splits):
    '''Summary row for the checkpoint directory `d` (checkpoints/multitask/<config>/seed_<s>).'''
    cfg = os.path.basename(os.path.dirname(d))
    with open(os.path.join(d, 'history.json')) as f:
        hist = json.load(f)
    model = MultiTaskDPGNN()
    model.load_state_dict(torch.load(os.path.join(d, 'best_model.pt'), map_location='cpu'))
    model.eval()
    a = hist['args']
    ev = evaluate(model, splits)
    return {'config': cfg, 'reg': a['reg'], 'l1_ratio': a['l1_ratio'], 'weight_decay': a['weight_decay'],
            'reg_bias': a.get('reg_bias', False), 'epochs_done': len(hist['val']), 'best_epoch': hist['best_epoch'],
            **ev, 'mean_val_acc': float(np.mean([ev['val'][t]['acc'] for t in TASKS])),
            'mean_test_acc': float(np.mean([ev['test'][t]['acc'] for t in TASKS])),
            'sparsity_1e-3': sparsity(model, 1e-3), 'sparsity_1e-2': sparsity(model, 1e-2),
            'bias_sparsity_1e-2': bias_sparsity(model, 1e-2)}


def passes(r, baseline):
    '''Selection criterion: within 0.5 pt of the baseline's val accuracy on every task, >= its mean test accuracy.'''
    return (all(r['val'][t]['acc'] >= baseline['val'][t]['acc'] - 0.005 for t in TASKS)
            and r['mean_test_acc'] >= baseline['mean_test_acc'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_test', type=int, default=100)
    parser.add_argument('--out_dir', default=HERE, help='where metrics/ and figures/ are written')
    args = parser.parse_args()
    splits = load_splits(args.n_test)
    rows = []
    for d in sorted(glob.glob(os.path.join(HERE, f'checkpoints/multitask/*/seed_{args.seed}'))):
        cfg = os.path.basename(os.path.dirname(d))
        if cfg.startswith('_') or '_wb' in cfg or not os.path.exists(os.path.join(d, 'best_model.pt')):
            continue  # '_wb' (bias-penalty) configs: sweep_multitask_bias.py
        rows.append(evaluate_config(d, splits))
    rows.sort(key=lambda r: (r['reg'] > 0, r['reg'], r['l1_ratio'], r['weight_decay']))

    head = f"{'config':16s} {'ep':>4s} " + ' '.join(f'{t + " val/test acc":>18s}' for t in TASKS) + \
           f" {'mean test':>9s} {'sp<1e-2':>8s} {'sp<1e-3':>8s}"
    print(head)
    for r in rows:
        print(f"{r['config']:16s} {r['epochs_done']:4d} " +
              ' '.join(f"{r['val'][t]['acc']:8.4f}/{r['test'][t]['acc']:.4f}  " for t in TASKS) +
              f" {r['mean_test_acc']:9.4f} {r['sparsity_1e-2']:8.3f} {r['sparsity_1e-3']:8.3f}")

    base = [r for r in rows if r['reg'] == 0]
    baseline = max(base, key=lambda r: r['mean_val_acc'])
    ok = [r for r in rows if r['reg'] > 0 and passes(r, baseline)]
    if ok:
        chosen = max(ok, key=lambda r: (r['sparsity_1e-2'], r['mean_test_acc']))
        rule = 'sparsest config within 0.5 pt of the baseline on every task (val) and >= baseline mean test acc'
    elif any(r['reg'] >= 1e-5 for r in rows):
        chosen = max([r for r in rows if r['reg'] >= 1e-5], key=lambda r: r['mean_test_acc'])
        rule = 'fallback: best mean test accuracy among lambda >= 1e-5'
    else:
        chosen = baseline
        rule = 'fallback: no regularized configuration found; using the baseline'
    print(f"\nbaseline (best lambda=0): {baseline['config']}; chosen: {chosen['config']} ({rule})")
    os.makedirs(os.path.join(args.out_dir, 'metrics'), exist_ok=True)
    with open(os.path.join(args.out_dir, f'metrics/multitask_sweep_seed{args.seed}.json'), 'w') as f:
        json.dump({'rows': rows, 'chosen': chosen['config'], 'baseline': baseline['config'], 'rule': rule}, f, indent=1)

    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e5e5e2', 'grid.linewidth': 0.6})
    fig, axes = plt.subplots(2, len(TASKS) + 1, figsize=(3 * (len(TASKS) + 1), 5.2), constrained_layout=True)
    panels = [[(lambda r, t=t: r['val'][t]['acc'], f'{TITLES[t]}: val acc') for t in TASKS] +
              [(lambda r: r['sparsity_1e-2'], 'Processor weights |w| < 1e-2')],
              [(lambda r, t=t: r['test'][t]['acc'], f'{TITLES[t]}: test acc (OOD)') for t in TASKS] +
              [(lambda r: r['mean_test_acc'], 'Mean test acc over tasks')]]
    for i, row_panels in enumerate(panels):
        for j, (fn, title) in enumerate(row_panels):
            ax = axes[i, j]
            for alpha, (color, label) in ALPHA_STYLE.items():
                rs = sorted([r for r in rows if r['reg'] > 0 and r['l1_ratio'] == alpha], key=lambda r: r['reg'])
                if rs:
                    ax.plot([r['reg'] for r in rs], [fn(r) for r in rs], marker='o', ms=4, lw=1.5, color=color,
                            label=label)
            for r, ls in zip(base, ['--', ':']):
                ax.axhline(fn(r), color='#52514e', lw=1, ls=ls,
                           label=f"λ=0, AdamW wd={r['weight_decay']:g}")
            ax.set_xscale('log')
            ax.set_title(title)
            if i == 1:
                ax.set_xlabel('λ')
    axes[0, 0].legend(frameon=False, fontsize=6)
    fig.suptitle(f'Multi-task DPGNN elastic-net sweep (seed {args.seed}); chosen: {chosen["config"]}')
    os.makedirs(os.path.join(args.out_dir, 'figures'), exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(args.out_dir, f'figures/multitask_sweep.{ext}'), dpi=130)


if __name__ == '__main__':
    main()
