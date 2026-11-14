'''
Summarize the LCS elastic-net sweep: evaluate each best_model.pt on val / test,
report weight sparsity, pick a configuration, and plot accuracy & sparsity vs reg.

    python summarize_lcs_sweep.py [--seed 0]
'''
import argparse
import glob
import json
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
from DPGNNComputationGraph import load_dpgnn  # noqa: E402
from train_dpgnn_reg import evaluate, sparsity  # noqa: E402

ALPHA_COLORS = {0.0: '#2a78d6', 0.5: '#eb6834', 1.0: '#1baf7a'}
ALPHA_LABEL = {0.0: 'L2 only (α=0)', 0.5: 'L1+L2 (α=0.5)', 1.0: 'L1 only (α=1)'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n_test', type=int, default=100)
    args = parser.parse_args()
    val = torch.load(os.path.join(HERE, 'data/val_alignments.pt'), weights_only=False)
    test = torch.load(os.path.join(HERE, 'data/test_alignments.pt'), weights_only=False)[:args.n_test]

    rows = []
    for d in sorted(glob.glob(os.path.join(HERE, f'checkpoints/lcs_reg/*/seed_{args.seed}'))):
        cfg = os.path.basename(os.path.dirname(d))
        ck = os.path.join(d, 'best_model.pt')
        if not os.path.exists(ck):
            continue
        with open(os.path.join(d, 'history.json')) as f:
            hist = json.load(f)
        m = load_dpgnn(ck)
        a = hist['args']
        row = {'config': cfg, 'reg': a['reg'], 'l1_ratio': a['l1_ratio'], 'weight_decay': a['weight_decay'],
               'epochs_done': len(hist['val']), 'best_epoch': hist['best_epoch'],
               'val': evaluate(m, val, 'lcs'), 'test': evaluate(m, test, 'lcs'),
               'sparsity_1e-3': sparsity(m, 1e-3), 'sparsity_1e-2': sparsity(m, 1e-2),
               'proc_l1': float(sum(p.abs().sum() for n, p in m.processor.named_parameters() if n.endswith('weight')))}
        rows.append(row)

    rows.sort(key=lambda r: (r['weight_decay'] > 0, r['reg'], r['l1_ratio']))
    print(f"{'config':22s} {'ep':>4s} {'val_mse':>9s} {'val_acc':>8s} {'val_se':>7s} {'test_mse':>9s} {'test_acc':>8s} "
          f"{'test_se':>7s} {'sp<1e-3':>8s} {'sp<1e-2':>8s} {'procL1':>8s}")
    for r in rows:
        print(f"{r['config']:22s} {r['best_epoch']:4d} {r['val']['mse']:9.2e} {r['val']['cell_acc']:8.4f} "
              f"{r['val']['score_err']:7.3f} {r['test']['mse']:9.3g} {r['test']['cell_acc']:8.4f} {r['test']['score_err']:7.3f} "
              f"{r['sparsity_1e-3']:8.3f} {r['sparsity_1e-2']:8.3f} {r['proc_l1']:8.1f}")

    # selection rule
    base = [r for r in rows if r['reg'] == 0]
    base_acc = max(r['val']['cell_acc'] for r in base)
    # sparsest config that does not hurt accuracy in- or out-of-distribution
    ok = [r for r in rows if r['reg'] > 0 and r['val']['cell_acc'] >= base_acc - 0.001 and r['test']['cell_acc'] >= 0.99]
    if ok:
        chosen = max(ok, key=lambda r: (r['sparsity_1e-2'], r['val']['cell_acc']))
    else:
        chosen = max([r for r in rows if r['reg'] >= 1e-5], key=lambda r: r['val']['cell_acc'])
    baseline = max(base, key=lambda r: r['val']['cell_acc'])
    print(f"\nbest lambda=0 val acc {base_acc:.4f} ({baseline['config']}); chosen: {chosen['config']}")
    out = {'rows': rows, 'chosen': chosen['config'], 'baseline': baseline['config']}
    os.makedirs(os.path.join(HERE, 'metrics'), exist_ok=True)
    with open(os.path.join(HERE, f'metrics/lcs_sweep_seed{args.seed}.json'), 'w') as f:
        json.dump(out, f, indent=1)

    # figure
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e5e5e2', 'grid.linewidth': 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), constrained_layout=True)
    panels = [(lambda r: r['val']['cell_acc'], 'Val cell accuracy (len 2-10)'),
              (lambda r: r['test']['cell_acc'], 'Test cell accuracy (len 10-30)'),
              (lambda r: r['sparsity_1e-2'], 'Processor weights with |w| < 1e-2')]
    for ax, (fn, title) in zip(axes, panels):
        for alpha, c in ALPHA_COLORS.items():
            rs = sorted([r for r in rows if r['reg'] > 0 and r['l1_ratio'] == alpha], key=lambda r: r['reg'])
            if rs:
                ax.plot([r['reg'] for r in rs], [fn(r) for r in rs], marker='o', ms=4, lw=1.6, color=c,
                        label=ALPHA_LABEL[alpha])
        for r, ls in zip(base, ['--', ':']):
            ax.axhline(fn(r), color='#52514e', lw=1, ls=ls,
                       label='λ=0, AdamW wd=0.01' if r['weight_decay'] > 0 else 'λ=0, no decay')
        ax.set_xscale('log')
        ax.set_xlabel('Regularization strength λ')
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f'LCS DPGNN elastic-net sweep (seed {args.seed}, best-val checkpoint)')
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(HERE, 'figures/lcs_sweep.pdf'))
    fig.savefig(os.path.join(HERE, 'figures/lcs_sweep.png'), dpi=130)


if __name__ == '__main__':
    main()
