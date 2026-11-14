'''
Plot pilot circuit-discovery results (metrics/*.json -> figures/*.pdf) and print a summary.

For each (supervision, corruption) group, metrics are averaged over available seeds
(shaded band = min/max over seeds).
'''
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_EDGES = 12448
COLORS = {'weight_grad': '#2a78d6', 'EAP': '#eb6834', 'EAP-std': '#1baf7a', 'EAP-IG': '#eda100', 'weight': '#e87ba4'}
MARKERS = {'weight_grad': 'o', 'EAP': 's', 'EAP-std': '^', 'EAP-IG': 'D', 'weight': 'v'}
PANELS = [
    (('circuit', 'agreement'), 'Circuit agreement w/ model\n(1 - Fid$^-$, higher better)'),
    (('ablate', 'agreement'), 'Ablated agreement w/ model\n(1 - Fid$^+$, lower better)'),
    (('char_score',), 'Characterization score'),
    (('circuit', 'cell_acc'), 'Circuit cell accuracy\n(|pred - H| < 0.5)'),
]

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e5e5e2', 'grid.linewidth': 0.6,
                     'axes.edgecolor': '#8a8984', 'axes.labelcolor': '#0b0b0b',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e'})


def get(entry, path):
    for p in path:
        entry = entry[p]
    return entry


def load_groups():
    groups = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(HERE, 'metrics', '*.json'))):
        m = re.match(r'(.+)_seed(\d+)_(gap|random)\.json', os.path.basename(f))
        if m:
            with open(f) as fh:
                groups[(m.group(1), m.group(3))][int(m.group(2))] = json.load(fh)
    return groups


def plot_group(key, runs, split):
    sup, corr = key
    any_run = next(iter(runs.values()))
    methods = any_run['args']['methods']
    Ks = any_run['args']['Ks']
    x = np.array(Ks) / N_EDGES
    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.0 * len(PANELS), 2.8), constrained_layout=True)
    for ax, (path, title) in zip(axes, PANELS):
        for meth in methods:
            Y = np.array([[get(r['circuits'][f'{meth}|{K}'][split], path) for K in Ks] for r in runs.values()])
            ax.plot(x, Y.mean(0), color=COLORS[meth], marker=MARKERS[meth], ms=4, lw=1.6, label=meth)
            if len(runs) > 1:
                ax.fill_between(x, Y.min(0), Y.max(0), color=COLORS[meth], alpha=0.12, lw=0)
        if path[-1] in ('agreement', 'cell_acc'):
            ref = np.mean([r['model'][split]['cell_acc'] for r in runs.values()]) if path[-1] == 'cell_acc' else 1.0
            if path != ('ablate', 'agreement'):
                ax.axhline(ref, color='#52514e', lw=1, ls='--')
        ax.set_title(title)
        ax.set_xlabel('Circuit size (fraction of edges)')
        ax.set_ylim(-0.02, 1.02)
    axes[0].legend(frameon=False, loc='upper left')
    split_name = 'val (len 2-10, ID)' if split == 'val' else 'test (len 10-30, OOD)'
    title = f'DPGNN Smith-Waterman: {sup} supervision' if sup in ('full', 'partial') else f'DPGNN {sup}'
    fig.suptitle(f'{title}, {corr} corruption, {split_name}, seeds {sorted(runs)}')
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    out = os.path.join(HERE, 'figures', f'circuit_metrics_vs_K_{sup}_{corr}_{split}.pdf')
    fig.savefig(out)
    fig.savefig(out.replace('.pdf', '.png'), dpi=130)
    plt.close(fig)
    return out


def plot_jaccard(key, runs, Ks_show=(1000, 4000, 8000)):
    sup, corr = key
    any_run = next(iter(runs.values()))
    methods = any_run['args']['methods']
    Ks_show = [K for K in Ks_show if K in any_run['args']['Ks']]
    fig, axes = plt.subplots(1, len(Ks_show), figsize=(3.2 * len(Ks_show), 3.0), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, K in zip(axes, Ks_show):
        M = np.eye(len(methods))
        for i, a in enumerate(methods):
            for j, b in enumerate(methods):
                if i < j:
                    v = np.mean([r['jaccard'][f'{a}|{b}|{K}']['jaccard'] for r in runs.values()])
                    M[i, j] = M[j, i] = v
        ax.imshow(M, vmin=0, vmax=1, cmap='Blues')
        for i in range(len(methods)):
            for j in range(len(methods)):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=8,
                        color='white' if M[i, j] > 0.6 else '#0b0b0b')
        ax.set_xticks(range(len(methods)), methods, rotation=30)
        ax.set_yticks(range(len(methods)), methods)
        ax.grid(False)
        ax.set_title(f'K = {K} ({K / N_EDGES:.0%} of edges)')
    fig.suptitle(f'Jaccard index between circuits ({sup}, {corr}; mean over seeds)')
    out = os.path.join(HERE, 'figures', f'jaccard_{sup}_{corr}.pdf')
    fig.savefig(out)
    fig.savefig(out.replace('.pdf', '.png'), dpi=130)
    plt.close(fig)


def summary(groups):
    for key, runs in sorted(groups.items()):
        print(f'\n=== {key} seeds={sorted(runs)}')
        for s, r in sorted(runs.items()):
            print(f"  seed {s} model: val acc={r['model']['val']['cell_acc']:.3f} mse={r['model']['val']['mse']:.3f} | "
                  f"test acc={r['model']['test']['cell_acc']:.3f} mse={r['model']['test']['mse']:.2f}")
        any_run = next(iter(runs.values()))
        for split in ['val', 'test']:
            print(f'  [{split}] best characterization score per method (mean over seeds):')
            for meth in any_run['args']['methods']:
                best = max(((np.mean([r['circuits'][f'{meth}|{K}'][split]['char_score'] for r in runs.values()]), K)
                            for K in any_run['args']['Ks']))
                # smallest K at which circuit agreement >= 0.9
                k90 = next((K for K in any_run['args']['Ks']
                            if np.mean([r['circuits'][f'{meth}|{K}'][split]['circuit']['agreement']
                                        for r in runs.values()]) >= 0.9), None)
                print(f'    {meth:12s} char={best[0]:.3f} @K={best[1]:5d}   min K w/ circuit agreement>=0.9: {k90}')


def plot_compare(groups, names, corr, split, methods=('EAP', 'EAP-IG', 'weight')):
    """Overlay two model groups (e.g. regularized vs baseline): circuit / ablated agreement vs K."""
    styles = dict(zip(names, ['-', '--']))
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), constrained_layout=True)
    for name in names:
        runs = groups[(name, corr)]
        r0 = next(iter(runs.values()))
        Ks = r0['args']['Ks']
        x = np.array(Ks) / N_EDGES
        for meth in methods:
            if f'{meth}|{Ks[0]}' not in r0['circuits']:
                continue
            for ax, path in zip(axes, [('circuit', 'agreement'), ('ablate', 'agreement'), ('char_score',)]):
                Y = np.array([[get(r['circuits'][f'{meth}|{K}'][split], path) for K in Ks] for r in runs.values()])
                ax.plot(x, Y.mean(0), color=COLORS[meth], ls=styles[name], marker=MARKERS[meth], ms=3.5, lw=1.5,
                        label=f'{meth} ({name})')
    for ax, t in zip(axes, ['Circuit agreement (1 - Fid$^-$)', 'Ablated agreement (1 - Fid$^+$)', 'Characterization score']):
        ax.set_title(t)
        ax.set_xlabel('Circuit size (fraction of edges)')
        ax.set_xscale('log')
        ax.set_ylim(-0.02, 1.02)
    axes[0].legend(frameon=False, fontsize=6.5)
    fig.suptitle(f'{names[0]} (solid) vs {names[1]} (dashed): {corr} corruption, {split}')
    out = os.path.join(HERE, 'figures', f'compare_{names[0]}_vs_{names[1]}_{corr}_{split}.pdf')
    fig.savefig(out)
    fig.savefig(out.replace('.pdf', '.png'), dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--compare', nargs=2, default=None, help='two run names to overlay, e.g. lcs_lam1e-4_a1 lcs_lam0_a0')
    cli = ap.parse_args()
    groups = load_groups()
    if cli.compare:
        for corr in ['gap', 'random']:
            if all((n, corr) in groups for n in cli.compare):
                for split in ['val', 'test']:
                    plot_compare(groups, cli.compare, corr, split)
    for key, runs in groups.items():
        for split in ['val', 'test']:
            plot_group(key, runs, split)
        plot_jaccard(key, runs)
    summary(groups)
