'''
Which task circuits contain each edge_attr edge (seed 0, EAP-IG, zero corruption, zero ablation, K = 10000 by
default; greedy circuits with connectors, as in task_overlap.py).

One panel per layer: edge_attr -> convs.0.lin (384 edges) and edge_attr -> convs.1.lin (128 edges). Columns are
all the layer's edge_attr edges (one per unit edge_attr writes into), rows the seven tasks (weighted first);
a filled cell means the task's circuit contains the edge. Columns are sorted by how many of the three weighted
circuits contain the edge (3, 2, 1, none), then by |edge_attr weight| into the unit, which the strip above shows.

Writes figures/edge_attr_membership_seed{seed}_{method}.{png,pdf}.

    python plot_edge_attr_raster.py [--method EAP-IG] [--seed 0] [--K 10000]
'''
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from common import build_graph, build_model, p
from incremental_circuits import EdgeIndex
from plot_results import TITLES, save
from task_overlap import T, W, circuits, idx, pref

MEMBER = ['#aec7e8', '#1f77b4']  # membership colour: other tasks (light blue), block tasks (blue)
ROWS = T  # the task order of the other figures (BFS first)
BLOCK = [ROWS.index(t) for t in W]  # weighted rows, labelled in bold
LAYERS = [('convs.0.lin', 0), ('convs.1.lin', 1)]
GROUPS = [(3, 'all 3'), (2, '2'), (1, '1'), (0, 'none')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='EAP-IG')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--K', type=int, default=10000)
    args = ap.parse_args()
    model = build_model(args.seed, torch.device('cpu'))
    G = build_graph(model)
    C = circuits(G, EdgeIndex(G), p('orders', f'zero_seed{args.seed}.pt'), args.method, args.K, True)

    n_units = [model.processor.convs[k].lin.weight.shape[0] for _, k in LAYERS]
    fig, axes = plt.subplots(2, 2, figsize=(13, 4.6), sharey='row', constrained_layout=True,
                             gridspec_kw={'width_ratios': n_units, 'height_ratios': [1, 3.2]})
    for col, (head, k) in enumerate(LAYERS):
        edges = sorted((e for e in G.edges if pref(e[0]) == 'edge_attr' and pref(e[1]) == head), key=lambda e: idx(e[1]))
        w = model.processor.convs[k].lin.weight.detach().abs().squeeze(1).numpy()
        M = np.array([[e in C[t] for e in edges] for t in ROWS], dtype=float)
        n_weighted = M[BLOCK].sum(0)
        weight = np.array([w[idx(e[1])] for e in edges])
        order = np.lexsort((-weight, -n_weighted))
        M, n_weighted, weight = M[:, order], n_weighted[order], weight[order]

        top, ax = axes[0, col], axes[1, col]
        top.bar(np.arange(len(edges)), weight, width=1.0, color='0.45')
        top.set_xlim(-0.5, len(edges) - 0.5)
        top.set_xticks([])
        top.spines[['top', 'right']].set_visible(False)
        top.set_title(f'edge_attr → {head} ({len(edges)} edges)', fontsize=12)
        top.tick_params(labelsize=10)
        if col == 0:
            top.set_ylabel('|weight|', fontsize=11)

        shade = M * np.where(np.isin(np.arange(len(ROWS)), BLOCK), 2, 1)[:, None]  # 0 absent, 1 other, 2 block
        ax.imshow(shade, aspect='auto', interpolation='nearest', cmap=ListedColormap(['white'] + MEMBER), vmin=0,
                  vmax=2)
        ax.set_yticks(range(len(ROWS)), [TITLES[t] for t in ROWS])
        if col == 0:  # the right panel shares the y axis and shows no labels
            for i in BLOCK:
                ax.get_yticklabels()[i].set_fontweight('bold')
        ax.set_yticks(np.arange(len(ROWS) + 1) - 0.5, minor=True)
        ax.grid(axis='y', which='minor', color='0.85', lw=0.6)
        ax.tick_params(axis='y', which='minor', length=0)
        bounds, ticks, labels, narrow = [0], [], [], []
        for n, name in GROUPS:
            size = int((n_weighted == n).sum())
            if size:
                ticks.append(bounds[-1] + size / 2 - 0.5)
                if size / len(edges) >= 0.12:
                    labels.append(f'{name}\n({size})')
                else:  # too narrow for the count: give it in the axis label
                    labels.append(name)
                    narrow.append(f'{name}: {size}')
                bounds.append(bounds[-1] + size)
        for b in bounds[1:-1]:
            for a in (ax, top):
                a.axvline(b - 0.5, color='black', lw=0.8, ls='--')
        ax.set_xticks(ticks, labels, fontsize=10)
        ax.tick_params(axis='x', length=0)
        ax.set_xlabel('in how many weighted circuits' + (f' ({", ".join(narrow)})' if narrow else ' (number of edges)'),
                      fontsize=11)
    save(fig, f'edge_attr_membership_seed{args.seed}_{args.method}')  # not *_seed0: that routes to per_seed/


if __name__ == '__main__':
    main()
