'''
Which task circuits contain the DFS block's last-layer edges (seed 0, EAP-IG, zero corruption, zero ablation,
K = 10000 by default; greedy circuits with connectors, as in task_overlap.py). The DFS-block counterpart of
plot_edge_attr_raster.py.

Columns are the edges of c1.lins.0 -> c1.lins.1 (convs.1.nn.lins.0 -> convs.1.nn.lins.1, the hidden state the
decoders read) in the union of the three DFS-block circuits (DFS, articulation points, bridges); rows are the seven
tasks, DFS block first. A filled cell means the task's circuit contains the edge. Columns are sorted by how many
DFS-block circuits contain the edge (3, 2, 1), then by the strip above: how strongly the DFS-block decoders read
the edge's head unit (column norm of the decoder weights over that hidden dimension, all heads including hints,
summed over the three tasks; task_overlap.decoder_profile).

Writes figures/dfs_block_membership_seed{seed}_{method}.{png,pdf}.

    python plot_dfs_block_raster.py [--method EAP-IG] [--seed 0] [--K 10000]
'''
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from common import build_graph, build_model, p
from incremental_circuits import EdgeIndex
from plot_results import TITLES, save
from task_overlap import D, T, circuits, decoder_profile, idx, module

MODULE = 'c1.lins.0 → c1.lins.1'
MEMBER = ['#aec7e8', '#1f77b4']  # membership colour: other tasks (light blue), block tasks (blue)
ROWS = T  # the task order of the other figures (BFS first)
BLOCK = [ROWS.index(t) for t in D]  # DFS-block rows, labelled in bold
GROUPS = [(3, 'all 3'), (2, '2'), (1, '1')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='EAP-IG')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--K', type=int, default=10000)
    args = ap.parse_args()
    model = build_model(args.seed, torch.device('cpu'))
    G = build_graph(model)
    C = circuits(G, EdgeIndex(G), p('orders', f'zero_seed{args.seed}.pt'), args.method, args.K, True)

    edges = sorted({e for t in D for e in C[t] if module(e) == MODULE})
    read = sum(decoder_profile(model, t, outputs_only=False) for t in D)  # [128], per hidden unit
    M = np.array([[e in C[t] for e in edges] for t in ROWS], dtype=float)
    n_block = M[BLOCK].sum(0)
    strength = np.array([read[idx(e[1])] for e in edges])
    order = np.lexsort((-strength, -n_block))
    M, n_block, strength = M[:, order], n_block[order], strength[order]

    fig, (top, ax) = plt.subplots(2, 1, figsize=(13, 4.4), sharex=True, constrained_layout=True,
                                  gridspec_kw={'height_ratios': [1, 3.2]})
    top.bar(np.arange(len(edges)), strength, width=1.0, color='0.45')
    top.set_xlim(-0.5, len(edges) - 0.5)
    top.spines[['top', 'right']].set_visible(False)
    top.set_ylabel('decoder\nread', fontsize=11)
    top.tick_params(labelsize=10, axis='y')
    top.tick_params(axis='x', length=0, labelbottom=False)

    shade = M * np.where(np.isin(np.arange(len(ROWS)), BLOCK), 2, 1)[:, None]  # 0 absent, 1 other, 2 block
    ax.imshow(shade, aspect='auto', interpolation='nearest', cmap=ListedColormap(['white'] + MEMBER), vmin=0, vmax=2)
    ax.set_yticks(range(len(ROWS)), [TITLES[t] for t in ROWS])
    for i in BLOCK:
        ax.get_yticklabels()[i].set_fontweight('bold')
    ax.set_yticks(np.arange(len(ROWS) + 1) - 0.5, minor=True)
    ax.grid(axis='y', which='minor', color='0.85', lw=0.6)
    ax.tick_params(axis='y', which='minor', length=0)
    bounds, ticks, labels = [0], [], []
    for n, name in GROUPS:
        size = int((n_block == n).sum())
        if size:
            ticks.append(bounds[-1] + size / 2 - 0.5)
            labels.append(f'{name}\n({size})')
            bounds.append(bounds[-1] + size)
    for b in bounds[1:-1]:
        for a in (ax, top):
            a.axvline(b - 0.5, color='black', lw=0.8, ls='--')
    ax.set_xticks(ticks, labels, fontsize=10)
    ax.tick_params(axis='x', length=0)
    ax.set_xlabel('in how many DFS-block circuits (number of edges)', fontsize=11)
    save(fig, f'dfs_block_membership_seed{args.seed}_{args.method}')  # not *_seed0: that routes to per_seed/

    all3 = M[:, n_block == 3]
    others = np.delete(all3, BLOCK, axis=0).any(0)
    print(f'{len(edges)} edges; in all 3: {all3.shape[1]}, of which in some other task: {int(others.sum())}; '
          f'other-task row fill of the all-3 group: ' +
          ', '.join(f'{TITLES[t]} {all3[i].mean():.2f}' for i, t in enumerate(ROWS) if t not in D))
    for n, name in GROUPS:
        print(f'mean decoder read, {name}: {strength[n_block == n].mean():.3f}')


if __name__ == '__main__':
    main()
