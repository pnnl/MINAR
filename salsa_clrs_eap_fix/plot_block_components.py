'''
Overlap of the task circuits within the two blocks, by model component (seed 0, zero corruption, zero ablation,
K = 10000, greedy circuits with connectors; see task_overlap.py for the block analysis over seeds).

For each block (weighted = Dijkstra, Prim, Bellman-Ford; DFS block = DFS, articulation points, bridges) and each
component (the six weight modules of the processor and edge_attr inputs), the union of the block's three circuits
is split by how many of the three contain an edge:
  in all 3, and in no circuit of the other four tasks (block-only)
  in all 3, and in some other task's circuit too
  in 2 of the 3
  in 1 of the 3
The bars are fractions of the union, so the two "all 3" segments together are the three-way Jaccard of the block.
Right of each bar: union size, and the mean pairwise Jaccard within the block vs across blocks (weighted x DFS).

Writes figures/block_overlap_by_component_seed0.{png,pdf} and results/block_overlap_by_component_seed0.md.

    python plot_block_components.py [--methods EAP-IG EAP weight_grad] [--seed 0] [--K 10000]
'''
import argparse
import itertools

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import build_graph, build_model, p
from incremental_circuits import EdgeIndex
from plot_results import LABEL
from task_overlap import D, MODULES, T, W, circuits, jac, module

BLOCKS = [('Weighted block (Dijkstra, Prim, Bellman-Ford)', W), ('DFS block (DFS, Art. Pts., Bridges)', D)]
COMPONENTS = list(MODULES.values())  # input side first
SEGMENTS = [('in all 3, block-only', '#0d366b'), ('in all 3, also in other tasks', '#256abf'),
            ('in 2 of 3', '#5598e7'), ('in 1 of 3', '#86b6ef')]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def fmt(x, digits=2):
    return '  –' if np.isnan(x) else f'{x:.{digits}f}'


def breakdown(C, block):
    others = set().union(*(C[t] for t in T if t not in block))
    out = {}
    for comp in COMPONENTS:
        sub = {t: {e for e in C[t] if module(e) == comp} for t in T}
        union = set().union(*(sub[t] for t in block))
        count = {e: sum(e in sub[t] for t in block) for e in union}
        all3 = {e for e, c in count.items() if c == 3}
        cross_block = D if block is W else W
        out[comp] = {
            'union': len(union),
            'counts': [len(all3 - others), len(all3 & others),
                       sum(c == 2 for c in count.values()), sum(c == 1 for c in count.values())],
            'within': np.nan if not union else np.nanmean([jac(sub[a], sub[b]) for a, b in itertools.combinations(block, 2)]),
            'across': np.nan if not any(sub[t] for t in cross_block) else
            np.nanmean([jac(sub[a], sub[b]) for a in block for b in cross_block]),  # nan: other block has none
        }
    return out


def plot(res, methods, seed, K):
    fig, axes = plt.subplots(len(methods), 2, figsize=(11, 2.3 * len(methods) + 1.0), sharex=True, squeeze=False)
    y = np.arange(len(COMPONENTS))[::-1]
    for i, m in enumerate(methods):
        for j, (title, block) in enumerate(BLOCKS):
            ax = axes[i, j]
            b = res[m][j]
            left = np.zeros(len(COMPONENTS))
            for k, (name, color) in enumerate(SEGMENTS):
                frac = np.array([b[c]['counts'][k] / b[c]['union'] if b[c]['union'] else 0 for c in COMPONENTS])
                ax.barh(y, frac, left=left, height=0.68, color=color, edgecolor='white', linewidth=1.5,
                        label=name if i == 0 and j == 0 else None)
                left += frac
            for yy, c in zip(y, COMPONENTS):
                if b[c]['union'] == 0:
                    ax.text(0.01, yy, 'no edges (unweighted tasks)', va='center', fontsize=8, color=MUTED)
                else:
                    ax.text(1.02, yy, f"{b[c]['union']:>5}   {b[c]['within']:.2f} / {fmt(b[c]['across'])}",
                            va='center', fontsize=8, color=INK, family='monospace')
            ax.set_xlim(0, 1)
            ax.set_yticks(y, COMPONENTS if j == 0 else [''] * len(COMPONENTS), fontsize=8.5)
            ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.5', '0.75', '1'])
            ax.grid(axis='x', color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ['top', 'right', 'left']:
                ax.spines[s].set_visible(False)
            ax.spines['bottom'].set_color(MUTED)
            if i == 0:
                ax.set_title(title, fontsize=10, fontweight='bold', color=INK, loc='left', pad=18)
                ax.text(1.02, len(COMPONENTS) - 0.45, '  union   J within / across', fontsize=7.5, color=MUTED,
                        family='monospace', transform=ax.transData)
            if j == 0:
                ax.set_ylabel(LABEL[m], fontsize=10, fontweight='bold', color=INK, labelpad=10)
    fig.supxlabel("Fraction of the component's edges in the union of the block's three circuits", color=INK,
                  fontsize=9.5, y=0.045)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f'Circuit overlap within each block, by model component (seed {seed}, zero corruption, '
                 f'zero ablation, K = {K})', x=0.01, ha='left', fontsize=11, fontweight='bold', color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98), w_pad=1)
    stem = p('figures', f'block_overlap_by_component_seed{seed}')
    fig.savefig(stem + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(stem + '.pdf', bbox_inches='tight')
    plt.close(fig)


def table(res, methods, seed, K):
    L = [f'# Circuit overlap within each block, by model component (seed {seed}, zero corruption, zero ablation, '
         f'K = {K})', '',
         'Edges in the union of a block\'s three circuits, by how many of the three contain them. Block-only = in '
         'all three and in no circuit of the other four tasks. J = mean pairwise Jaccard within the block / '
         'across blocks (weighted x DFS). `python plot_block_components.py`, figure '
         f'`figures/block_overlap_by_component_seed{seed}`.', '']
    for m in methods:
        for j, (title, _) in enumerate(BLOCKS):
            L += [f'## {LABEL[m]}: {title}', '',
                  '| component | union | ' + ' | '.join(n for n, _ in SEGMENTS) + ' | J within | J across |',
                  '|---' * (len(SEGMENTS) + 4) + '|']
            for c in COMPONENTS:
                b = res[m][j][c]
                if b['union'] == 0:
                    continue
                L.append(f"| {c} | {b['union']} | " + ' | '.join(f"{n} ({n / b['union']:.2f})" for n in b['counts'])
                         + f" | {b['within']:.3f} | {fmt(b['across'], 3)} |")
            L.append('')
    with open(p('results', f'block_overlap_by_component_seed{seed}.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L).encode('ascii', 'replace').decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=['EAP-IG', 'EAP', 'weight_grad'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--K', type=int, default=10000)
    args = ap.parse_args()
    model = build_model(args.seed, torch.device('cpu'))
    G = build_graph(model)
    E = EdgeIndex(G)
    res = {}
    for m in args.methods:
        C = circuits(G, E, p('orders', f'zero_seed{args.seed}.pt'), m, args.K, True)
        res[m] = [breakdown(C, block) for _, block in BLOCKS]
    plot(res, args.methods, args.seed, args.K)
    table(res, args.methods, args.seed, args.K)


if __name__ == '__main__':
    main()
