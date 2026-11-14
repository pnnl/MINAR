'''
Block structure of the overlap between task circuits (zero corruption, K = 10000, greedy, connectors):
a weighted block (Dijkstra, Prim, Bellman-Ford) and a DFS block (DFS, articulation points, bridges), with
BFS apart. Tests what the shared edges sit on:

  - circuit edge Jaccard per task pair, now and before addition edges became connectors
    (backup_addition_edges_ranked/orders, MINAR mode), and per processor module
  - which nodes the circuits use (input, layer-0 output, hidden output)
  - edges in all three circuits of one block and in no circuit of the other tasks ("block-only" edges):
    module composition, and whether their tails are the units edge_attr writes into (convs.*.lin)
  - training hints: Jaccard of the hint-name sets of two tasks (salsaclrs specs), and a least-squares fit
    of pair overlap on hint overlap and "both tasks weighted" over the 21 pairs
  - decoders / encoders: Spearman correlation between tasks of the decoder column norm over the hidden
    dims (all heads, or output heads only) and of |pos encoder weight| over the x_in dims

Writes results/task_overlap_summary.md and figures/task_overlap_vs_hints.{png,pdf}.

    python task_overlap.py [--methods EAP-IG EAP weight_grad] [--K 10000]
'''
import argparse
import itertools
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from common import algorithms, build_graph, build_model, p
from incremental_circuits import EdgeIndex, IncrementalCircuit
from plot_results import LABEL, TITLES, save
from salsaclrs import specs  # on the path via common

T = algorithms
W = ['dijkstra', 'mst_prim', 'bellman_ford']
D = ['dfs', 'articulation_points', 'bridges']
SEEDS = [0, 1, 2]
GROUPS = {'within weighted': list(itertools.combinations(W, 2)),
          'within DFS block': list(itertools.combinations(D, 2)),
          'weighted x DFS block': [(a, b) for a in W for b in D],
          'BFS x others': [('bfs', t) for t in T if t != 'bfs']}
MODULES = {('edge_attr', 'convs.0.lin'): 'edge_attr → convs.0.lin', ('edge_attr', 'convs.1.lin'): 'edge_attr → convs.1.lin',
           ('input', 'convs.0.nn.lins.0'): 'input → c0.lins.0', ('convs.0.nn.lins.0', 'convs.0.nn.lins.1'): 'c0.lins.0 → c0.lins.1',
           ('convs.0.nn.lins.1', 'convs.1.nn.lins.0'): 'c0.lins.1 → c1.lins.0',
           ('convs.1.nn.lins.0', 'convs.1.nn.lins.1'): 'c1.lins.0 → c1.lins.1'}
PROCESSOR = [m for m in MODULES.values() if not m.startswith('edge_attr')]
NODE_SETS = [('input', 0, 'input nodes (input.*)'), ('convs.0.nn.lins.1', 1, 'layer-0 outputs (convs.0.nn.lins.1.*)'),
             ('convs.1.nn.lins.1', 1, 'hidden outputs (convs.1.nn.lins.1.*)')]
SHORT = {'bfs': 'BFS', 'dfs': 'DFS', 'dijkstra': 'Dijk', 'mst_prim': 'Prim', 'bellman_ford': 'B-F',
         'articulation_points': 'AP', 'bridges': 'Brid'}


def pref(v):
    head, _, tail = v.rpartition('.')
    return head if tail.isdigit() else v


def idx(v):
    return int(v.rpartition('.')[2])


def module(e):
    return MODULES.get((pref(e[0]), pref(e[1])), 'other')


def jac(a, b):
    return len(a & b) / len(a | b) if a | b else np.nan


def pair_matrix(fn):
    return np.array([[np.nan if a == b else fn(a, b) for b in T] for a in T])


def group_means(M):
    pos = {t: i for i, t in enumerate(T)}
    return {g: float(np.nanmean([M[pos[a], pos[b]] for a, b in pairs])) for g, pairs in GROUPS.items()}


def md_matrix(M, fmt='{:.2f}'):
    L = ['| | ' + ' | '.join(SHORT[t] for t in T) + ' |', '|---' * (len(T) + 1) + '|']
    for i, a in enumerate(T):
        L.append(f'| {SHORT[a]} | ' + ' | '.join('–' if i == j else fmt.format(M[i, j]) for j in range(len(T))) + ' |')
    return L


def md_groups(rows):
    '''rows: [(label, {group: value})]'''
    L = ['| | ' + ' | '.join(GROUPS) + ' |', '|---' * (len(GROUPS) + 1) + '|']
    for label, g in rows:
        L.append(f'| {label} | ' + ' | '.join(f'{g[k]:.3f}' for k in GROUPS) + ' |')
    return L


def circuits(G, E, path, method, K, connectors):
    edges = list(G.edges)
    cache = torch.load(path, weights_only=False)
    return {t: IncrementalCircuit(G, [edges[i] for i in cache[f'{method}_{t}'].tolist()], E,
                                  connectors=connectors).advance(K).active for t in T}


def decoder_profile(model, task, outputs_only):
    '''Column-norm sum over the hidden half (dims 128..255) of the decoder input, per head.'''
    tot = np.zeros(128)
    for name, prm in model.decoders[task].named_parameters():
        head = name.split('.')[1]  # hint heads drop the `_h` suffix of the spec name
        if name.endswith('weight') and not (outputs_only and specs.SPECS[task].get(head, ('hint',))[0] != 'output'):
            tot += prm.detach().abs().numpy()[:, 128:256].sum(0)
    return tot


def analyse(method, K):
    acc = defaultdict(list)
    for seed in SEEDS:
        model = build_model(seed, torch.device('cpu'))
        G = build_graph(model)
        E = EdgeIndex(G)
        C = circuits(G, E, p('orders', f'zero_seed{seed}.pt'), method, K, True)
        Cb = circuits(G, E, p('backup_addition_edges_ranked', 'orders', f'zero_seed{seed}.pt'), method, K, False)
        acc['edges'].append(pair_matrix(lambda a, b: jac(C[a], C[b])))
        acc['edges_pre'].append(pair_matrix(lambda a, b: jac(Cb[a], Cb[b])))
        no_ea = {t: {e for e in C[t] if pref(e[0]) != 'edge_attr'} for t in T}
        acc['edges_no_ea'].append(pair_matrix(lambda a, b: jac(no_ea[a], no_ea[b])))
        for m in PROCESSOR:
            sub = {t: {e for e in C[t] if module(e) == m} for t in T}
            acc[('module', m)].append(pair_matrix(lambda a, b: jac(sub[a], sub[b])))
        for mod, end, _ in NODE_SETS:
            ns = {t: {e[end] for e in C[t] if pref(e[end]) == mod} for t in T}
            acc[('nodes', mod)].append(pair_matrix(lambda a, b: jac(ns[a], ns[b])))
        for t in T:
            acc[('composition', t)].append(Counter(map(module, C[t])))
        # block-only edges
        others = lambda block: set().union(*(C[t] for t in T if t not in block))  # noqa: E731
        only = {'weighted': set.intersection(*(C[t] for t in W)) - others(W),
                'DFS block': set.intersection(*(C[t] for t in D)) - others(D)}
        w_lin = {'convs.0.lin → input': ('input', model.processor.convs[0].lin.weight),
                 'convs.1.lin → convs.0.nn.lins.1': ('convs.0.nn.lins.1', model.processor.convs[1].lin.weight)}
        for b, es in only.items():
            acc[('only_n', b)].append(len(es))
            acc[('only_mods', b)].append(Counter(map(module, es)))
            acc[('only_x_in', b)].append(sum(pref(u) == 'input' and idx(u) < 128 for u, _ in es))
            acc[('only_input', b)].append(sum(pref(u) == 'input' for u, _ in es))
            for name, (tail, w) in w_lin.items():
                wv = w.detach().abs().squeeze(1).numpy()
                cnt = np.bincount([idx(u) for u, _ in es if pref(u) == tail], minlength=len(wv))
                acc[('only_rho', b, name)].append(spearmanr(wv, cnt).correlation)
        # decoders and encoders
        for key, oo in [('dec_all', False), ('dec_out', True)]:
            prof = {t: decoder_profile(model, t, oo) for t in T}
            acc[key].append(pair_matrix(lambda a, b: spearmanr(prof[a], prof[b]).correlation))
        enc = {t: model.encoders[t].encoder['pos'].lin.weight.detach().abs().squeeze(1).numpy() for t in T}
        acc['enc'].append(pair_matrix(lambda a, b: spearmanr(enc[a], enc[b]).correlation))
        print(f'[{method}] seed {seed} done', flush=True)
    return acc


def hint_matrix():
    hints = {t: {k for k, v in specs.SPECS[t].items() if v[0] == 'hint'} for t in T}
    return hints, pair_matrix(lambda a, b: jac(hints[a], hints[b]))


def pair_fit(E, H):
    '''Least squares of pair overlap on [1, hint Jaccard, both weighted] over the 21 pairs.'''
    pairs = list(itertools.combinations(range(len(T)), 2))
    y = np.array([E[i, j] for i, j in pairs])
    h = np.array([H[i, j] for i, j in pairs])
    w = np.array([float(T[i] in W and T[j] in W) for i, j in pairs])

    def r2(X):
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum(), b, X @ b
    one = np.ones_like(y)
    full = r2(np.column_stack([one, h, w]))
    return {'pairs': pairs, 'y': y, 'h': h, 'w': w, 'r2_hint': r2(np.column_stack([one, h]))[0],
            'r2_weighted': r2(np.column_stack([one, w]))[0], 'r2_both': full[0], 'coef': full[1], 'fit': full[2],
            'spearman': spearmanr(y, h).correlation, 'pearson': float(np.corrcoef(y, h)[0, 1])}


def figure(fits, methods):
    fig, axes = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 4.4), sharey=True, squeeze=False,
                             constrained_layout=True)
    kinds = [('within weighted', 'C3', 'o'), ('within DFS block', 'C0', 's'), ('weighted x DFS block', 'C7', '^'),
             ('with BFS', 'C2', 'D')]
    for ax, m in zip(axes[0], methods):
        f = fits[m]
        for name, color, marker in kinds:
            sel = []
            for k, (i, j) in enumerate(f['pairs']):
                a, b = T[i], T[j]
                kind = ('with BFS' if 'bfs' in (a, b) else 'within weighted' if a in W and b in W else
                        'within DFS block' if a in D and b in D else 'weighted x DFS block')
                if kind == name:
                    sel.append(k)
            ax.scatter(f['h'][sel], f['y'][sel], color=color, marker=marker, s=55, label=name, zorder=3)
        for k, (i, j) in enumerate(f['pairs']):
            if f['y'][k] >= np.sort(f['y'])[-6]:
                ax.annotate(f'{SHORT[T[i]]}–{SHORT[T[j]]}', (f['h'][k], f['y'][k]), fontsize=9,
                            xytext=(4, 3), textcoords='offset points')
        ax.set_title(f'{LABEL[m]} (R² {f["r2_hint"]:.2f}; + weighted {f["r2_both"]:.2f})', fontsize=12)
        ax.set_xlabel('Jaccard of hint sets')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('Jaccard of circuit edges\n(K = 10000, mean over seeds)')
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=11)
    save(fig, 'task_overlap_vs_hints')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=['EAP-IG', 'EAP', 'weight_grad'])
    ap.add_argument('--K', type=int, default=10000)
    args = ap.parse_args()
    hints, H = hint_matrix()
    res = {m: analyse(m, args.K) for m in args.methods}
    mean = lambda m, k: np.nanmean(res[m][k], axis=0)  # noqa: E731
    fits = {m: pair_fit(mean(m, 'edges'), H) for m in args.methods}
    main_m = args.methods[0]
    L = ['# Block structure of the task-circuit overlap', '',
         f'Greedy circuits, zero corruption, K = {args.K}, addition edges as connectors; means over seeds '
         f'{", ".join(map(str, SEEDS))}. Weighted block = Dijkstra, Prim, Bellman-Ford; DFS block = DFS, articulation '
         f'points, bridges. Jaccard = |A ∩ B| / |A ∪ B| of the circuits\' weight edges. `python task_overlap.py`.', '',
         '## Group means of the circuit edge Jaccard', '']
    rows = []
    for m in args.methods:
        rows += [(f'{LABEL[m]}', group_means(mean(m, 'edges'))),
                 (f'{LABEL[m]}, before connectors', group_means(mean(m, 'edges_pre'))),
                 (f'{LABEL[m]}, without edge_attr edges', group_means(mean(m, 'edges_no_ea')))]
    L += md_groups(rows)
    L += ['', f'## {LABEL[main_m]}: circuit edge Jaccard per task pair', ''] + md_matrix(mean(main_m, 'edges'))
    L += ['', f'## {LABEL[main_m]}: per processor module', '',
          'Jaccard of the circuits\' edges within one module. The weighted block is strongest in '
          '`c0.lins.1 → c1.lins.0` (its tails `convs.0.nn.lins.1.*` are where `edge_attr` enters layer 1 through '
          '`convs.1.lin`); the DFS block in `c1.lins.0 → c1.lins.1` (the hidden state the decoders read).', '']
    L += md_groups([(m, group_means(mean(main_m, ('module', m)))) for m in PROCESSOR])
    L += ['', 'Circuit composition (edges per module):', '',
          '| task | ' + ' | '.join(MODULES.values()) + ' |', '|---' * (len(MODULES) + 1) + '|']
    for t in T:
        c = res[main_m][('composition', t)]
        L.append(f'| {TITLES[t]} | ' + ' | '.join(f'{np.mean([x[mm] for x in c]):.0f}' for mm in MODULES.values()) + ' |')
    L += ['', f'## {LABEL[main_m]}: which nodes the circuits use', '',
          'Nearly every circuit uses the same nodes; the blocks are in the edges between them.', '']
    L += md_groups([(label, group_means(mean(main_m, ('nodes', mod)))) for mod, _, label in NODE_SETS])
    L += ['', '## Block-only edges', '',
          'Edges in all three circuits of a block and in no circuit of the other four tasks. `x_in share` = '
          'fraction of the block-only edges leaving `input` that start in the encoder slice `input.0..127` '
          '(the input is [x_in | hidden | last hidden], and the last two are the same vector). '
          'ρ = Spearman, over the units `convs.*.lin` writes into, between |edge_attr weight| into the unit and '
          'the number of block-only edges leaving it.', '',
          '| method | block | edges | by module | x_in share | ρ (convs.0.lin → input) | ρ (convs.1.lin → convs.0.nn.lins.1) |',
          '|---|---|---|---|---|---|---|']
    for m in args.methods:
        for b in ['weighted', 'DFS block']:
            tot = Counter()
            for c in res[m][('only_mods', b)]:
                tot.update(c)
            mods = ', '.join(f'{k} {v / len(SEEDS):.0f}' for k, v in tot.most_common())
            share = np.sum(res[m][('only_x_in', b)]) / max(1, np.sum(res[m][('only_input', b)]))
            rho = [np.nanmean(res[m][('only_rho', b, n)]) for n in
                   ['convs.0.lin → input', 'convs.1.lin → convs.0.nn.lins.1']]
            L.append(f'| {LABEL[m]} | {b} | {np.mean(res[m][("only_n", b)]):.0f} | {mods} | {share:.2f} | '
                     f'{rho[0]:+.2f} | {rho[1]:+.2f} |')
    L += ['', '## Training hints', '', 'Hint names per task (salsaclrs specs):', '']
    L += [f'- **{TITLES[t]}:** ' + ', '.join(f'`{h}`' for h in sorted(hints[t])) for t in T]
    L += ['', 'Jaccard of the hint-name sets:', ''] + md_matrix(H)
    L += ['', 'Least-squares fit of the 21 pair overlaps on hint Jaccard and an indicator that both tasks are '
          'weighted (descriptive: 21 pairs, 3 parameters):', '',
          '| method | Spearman (overlap, hint J) | Pearson | R² hint only | R² both weighted only | R² both | '
          'coefficients (const, hint, weighted) |', '|---|---|---|---|---|---|---|']
    for m in args.methods:
        f = fits[m]
        L.append(f"| {LABEL[m]} | {f['spearman']:.2f} | {f['pearson']:.2f} | {f['r2_hint']:.2f} | "
                 f"{f['r2_weighted']:.2f} | {f['r2_both']:.2f} | {', '.join(f'{c:.3f}' for c in f['coef'])} |")
    f = fits[main_m]
    L += ['', f'{LABEL[main_m]} pairs, by overlap:', '', '| pair | circuit Jaccard | hint Jaccard | fit |', '|---|---|---|---|']
    for k in np.argsort(-f['y']):
        i, j = f['pairs'][k]
        L.append(f"| {TITLES[T[i]]} – {TITLES[T[j]]} | {f['y'][k]:.3f} | {f['h'][k]:.2f} | {f['fit'][k]:.3f} |")
    L += ['', '## Decoders and encoders (model weights; seed means)', '',
          'Spearman correlation between two tasks of the decoder column norm over the 128 hidden dims (all heads, '
          'or output heads only), and of |pos encoder weight| over the 128 x_in dims.', '']
    L += md_groups([('decoder, all heads (incl. hints)', group_means(mean(main_m, 'dec_all'))),
                    ('decoder, output heads only', group_means(mean(main_m, 'dec_out'))),
                    ('pos encoder', group_means(mean(main_m, 'enc')))])
    L += ['']
    with open(p('results', 'task_overlap_summary.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')
    figure(fits, args.methods)
    print('\n'.join(L).encode('ascii', 'replace').decode())


if __name__ == '__main__':
    main()
