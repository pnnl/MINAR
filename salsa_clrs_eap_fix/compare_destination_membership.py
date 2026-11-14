'''
Before / after addition edges became connectors (destination membership; incremental_circuits docstring).
Before = backup_addition_edges_ranked/ (MINAR's ranking, where the edge_attr pathway is unreachable);
after = results/ and orders/.

The zero-corruption rerun covers every task and K. The comparisons that were re-evaluated only for the
weighted tasks (Dijkstra, Prim, Bellman-Ford) at K = 10000 are:
  - zero vs random corruption (metrics and the Jaccard index between the two circuits)
  - corrupted-activation patching vs zero ablation
  - |score| after summing (default) vs per sample

    python compare_destination_membership.py      -> results/destination_membership_summary.md
'''
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

from common import algorithms, build_graph, build_model, p
from incremental_circuits import EdgeIndex, IncrementalCircuit
from plot_results import LABEL, TITLES
from run_circuits import score_key

BACKUP = p('backup_addition_edges_ranked')
WEIGHTED = ['dijkstra', 'mst_prim', 'bellman_ford']
UNWEIGHTED = [t for t in algorithms if t not in WEIGHTED]
METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG', 'EAP-lib', 'EAP-IG-lib']
GRADIENT = METHODS[1:]
BASE = ['weight_grad', 'EAP', 'EAP-IG']
LABEL = dict(LABEL, **{f'{m}-per_sample': f'{LABEL[m]} (per sample)' for m in BASE})
K = 10000
SEEDS = [0, 1, 2]


def load(root, pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, pattern))):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh]
    return rows


def metrics(root, prefix=''):
    '''{(corruption, task, method, K): {seed: row}}'''
    t = defaultdict(dict)
    for c in ['zero', 'random']:
        for r in load(root, f'{prefix}{c}_seed*.jsonl'):
            if r['type'] == 'metric':
                t[(c, r['task'], r['method'], r['K'])][r['seed']] = r
    return t


def mean(t, corruption, tasks, method, field, k=K):
    v = [t[(corruption, task, method, k)][s][field] for task in tasks for s in SEEDS
         if s in t.get((corruption, task, method, k), {})]
    if not v:
        return None
    v = [1 - x for x in v] if field == 'fid_circuit' else v
    return np.mean(v), len(v)


def fmt(x):
    return '-' if x is None else f'{x[0]:.3f}'


def arrow(a, b):
    return f'{fmt(a)} → {fmt(b)}'


def circuits_at_K(seed, corruption, keys, root, connectors):
    model = build_model(seed, torch.device('cpu'))
    G = build_graph(model)
    E = EdgeIndex(G)
    edges = list(G.edges)
    path = os.path.join(root, f'{corruption}_seed{seed}.pt')
    cache = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    out = {}
    for key in keys:
        if key in cache:
            out[key] = IncrementalCircuit(G, [edges[i] for i in cache[key].tolist()], E, connectors=connectors).advance(K)
    return out


def method_of(key):
    '''Method of a score key (strip the task suffix; `weight` has none).'''
    for t in algorithms:
        if key.endswith('_' + t):
            return key[:-len(t) - 1]
    return key


def jacc(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def main():
    old, new = metrics(os.path.join(BACKUP, 'results')), metrics(p('results'))
    old_patch, new_patch = metrics(os.path.join(BACKUP, 'results'), 'patch_'), metrics(p('results'), 'patch_')
    L = ['# Addition edges as connectors: before / after', '',
         'Before: addition edges ranked like weight edges with score 0 (MINAR), so the `edge_attr` pathway '
         '(edge_attr → convs.*.lin → addition) was never reached and every circuit zeroed `convs.0.lin` and '
         '`convs.1.lin`. After: addition edges are connectors, open whenever their destination is in the circuit '
         '(`incremental_circuits` docstring). Scores are unchanged; only the circuits and their evaluation are. '
         'Old results: `backup_addition_edges_ranked/`. `char` = characterization score, `agree` = 1 − Fid⁻, '
         '`abl` = Fid⁺; means over the weighted tasks (Dijkstra, Prim, Bellman-Ford) and seeds 0–2 at K = 10000 '
         'unless stated otherwise.', '']

    # edge_attr content of the new circuits
    ea = defaultdict(list)
    jac_abs = defaultdict(lambda: defaultdict(list))
    for seed in SEEDS:
        for corruption in ['zero', 'random']:
            keys = [score_key(m, t) for t in WEIGHTED for m in METHODS + [f'{b}-per_sample' for b in BASE]]
            for when, root, conn in [('before', os.path.join(BACKUP, 'orders'), False), ('after', p('orders'), True)]:
                cs = circuits_at_K(seed, corruption, keys, root, conn)
                for key, c in cs.items():
                    if when == 'after':
                        ea[(corruption, method_of(key))].append(sum(u == 'edge_attr' for u, _ in c.active))
                for task in WEIGHTED:
                    for b in BASE:
                        k1, k2 = score_key(b, task), score_key(f'{b}-per_sample', task)
                        if k1 in cs and k2 in cs:
                            jac_abs[(corruption, b)][when].append(jacc(cs[k1].active, cs[k2].active))
            # cross-corruption Jaccard is read from cross_seed*.jsonl below

    # A. greedy circuits with zero ablation
    for corruption in ['zero', 'random']:
        L += [f'## Greedy circuits, zero ablation, {corruption} corruption', '',
              '| method | char | agree | abl | weight edges | edge_attr edges (after) |', '|---|---|---|---|---|---|']
        for m in METHODS:
            cells = [arrow(mean(old, corruption, WEIGHTED, m, f), mean(new, corruption, WEIGHTED, m, f))
                     for f in ['char_score', 'fid_circuit', 'fid_ablate']]
            eo, en = mean(old, corruption, WEIGHTED, m, 'n_edges'), mean(new, corruption, WEIGHTED, m, 'n_edges')
            e = f'{eo[0]:.0f} → {en[0]:.0f}' if eo and en else '-'
            n_ea = ea.get((corruption, m))
            L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + f' | {e} | {np.mean(n_ea):.0f} of 512 |'
                     if n_ea else f'| {LABEL[m]} | ' + ' | '.join(cells) + f' | {e} | - |')
        L += ['', 'Per task (EAP-IG): char / agree / abl, before → after', '', '| task | before | after |', '|---|---|---|']
        for task in WEIGHTED:
            cells = []
            for t in [old, new]:
                c = [mean(t, corruption, [task], 'EAP-IG', f) for f in ['char_score', 'fid_circuit', 'fid_ablate']]
                cells.append(' / '.join(fmt(x) for x in c))
            L.append(f'| {TITLES[task]} | ' + ' | '.join(cells) + ' |')
        L.append('')

    # B. zero vs random
    cross_old = load(os.path.join(BACKUP, 'results'), 'cross_seed*.jsonl')
    cross_new = load(p('results'), 'cross_seed*.jsonl')

    def cross_mean(rows, m):
        v = [r['jaccard'] for r in rows if r['method'] == m and r['K'] == K and r['task'] in WEIGHTED]
        return (np.mean(v), len(v)) if v else None
    L += ['## Zero vs random corruption', '',
          'Characterization score under each corruption, and the Jaccard index between the zero- and random-scored '
          'circuits of the same method.', '',
          '| method | before: zero / random | after: zero / random | Jaccard zero vs random, before → after |',
          '|---|---|---|---|']
    for m in METHODS:
        b = f"{fmt(mean(old, 'zero', WEIGHTED, m, 'char_score'))} / {fmt(mean(old, 'random', WEIGHTED, m, 'char_score'))}"
        a = f"{fmt(mean(new, 'zero', WEIGHTED, m, 'char_score'))} / {fmt(mean(new, 'random', WEIGHTED, m, 'char_score'))}"
        j = arrow(cross_mean(cross_old, m), cross_mean(cross_new, m)) if m != 'weight' else '- (task-independent)'
        L.append(f'| {LABEL[m]} | {b} | {a} | {j} |')
    L.append('')

    # C. patching vs zero ablation
    L += ['## Corrupted-activation patching vs zero ablation', '',
          'Characterization score, zero ablation → patching.', '',
          '| method | zero corr., before | zero corr., after | random corr., before | random corr., after |',
          '|---|---|---|---|---|']
    for m in METHODS:
        cells = []
        for corruption in ['zero', 'random']:
            for zt, pt in [(old, old_patch), (new, new_patch)]:
                cells.append(arrow(mean(zt, corruption, WEIGHTED, m, 'char_score'),
                                   mean(pt, corruption, WEIGHTED, m, 'char_score')))
        L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Circuit agreement (1 − Fid⁻), zero ablation → patching.', '',
          '| method | zero corr., before | zero corr., after | random corr., before | random corr., after |',
          '|---|---|---|---|---|']
    for m in METHODS:
        cells = []
        for corruption in ['zero', 'random']:
            for zt, pt in [(old, old_patch), (new, new_patch)]:
                cells.append(arrow(mean(zt, corruption, WEIGHTED, m, 'fid_circuit'),
                                   mean(pt, corruption, WEIGHTED, m, 'fid_circuit')))
        L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
    L.append('')

    # D. absolute value mode
    L += ['## |score| after summing vs per sample', '',
          'Characterization score, after summing → per sample, and the Jaccard index between the two circuits.', '',
          '| corruption | method | before | after | Jaccard before → after |', '|---|---|---|---|---|']
    for corruption in ['zero', 'random']:
        for b in BASE:
            cells = [arrow(mean(t, corruption, WEIGHTED, b, 'char_score'),
                           mean(t, corruption, WEIGHTED, f'{b}-per_sample', 'char_score')) for t in [old, new]]
            jb, ja = jac_abs[(corruption, b)]['before'], jac_abs[(corruption, b)]['after']
            j = f'{np.mean(jb):.3f} → {np.mean(ja):.3f}' if jb and ja else '-'
            L.append(f'| {corruption} | {LABEL[b]} | ' + ' | '.join(cells) + f' | {j} |')
    L.append('')

    # E. zero corruption, all tasks and Ks
    L += ['## Zero corruption, all tasks and K', '',
          'Mean characterization score over tasks, K = 1000..10000 and seeds; weighted and unweighted tasks separately.',
          '', '| method | weighted: before → after | unweighted: before → after |', '|---|---|---|']
    Ks = sorted({k[3] for k in new if k[0] == 'zero'})
    for m in METHODS:
        cells = []
        for tasks in [WEIGHTED, UNWEIGHTED]:
            vo = [mean(old, 'zero', tasks, m, 'char_score', k) for k in Ks]
            vn = [mean(new, 'zero', tasks, m, 'char_score', k) for k in Ks]
            vo = [x[0] for x in vo if x]
            vn = [x[0] for x in vn if x]
            cells.append(f'{np.mean(vo):.3f} → {np.mean(vn):.3f}' if vo and vn else '-')
        L.append(f'| {LABEL[m]} | ' + ' | '.join(cells) + ' |')
    diffs = [abs(old[k][s][f] - new[k][s][f]) for k in new if k[0] == 'zero' and k[1] in UNWEIGHTED and k[2] in GRADIENT
             for s in new[k] if s in old.get(k, {}) for f in ['char_score', 'fid_circuit', 'fid_ablate', 'n_edges']]
    L += ['', f'Unweighted tasks, gradient-based methods: largest |before − after| over {len(diffs) // 4} (task, method, K, '
          f'seed) cells and the metrics char / Fid⁻ / Fid⁺ / edges = {max(diffs):.1e} (their edge_attr edges score 0, '
          'so the circuits are unchanged). Weight is task-independent, so its circuits change for every task.', '']

    with open(p('results', 'destination_membership_summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    sys.stdout.reconfigure(encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
