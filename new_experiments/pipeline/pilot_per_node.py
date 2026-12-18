'''
Pilot: absolute value per node (row) vs per graph (`abs_mode='per_sample'`) for weight_grad / EAP / EAP-IG,
with the default (|.| once, after summing over all graphs) for reference.

  per graph            sum_b | sum_{n in b} sum_t s_{n,t} |       s_{n,t} = (z'_{n,t} - z_{n,t})_i w_ji dL/da_{n,t,j}
  per node             sum_n | sum_t s_{n,t} |                    n = row of the module input (a node, or an edge
                                                                  for the message modules), summed over steps first
Both are divided by the total number of nodes, as in calculate_scores.

Zero corruption, all tasks, one seed per run (--seed, default 0). Writes scored/pilot_per_node_seed{seed}_zero.pt and
results/pilot_per_node.{jsonl,md}:
Spearman correlation of the edge scores, Jaccard of the greedy circuits and the characterization score at the
K grid (--Ks, default the notebook's 1000..10000), against the stored per-graph rows in results/zero_seed{seed}.jsonl
(re-evaluated once as a check; they must exist at every K). Circuits use connectors (MINAR.incremental).

    python pilot_per_node.py [--seed 0] [--tasks bfs dijkstra ...] [--methods weight_grad EAP EAP-IG] [--Ks 10000]

weight_grad per node: dL/dW split into per-row terms over the steps of both forward passes. Results of
earlier runs (other seeds / tasks / methods) are kept in the jsonl and the table.
'''
import argparse
import json
import os
import time

import numpy as np
import torch

from common import algorithms, build_graph, build_model, criteria, load_all_scores, p, scoring_data
import SALSACLRSComputationGraph as SC  # on sys.path via common
from MINAR.incremental import EdgeIndex, IncrementalCircuit, greedy_order
from run_circuits import NOTEBOOK_KS, TaskEvaluator, circuit_metrics, jaccard


def per_row(data, n_rows):
    '''`graph_index_fn` with one group per row: |.| per node (or edge) of the module input.'''
    return torch.arange(n_rows, device=data.edge_index.device)


def compute_weight_grad_scores_per_node(model, data, data_corr, loss, per_sample=True):
    '''
    dL/dW split into per-row terms x_row^T g_row, summed over the steps of both forward passes (the loss depends
    on both passes; row r of the corrupted and of the clean pass is the same node / edge, so all its terms are
    added before |.|). MINAR checks that the terms sum to the batch gradient.
    '''
    return SC.compute_weight_grad_scores(model, data, data_corr, loss, per_sample=True, graph_index_fn=per_row)


def compute_eap_scores_per_node(model, data, data_corr, loss, per_sample=True):
    return SC.compute_eap_scores(model, data, data_corr, loss, per_sample=True, graph_index_fn=per_row)


def compute_eap_ig_scores_per_node(model, data, data_corr, loss, steps=20, per_sample=True):
    return SC.compute_eap_ig_scores(model, data, data_corr, loss, steps=steps, per_sample=True, graph_index_fn=per_row)


def score_per_node(G, task, clean, corr, loss, which):
    '''calculate_scores with |.| per row (abs_mode='per_sample' with one group per row).'''
    kwargs = {'steps': 20} if which == 'EAP-IG' else {}
    G.calculate_scores(task, clean, corr, loss, which=which, abs_mode='per_sample', graph_index_fn=per_row, **kwargs)
    key = f'{which}_{task}'
    return {e: G.edges[e][key] for e in G.edges}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', nargs='+', default=algorithms)
    ap.add_argument('--methods', nargs='+', default=['EAP', 'EAP-IG'], help='weight_grad, EAP, EAP-IG')
    ap.add_argument('--Ks', type=int, nargs='+', default=NOTEBOOK_KS)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    seed = args.seed
    Ks = sorted(args.Ks)
    device = torch.device(args.device)
    model = build_model(seed, device)
    crit = criteria()
    cache_path = p('scored', f'pilot_per_node_seed{seed}_zero.pt')
    cache = torch.load(cache_path, weights_only=False) if os.path.exists(cache_path) else {}
    stored = [json.loads(l) for l in open(p('results', f'zero_seed{seed}.jsonl'))]
    stored = {(r['task'], r['method'], r['K']): r for r in stored if r['type'] == 'metric'}
    out_rows = []
    for task in args.tasks:
        G = build_graph(model)
        load_all_scores(G, seed, 'zero')  # per-graph scores: keys <method>-per_sample_<task>
        clean, corr = scoring_data(task, 'zero')
        edges = list(G.edges)
        E = EdgeIndex(G)
        evaluator = TaskEvaluator(model, G, task, device)
        for m in args.methods:
            key = f'{m}_{task}'  # cache key of the per-node scores
            graph_key = f'{m}-per_sample_{task}'
            per_graph = {e: G.edges[e][graph_key] for e in edges}
            if key not in cache:
                t = time.time()
                Gn = build_graph(model)
                cache[key] = score_per_node(Gn, task, clean, corr, crit[task], m)
                torch.save(cache, cache_path)
                print(f'[seed {seed}] [{task}] per-node {m} scored in {time.time() - t:.1f}s', flush=True)
            per_node = cache[key]
            for e in edges:
                G.edges[e][f'{m}-node_{task}'] = per_node[e]
            pg, pn = np.array([per_graph[e] for e in edges]), np.array([per_node[e] for e in edges])
            assert np.all(pn >= pg * (1 - 1e-4) - 1e-12), f'{task} {m}: per-node score below per-graph (triangle inequality)'
            rho = spearman(np.array([per_graph[e] for e in edges]), np.array([per_node[e] for e in edges]))
            ratio = float(np.sum([per_node[e] for e in edges]) / np.sum([per_graph[e] for e in edges]))
            c_graph = IncrementalCircuit(G, greedy_order(G, graph_key), E)
            c_node = IncrementalCircuit(G, greedy_order(G, f'{m}-node_{task}'), E)
            for K in Ks:
                c_graph.advance(K)
                c_node.advance(K)
                row_node = circuit_metrics(evaluator, c_node)
                ref = stored[(task, f'{m}-per_sample', K)]
                if K == Ks[0]:  # consistency: re-evaluated per-graph circuit == stored row
                    chk = circuit_metrics(evaluator, c_graph)
                    assert abs(chk['char_score'] - ref['char_score']) < 1e-6 and chk['n_edges'] == ref['n_edges'], \
                        f'{task} {m}: re-evaluated per-graph circuit differs from results/zero_seed{seed}.jsonl'
                j, wj = jaccard(c_graph, c_node, G)
                out_rows.append({'seed': seed, 'task': task, 'method': m, 'K': K, 'spearman': rho, 'sum_ratio': ratio,
                                 'jaccard': j, 'weighted_jaccard': wj,
                                 'char_after': stored[(task, m, K)]['char_score'],
                                 'char_graph': ref['char_score'], 'char_node': row_node['char_score'],
                                 'fidm_graph': ref['fid_circuit'], 'fidm_node': row_node['fid_circuit'],
                                 'fidp_graph': ref['fid_ablate'], 'fidp_node': row_node['fid_ablate'],
                                 'edges_graph': ref['n_edges'], 'edges_node': row_node['n_edges']})
            r = [x for x in out_rows if x['task'] == task and x['method'] == m]
            print(f"[seed {seed}] [{task}] {m}: Spearman {rho:.3f}, per-node/per-graph score sum {ratio:.2f}, Jaccard K={Ks[0]} "
                  f"{r[0]['jaccard']:.2f} K={Ks[-1]} {r[-1]['jaccard']:.2f}, char score per graph "
                  f"{np.mean([x['char_graph'] for x in r]):.3f} -> per node {np.mean([x['char_node'] for x in r]):.3f}",
                  flush=True)
    out_path = p('results', 'pilot_per_node.jsonl')
    done = {(r['seed'], r['task'], r['method']) for r in out_rows}
    old = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    for r in old:  # rows written before the seed column existed are seed 0
        r.setdefault('seed', 0)
    out_rows = [r for r in old if (r['seed'], r['task'], r['method']) not in done] + out_rows
    with open(out_path, 'w') as f:
        for r in out_rows:
            f.write(json.dumps(r) + '\n')
    write_table(out_rows)


def write_table(rows):
    '''Seed means per (task, method); the mean rows give the mean over tasks as mean ± SD over seeds.'''
    Ks = sorted({r['K'] for r in rows})
    seeds = sorted({r['seed'] for r in rows})
    tasks = [t for t in algorithms if any(r['task'] == t for r in rows)]
    methods = [m for m in ['weight_grad', 'EAP', 'EAP-IG'] if any(r['method'] == m for r in rows)]
    cols = ['spearman', 'jaccard', 'char_after', 'char_graph', 'char_node']
    mean = lambda rs, k: np.mean([x[k] for x in rs])  # noqa: E731
    L = ['# Pilot: where the absolute value is taken (zero corruption)', '',
         f'Characterization score{" at K = " if len(Ks) == 1 else ", mean over K = "}{", ".join(map(str, Ks))}, '
         f'seeds {", ".join(map(str, seeds))}, for |.| taken',
         '- **after summing:** once, after summing over all graphs (the default);',
         '- **per graph:** per test graph, then summed (`<method>-per_sample`);',
         '- **per node:** per node (or edge, for the message modules), summed over steps first.', '',
         'Spearman (of the edge scores) and Jaccard (of the circuits) compare per node with per graph. Task rows are '
         'means over seeds; the **mean** rows are each seed\'s mean over tasks, then mean ± SD over seeds '
         '(seeds with every task only).', '',
         '| task | method | Spearman | Jaccard | char: after summing | char: per graph | char: per node |',
         '|---|---|---|---|---|---|---|']
    for task in tasks:
        for m in methods:
            r = [x for x in rows if x['task'] == task and x['method'] == m]
            if r:
                L.append(f'| {task} | {m} | ' + ' | '.join(f'{mean(r, k):.3f}' for k in cols) + ' |')
    for m in methods:
        per_seed = {s: [x for x in rows if x['method'] == m and x['seed'] == s] for s in seeds}
        per_seed = {s: r for s, r in per_seed.items() if {x['task'] for x in r} == set(tasks)}
        cells = []
        for k in cols:
            v = np.array([mean(r, k) for r in per_seed.values()])
            cells.append(f'{v.mean():.3f} ± {v.std(ddof=1):.3f}' if len(v) > 1 else f'{v.mean():.3f}')
        L.append(f'| **mean** | {m} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Per seed, mean over tasks (char: after summing / per graph / per node):', '',
          '| method | ' + ' | '.join(f'seed {s}' for s in seeds) + ' |', '|---' * (len(seeds) + 1) + '|']
    for m in methods:
        cells = []
        for s in seeds:
            r = [x for x in rows if x['method'] == m and x['seed'] == s]
            cells.append(' / '.join(f'{mean(r, k):.3f}' for k in cols[2:]) if r else '-')
        L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Seed-paired differences of the mean over tasks, mean ± SD over seeds:', '',
          '| method | per node − per graph | per node − after summing | per graph − after summing |', '|---|---|---|---|']
    for m in methods:
        means = {s: {k: mean([x for x in rows if x['method'] == m and x['seed'] == s], k) for k in cols[2:]}
                 for s in seeds if {x['task'] for x in rows if x['method'] == m and x['seed'] == s} == set(tasks)}
        cells = []
        for a, b in (('char_node', 'char_graph'), ('char_node', 'char_after'), ('char_graph', 'char_after')):
            d = np.array([v[a] - v[b] for v in means.values()])
            cells.append(f'{d.mean():+.3f} ± {d.std(ddof=1):.3f}' if len(d) > 1 else f'{d.mean():+.3f}')
        L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    open(p('results', 'pilot_per_node.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L).encode('ascii', 'replace').decode())


if __name__ == '__main__':
    main()
