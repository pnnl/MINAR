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
(re-evaluated once as a check; they must exist at every K). Circuits use connectors (incremental_circuits).

    python pilot_per_node.py [--seed 0] [--tasks bfs dijkstra ...] [--methods weight_grad EAP EAP-IG] [--Ks 10000]

weight_grad per node: dL/dW split into per-row terms over the steps of both forward passes. Results of
earlier runs (other seeds / tasks / methods) are kept in the jsonl and the table.
'''
import argparse
import gc
import json
import os
import time

import networkx as nx
import numpy as np
import torch

import SALSACLRSComputationGraph as SC
from common import algorithms, build_graph, build_model, criteria, load_all_scores, p, scoring_data
from incremental_circuits import EdgeIndex, IncrementalCircuit, greedy_order
from run_circuits import NOTEBOOK_KS, TaskEvaluator, circuit_metrics, jaccard

CHUNK_BYTES = 256 * 2 ** 20


def _per_row_terms_abs(xs, gs, weight=None, scale=1.0):
    '''sum_rows | sum_t x_t,row^T g_t,row (* w^T) |, chunked over rows: [in, out]. Also returns the row sum.'''
    x = torch.stack(xs)                                            # [T, R, in]
    g = torch.stack(gs) * scale                                    # [T, R, out]
    T, R, n_in = x.shape
    n_out = g.shape[2]
    w = None if weight is None else weight.detach().T              # [in, out]
    chunk = max(1, CHUNK_BYTES // (4 * n_in * n_out))
    total = torch.zeros(n_in, n_out, device=x.device)
    signed = torch.zeros(n_in, n_out, device=x.device)
    for r0 in range(0, R, chunk):
        per_row = torch.einsum('tri,trj->rij', x[:, r0:r0 + chunk], g[:, r0:r0 + chunk])  # [r, in, out]
        if w is not None:
            per_row = per_row * w
        total += per_row.abs().sum(0)
        signed += per_row.sum(0)
    return total, signed


def _per_row_abs(clean, corr, grads, weight, scale=1.0):
    '''sum_rows | sum_t (z'_t - z_t)_row^T g_t,row * w^T |, chunked over rows: [in, out].'''
    return _per_row_terms_abs([c - z for z, c in zip(clean, corr)], grads, weight, scale)[0]


def compute_weight_grad_scores_per_node(model, data, data_corr, loss, per_sample=True):
    '''
    dL/dW split into per-row terms x_row^T g_row, summed over the steps of both forward passes (the
    gradient of SC.compute_weight_grad_scores: the loss depends on both passes). Row r of the corrupted
    and of the clean pass is the same node / edge, so all its terms are added before |.|.
    Checks that the terms sum to W.grad.
    '''
    modules = SC._weighted_modules(model)
    calls = {}  # name -> list of [x, grad], one per call (steps of the corrupted, then the clean pass)

    def _hook(name):
        def _forward_hook(module, inp, out):
            rec = [inp[0].detach(), None]
            calls.setdefault(name, []).append(rec)

            def _grad_hook(grad):
                rec[1] = grad.detach()
            out.register_hook(_grad_hook)
        return _forward_hook
    handles = [m.register_forward_hook(_hook(n)) for n, m in modules.items()]
    out_corr = SC._apply_salsa_clrs_model(model, data_corr)
    out_clean = SC._apply_salsa_clrs_model(model, data)
    L = SC._apply_salsa_clrs_loss(out_corr, out_clean, data, loss)
    L.backward()
    for h in handles:
        h.remove()
    scores = {}
    for n, m in modules.items():
        recs = [r for r in calls[n] if r[1] is not None]  # calls with no gradient contribute 0
        assert len({r[0].shape[0] for r in recs}) == 1, f'{n}: calls with different row counts'
        total, signed = _per_row_terms_abs([r[0] for r in recs], [r[1] for r in recs])
        wg = m.weight.grad.T
        # float32 rounding of a sum of many cancelling terms scales with sum |terms| (= total), not with |W.grad|
        err = float((signed - wg).abs().max())
        assert err <= 1e-5 * float(total.max()) + 1e-3 * float(wg.abs().max()), \
            f'{n}: per-node gradient terms do not sum to the batch gradient (max error {err:.3e})'
        scores[n] = total.cpu()
    model.zero_grad(set_to_none=True)
    return scores


def compute_eap_scores_per_node(model, data, data_corr, loss, per_sample=True):
    data.apply_(SC._ensure_requires_grad)
    modules = SC._weighted_modules(model)
    inputs, corr_inputs, gradients = {}, {}, {}
    with torch.no_grad():
        h = SC._record_inputs(modules, corr_inputs)
        out_corr = SC._apply_salsa_clrs_model(model, data_corr)
        for x in h:
            x.remove()
    h = SC._record_inputs(modules, inputs) + SC._record_output_gradients(modules, gradients)
    out_clean = SC._apply_salsa_clrs_model(model, data)
    L = SC._apply_salsa_clrs_loss(out_corr, out_clean, data, loss)
    L.backward()
    for x in h:
        x.remove()
    scores = {n: _per_row_abs(inputs[n], corr_inputs[n], gradients[n], m.weight).cpu() for n, m in modules.items()}
    model.zero_grad(set_to_none=True)
    return scores


def compute_eap_ig_scores_per_node(model, data, data_corr, loss, steps=20, per_sample=True):
    data_steps = []
    for step in range(1, steps + 1):
        d = data_corr.clone()
        for inp in data.inputs:
            d[inp] += (step / steps) * (data[inp] - data_corr[inp])
        if data.edge_weight is not None:
            d.edge_weight += (step / steps) * (data.edge_weight - data_corr.edge_weight)
        if data.edge_attr is not None:
            d.edge_attr += (step / steps) * (data.edge_attr - data_corr.edge_attr)
        data_steps.append(d)
    modules = SC._weighted_modules(model)
    inputs, corr_inputs = {}, {}
    with torch.no_grad():
        h = SC._record_inputs(modules, corr_inputs)
        out_corr = SC._apply_salsa_clrs_model(model, data_corr)
        for x in h:
            x.remove()
        h = SC._record_inputs(modules, inputs)
        SC._apply_salsa_clrs_model(model, data)
        for x in h:
            x.remove()
    grad_sums = {}
    for step in range(steps):
        gradients = {}
        h = SC._record_output_gradients(modules, gradients)
        data_steps[step].apply_(SC._ensure_requires_grad)
        L = SC._apply_salsa_clrs_loss(out_corr, SC._apply_salsa_clrs_model(model, data_steps[step]), data, loss)
        L.backward()
        for x in h:
            x.remove()
        for n, lst in gradients.items():
            grad_sums[n] = lst if n not in grad_sums else [a + b for a, b in zip(grad_sums[n], lst)]
        gc.collect()
    scores = {n: _per_row_abs(inputs[n], corr_inputs[n], grad_sums[n], m.weight, 1.0 / steps).cpu()
              for n, m in modules.items()}
    model.zero_grad(set_to_none=True)
    return scores


def score_per_node(G, task, clean, corr, loss, which):
    '''calculate_scores with the per-node score functions swapped in (per_sample=True path: no extra |.|).'''
    orig = SC.compute_weight_grad_scores, SC.compute_eap_scores, SC.compute_eap_ig_scores
    SC.compute_weight_grad_scores, SC.compute_eap_scores, SC.compute_eap_ig_scores =         compute_weight_grad_scores_per_node, compute_eap_scores_per_node, compute_eap_ig_scores_per_node
    try:
        kwargs = {'steps': 20} if which == 'EAP-IG' else {}
        G.calculate_scores(task, clean, corr, loss, which=which, abs_mode='per_sample', **kwargs)
    finally:
        SC.compute_weight_grad_scores, SC.compute_eap_scores, SC.compute_eap_ig_scores = orig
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
