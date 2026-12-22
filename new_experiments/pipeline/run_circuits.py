'''
Greedy circuits for the SALSA-CLRS GINE processor, grown incrementally as K increases.

For each task, every method's circuit is built from its cached greedy order and grown in
lockstep over the (ascending) K grid; at each K the circuit / ablated model are evaluated
(accuracy, fidelity, characterization score as in new_experiments/salsa-clrs_circuits.ipynb
cells 9-13) and pairwise Jaccard indices between methods are computed. One JSON row per
(task, method, K) and per Jaccard pair is appended to results/{corruption}_seed{seed}.jsonl;
rows already present are skipped, so reruns / extended K grids only evaluate what is missing.

    python run_circuits.py --seed 0 --corruption zero
    python run_circuits.py --seed 0 --cross_corruption     # zero- vs random-scored circuit overlap
    python run_circuits.py --seed 0 --corruption zero --ablation patch   # see below

`--ablation patch` evaluates the same circuits with corrupted-activation patching (MINAR.patching)
instead of zero-weight ablation: edges outside the circuit (circuit mode) or in it (ablate mode)
carry their message from the matching corrupted evaluation batch. Rows go to
results/patch_{corruption}_seed{seed}.jsonl (no Jaccard rows: the circuits are the same), plus one
'baseline' row per task with the floors of both ablations (agreement of the empty circuit).
'''
import argparse
import itertools
import json
import os
import time

import torch

from common import (CORRUPTION_DIRS, N_EDGES, accuracy_types, algorithms, build_graph, build_model,
                    characterization_score, characterization_score_notebook, compare_data, eval_batches,
                    fast_metrics, load_all_scores, output_types, p)
from MINAR.incremental import EdgeIndex, IncrementalCircuit, greedy_order, masked
from MINAR.patching import patched, record_corrupted_inputs

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG']
NOTEBOOK_KS = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]


def score_key(method, task):
    return 'weight' if method == 'weight' else f'{method}_{task}'


class TaskEvaluator:
    '''Evaluation batches, full-model outputs and fidelity targets for one task (computed once).'''
    def __init__(self, model, G, task, device, batch_size=32):
        self.model, self.G, self.task, self.device = model, G, task, device
        self.batches = eval_batches(task, device, batch_size)
        self.compares = []
        accs = []
        with torch.no_grad():
            for data in self.batches:
                out_model, _, _ = model(data)
                self.compares.append(compare_data(data, out_model, task))
                accs.append(fast_metrics(data.outputs[0], out_model, data, output_types[task]))
        self.acc_model = sum(accs) / len(accs)

    @torch.no_grad()
    def evaluate(self, masks, mode):
        '''Mean (over batches) accuracy vs ground truth and agreement with the full model.'''
        acc, agree = 0.0, 0.0
        with masked(self.G, masks, mode, self.device):
            for data, data_compare in zip(self.batches, self.compares):
                out, _, _ = self.model(data)
                acc += fast_metrics(data.outputs[0], out, data, output_types[self.task])
                agree += fast_metrics(data.outputs[0], out, data_compare, output_types[self.task])
        return acc / len(self.batches), agree / len(self.batches)


class PatchTaskEvaluator(TaskEvaluator):
    '''TaskEvaluator that patches in activations from the matching corrupted batches instead of zeroing weights.'''
    def __init__(self, model, G, task, device, corruption, batch_size=32):
        super().__init__(model, G, task, device, batch_size)
        batches_corr = eval_batches(task, device, batch_size, directory=CORRUPTION_DIRS[corruption])
        assert len(batches_corr) == len(self.batches)
        for d, dc in zip(self.batches, batches_corr):
            assert torch.equal(d.edge_index, dc.edge_index) and torch.equal(d.length, dc.length), \
                'corrupted evaluation batch does not match the clean one'
        # every processor module is called once per processor step
        self.corr_inputs = record_corrupted_inputs(model, G, batches_corr,
                                                   expected_calls=lambda d: int(d.length.max()))

    @torch.no_grad()
    def evaluate(self, masks, mode):
        acc, agree = 0.0, 0.0
        for data, data_compare, corr in zip(self.batches, self.compares, self.corr_inputs):
            with patched(self.G, masks, mode, corr, self.device):
                out, _, _ = self.model(data)
            acc += fast_metrics(data.outputs[0], out, data, output_types[self.task])
            agree += fast_metrics(data.outputs[0], out, data_compare, output_types[self.task])
        return acc / len(self.batches), agree / len(self.batches)


def baseline_row(evaluator, edge_index, args, task):
    '''Floors: agreement / accuracy of the empty circuit under zero ablation and under patching.'''
    empty = edge_index.empty_masks()
    acc_zero, agree_zero = TaskEvaluator.evaluate(evaluator, empty, 'circuit')
    acc_patch, agree_patch = evaluator.evaluate(empty, 'circuit')
    return {'type': 'baseline', 'seed': args.seed, 'corruption': args.corruption, 'task': task, 'K': 0,
            'acc_model': evaluator.acc_model, 'acc_empty_zero': acc_zero, 'agree_empty_zero': agree_zero,
            'acc_empty_patch': acc_patch, 'agree_empty_patch': agree_patch}


def circuit_metrics(evaluator, circuit):
    acc_circuit, agree_circuit = evaluator.evaluate(circuit.masks, 'circuit')
    acc_ablate, agree_ablate = evaluator.evaluate(circuit.masks, 'ablate')
    fid_circuit, fid_ablate = 1 - agree_circuit, 1 - agree_ablate  # Fid^-, Fid^+ (notebook cell 10)
    return {
        'n_edges': len(circuit.edges),  # all circuit edges, connectors included (the notebooks' number_of_edges())
        'n_weight_edges': circuit.n_edges,  # weight edges only: what K counts
        'sparsity': 1 - len(circuit.edges) / N_EDGES,
        'acc_model': evaluator.acc_model,
        'acc_circuit': acc_circuit,
        'acc_ablate': acc_ablate,
        'fid_circuit': fid_circuit,
        'fid_ablate': fid_ablate,
        'char_score': characterization_score(fid_circuit, fid_ablate),
        'char_score_notebook': characterization_score_notebook(fid_circuit, fid_ablate),
    }


def jaccard(c1, c2, G):
    '''Notebook cell 5: Jaccard and |weight|-weighted Jaccard of the circuit edge sets (connectors included).'''
    e1, e2 = c1.edges, c2.edges
    inter, union = e1 & e2, e1 | e2
    weight = lambda edges: sum(abs(G.edges[e]['weight']) for e in edges)  # noqa: E731
    return (len(inter) / len(union) if union else 1.0,
            weight(inter) / weight(union) if union else 1.0)


def load_orders(G, path, keys):
    '''Greedy orders cached as edge indices into list(G.edges).'''
    edges = list(G.edges)
    cached = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    changed = False
    for key in keys:
        if key not in cached:
            t = time.time()
            edge_id = {e: i for i, e in enumerate(edges)}
            cached[key] = torch.tensor([edge_id[e] for e in greedy_order(G, key)], dtype=torch.int32)
            changed = True
            print(f'  greedy order for {key}: {time.time() - t:.1f}s', flush=True)
    if changed:
        torch.save(cached, path)
    return {key: [edges[i] for i in cached[key].tolist()] for key in keys}


def read_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r['type'], r['task'], r['K'], r.get('method'), r.get('method2')))
                if r['type'] == 'jaccard':  # symmetric; rows may be stored in either order
                    done.add((r['type'], r['task'], r['K'], r.get('method2'), r.get('method')))
    return done


def run(args):
    device = torch.device(args.device)
    model = build_model(args.seed, device)
    G = build_graph(model)
    load_all_scores(G, args.seed, args.corruption)
    edge_index = EdgeIndex(G)
    os.makedirs(p('results'), exist_ok=True)
    os.makedirs(p('orders'), exist_ok=True)
    patch = args.ablation == 'patch'
    out_path = p('results', f"{'patch_' if patch else ''}{args.corruption}_seed{args.seed}.jsonl")
    done = read_done(out_path)
    Ks = sorted(args.Ks)
    available = {k for _, _, d in itertools.islice(G.edges(data=True), 1) for k in d}

    with open(out_path, 'a') as out:
        for task in args.tasks:
            methods = [m for m in args.methods if score_key(m, task) in available]
            missing = sorted(set(args.methods) - set(methods))
            if missing and not args.allow_missing:
                raise SystemExit(f'[seed {args.seed} {args.corruption}] {task}: no scores for {missing} '
                                 f'(run score_salsa_clrs.py first, or pass --allow_missing)')
            if missing:
                print(f'[{task}] no scores for {missing}; skipping them', flush=True)
            orders = load_orders(G, p('orders', f'{args.corruption}_seed{args.seed}.pt'),
                                 [score_key(m, task) for m in methods])
            circuits = {m: IncrementalCircuit(G, orders[score_key(m, task)], edge_index) for m in methods}
            evaluator = None
            if patch and ('baseline', task, 0, None, None) not in done:
                evaluator = PatchTaskEvaluator(model, G, task, device, args.corruption)
                out.write(json.dumps(baseline_row(evaluator, edge_index, args, task)) + '\n')
                out.flush()
            for K in Ks:
                t = time.time()
                for m in methods:
                    circuits[m].advance(K)
                rows = []
                for m in methods:
                    if ('metric', task, K, m, None) in done:
                        continue
                    if evaluator is None:
                        evaluator = (PatchTaskEvaluator(model, G, task, device, args.corruption) if patch
                                     else TaskEvaluator(model, G, task, device))
                    row = {'type': 'metric', 'seed': args.seed, 'corruption': args.corruption,
                           'task': task, 'method': m, 'K': K, **circuit_metrics(evaluator, circuits[m])}
                    rows.append(row)
                for m1, m2 in ([] if patch else itertools.combinations(methods, 2)):
                    if ('jaccard', task, K, m1, m2) in done:
                        continue
                    j, wj = jaccard(circuits[m1], circuits[m2], G)
                    rows.append({'type': 'jaccard', 'seed': args.seed, 'corruption': args.corruption, 'task': task,
                                 'K': K, 'method': m1, 'method2': m2, 'jaccard': j, 'weighted_jaccard': wj})
                for row in rows:
                    out.write(json.dumps(row) + '\n')
                out.flush()
                n_metric = sum(r['type'] == 'metric' for r in rows)
                if n_metric:
                    summary = ' '.join(f"{r['method']}={r['char_score']:.3f}" for r in rows if r['type'] == 'metric')
                    print(f'[seed {args.seed} {args.corruption} {args.ablation}] {task} K={K} ({time.time() - t:.1f}s) char: {summary}',
                          flush=True)


def run_cross_corruption(args):
    '''Jaccard between zero- and random-scored circuits of the same method (needs both orders caches).'''
    device = torch.device(args.device)
    model = build_model(args.seed, device)
    G = build_graph(model)
    edge_index = EdgeIndex(G)
    edges = list(G.edges)
    caches = {c: torch.load(p('orders', f'{c}_seed{args.seed}.pt'), weights_only=False) for c in ['zero', 'random']}
    out_path = p('results', f'cross_seed{args.seed}.jsonl')
    with open(out_path, 'w') as out:
        for task in args.tasks:
            for m in args.methods:
                key = score_key(m, task)
                if m == 'weight' or key not in caches['zero'] or key not in caches['random']:
                    continue
                cz = IncrementalCircuit(G, [edges[i] for i in caches['zero'][key].tolist()], edge_index)
                cr = IncrementalCircuit(G, [edges[i] for i in caches['random'][key].tolist()], edge_index)
                for K in sorted(args.Ks):
                    j, wj = jaccard(cz.advance(K), cr.advance(K), G)
                    out.write(json.dumps({'type': 'cross', 'seed': args.seed, 'task': task, 'method': m, 'K': K,
                                          'jaccard': j, 'weighted_jaccard': wj}) + '\n')
    print(f'wrote {out_path}')


def run_task_jaccard(args):
    '''
    Notebook cells 5-7: Jaccard and |weight|-weighted Jaccard between the circuits of different
    tasks for the same method and K (from the greedy-order cache written by `run`).
    '''
    device = torch.device(args.device)
    model = build_model(args.seed, device)
    G = build_graph(model)
    edge_index = EdgeIndex(G)
    edges = list(G.edges)
    cache = torch.load(p('orders', f'{args.corruption}_seed{args.seed}.pt'), weights_only=False)
    out_path = p('results', f'task_jaccard_{args.corruption}_seed{args.seed}.jsonl')
    with open(out_path, 'w') as out:
        for m in args.methods:
            if m == 'weight':  # task-independent: identical circuits for every task
                continue
            keys = {task: score_key(m, task) for task in args.tasks}
            missing = [k for k in keys.values() if k not in cache]
            if missing:
                raise SystemExit(f'no cached greedy order for {missing}; run run_circuits.py first')
            circuits = {task: IncrementalCircuit(G, [edges[i] for i in cache[key].tolist()], edge_index)
                        for task, key in keys.items()}
            for K in sorted(args.Ks):
                for c in circuits.values():
                    c.advance(K)
                for t1, t2 in itertools.combinations(args.tasks, 2):
                    j, wj = jaccard(circuits[t1], circuits[t2], G)
                    out.write(json.dumps({'type': 'task_jaccard', 'seed': args.seed, 'corruption': args.corruption,
                                          'method': m, 'K': K, 'task': t1, 'task2': t2,
                                          'jaccard': j, 'weighted_jaccard': wj}) + '\n')
    print(f'wrote {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--corruption', choices=['zero', 'random'], default='zero')
    parser.add_argument('--tasks', nargs='+', default=algorithms)
    parser.add_argument('--methods', nargs='+', default=METHODS)
    parser.add_argument('--Ks', type=int, nargs='+', default=NOTEBOOK_KS)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--ablation', choices=['zero', 'patch'], default='zero',
                        help='zero-weight ablation (default) or corrupted-activation patching')
    parser.add_argument('--cross_corruption', action='store_true',
                        help='Jaccard between zero- and random-scored circuits (needs both orders caches)')
    parser.add_argument('--task_jaccard', action='store_true',
                        help='Jaccard between tasks for each method (notebook cells 5-7; needs the orders cache)')
    parser.add_argument('--allow_missing', action='store_true',
                        help='skip methods without scores instead of failing')
    args = parser.parse_args()
    if args.cross_corruption:
        run_cross_corruption(args)
    elif args.task_jaccard:
        run_task_jaccard(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
