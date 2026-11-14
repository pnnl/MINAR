'''
Per-task circuit analysis of the shared processor of a MultiTaskDPGNN (LCS / SW / NW), in the style of
salsa_clrs_eap_fix/run_circuits.py.

1. Score the processor graph per task (weight_grad, EAP, EAP-IG; textbook EAP), cached in scored/.
2. Greedy orders per (task, method), cached in orders/.
3. Walk the K grid ascending with all (task, method) circuits grown incrementally in lockstep; at each K
   evaluate circuit / ablated model on val (ID) and test (OOD) and append JSON rows (resumable) to
   results/multitask_{config}_seed{seed}_{corruption}.jsonl:
     'metric'       per (task, method, K): accuracy / MSE / score error vs H, agreement with the full model,
                    Fid^-, Fid^+, characterization score, circuit size
     'jaccard'      method vs method within a task
     'task_jaccard' task vs task within a method
     'stop'         K at which every method's circuit for a task agrees with the full model
                    (>= --stop_agreement on val and test); larger Ks are not evaluated for that task.

    python run_multitask_circuits.py --config lam0.0001_a0.5 --seed 0 --corruption gap
    python run_multitask_circuits.py --config lam0.0001_a0.5 --seed 0 --cross_corruption
'''
import argparse
import itertools
import json
import os
import time

import torch

from MultiTaskComputationGraph import (TASKS, MultiTaskDPGNNComputationGraph, batches_by_steps,
                                       characterization_score, split_metrics)
from incremental_circuits import EdgeIndex, IncrementalCircuit, greedy_order, masked
from model.MultiTaskDPGNN import MultiTaskDPGNN

HERE = os.path.dirname(os.path.abspath(__file__))
# weight_grad / EAP / EAP-IG: |score| after summing over samples (default); -per_sample: |score| per sample, then summed
METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG', 'weight_grad-per_sample', 'EAP-per_sample', 'EAP-IG-per_sample']
KS = [25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12384]


def p(*parts):
    return os.path.join(HERE, *parts)


def score_key(method, task):
    return 'weight' if method == 'weight' else f'{method}_{task}'


def load_model(config, seed, device):
    model = MultiTaskDPGNN().to(device)
    model.load_state_dict(torch.load(p('checkpoints', 'multitask', config, f'seed_{seed}', 'best_model.pt'),
                                     map_location=device))
    model.eval()
    return model


def ensure_scores(G, args, tasks, methods):
    '''Score missing (method, task) pairs once; cache {(u, v): {key: score}} in scored/.'''
    path = p('scored', f'multitask_{args.config}_seed{args.seed}_{args.corruption}.pt')
    saved = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    present = set(next(iter(saved.values())).keys()) if saved else set()
    clean = [d.to(args.device) for d in torch.load(p('data_clean', 'multitask_clean.pt'), weights_only=False)]
    corrupted = [d.to(args.device) for d in
                 torch.load(p('data_corrupted', f'multitask_{args.corruption}.pt'), weights_only=False)]
    for task in tasks:
        for m in methods:
            key = score_key(m, task)
            if m == 'weight' or key in present:
                continue
            t = time.time()
            per_sample = m.endswith('-per_sample')  # '-per_sample': |score| per sample, then summed
            which = m[:-len('-per_sample')] if per_sample else m
            kwargs = {'steps': args.ig_steps} if which == 'EAP-IG' else {}
            G.calculate_scores(task, clean, corrupted, which=which, key=key,
                               abs_mode='per_sample' if per_sample else 'after', **kwargs)
            for u, v, d in G.edges(data=True):
                saved.setdefault((u, v), {})[key] = d[key]
            os.makedirs(p('scored'), exist_ok=True)
            torch.save(saved, path + '.tmp')
            os.replace(path + '.tmp', path)
            present.add(key)
            print(f'[{args.config} s{args.seed} {args.corruption}] scored {key} in {time.time() - t:.1f}s', flush=True)
    for (u, v), attrs in saved.items():
        G.edges[(u, v)].update(attrs)


def load_orders(G, path, keys):
    edges = list(G.edges)
    cached = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    if any(k not in cached for k in keys):
        edge_id = {e: i for i, e in enumerate(edges)}
        for k in keys:
            if k not in cached:
                cached[k] = torch.tensor([edge_id[e] for e in greedy_order(G, k)], dtype=torch.int32)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(cached, path)
    return {k: [edges[i] for i in cached[k].tolist()] for k in keys}


def jaccard(c1, c2, G):
    inter, union = c1.active & c2.active, c1.active | c2.active
    weight = lambda edges: sum(abs(G.edges[e]['weight']) for e in edges)  # noqa: E731
    return (len(inter) / len(union) if union else 1.0, weight(inter) / weight(union) if union else 1.0)


class TaskEvaluator:
    '''Step-count batches for val / test and the full model's outputs (computed once per task).'''
    def __init__(self, model, G, task, splits, device):
        self.model, self.G, self.task, self.device = model, G, task, device
        self.splits = splits
        with torch.no_grad():
            self.reference = {s: [model(b, task).flatten() for b in bs] for s, bs in splits.items()}
        self.model_metrics = {s: split_metrics(self.reference[s], bs, task) for s, bs in splits.items()}

    @torch.no_grad()
    def outputs(self, masks, mode):
        with masked(self.G, masks, mode, self.device):
            return {s: [self.model(b, self.task).flatten() for b in bs] for s, bs in self.splits.items()}

    def evaluate(self, circuit):
        out_c, out_a = self.outputs(circuit.masks, 'circuit'), self.outputs(circuit.masks, 'ablate')
        row = {'n_edges': circuit.n_edges}
        for s, bs in self.splits.items():
            mc = split_metrics(out_c[s], bs, self.task, self.reference[s])
            ma = split_metrics(out_a[s], bs, self.task, self.reference[s])
            fid_circuit, fid_ablate = 1 - mc['agreement'], 1 - ma['agreement']  # Fid^-, Fid^+
            row[s] = {'model': self.model_metrics[s], 'circuit': mc, 'ablate': ma, 'fid_circuit': fid_circuit,
                      'fid_ablate': fid_ablate, 'char_score': characterization_score(fid_circuit, fid_ablate)}
        return row


def read_rows(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f'WARNING: skipping unparsable line in {path}')
    return rows


def run(args):
    device = torch.device(args.device)
    model = load_model(args.config, args.seed, device)
    G = MultiTaskDPGNNComputationGraph(model)
    n_edges_total = G.number_of_edges()
    ensure_scores(G, args, args.tasks, args.methods)
    available = set(next(iter(G.edges(data=True)))[2])
    missing = [score_key(m, t) for t in args.tasks for m in args.methods if score_key(m, t) not in available]
    if missing:
        raise SystemExit(f'missing scores: {missing}')
    E = EdgeIndex(G)
    tag = f'{args.config}_seed{args.seed}_{args.corruption}'
    orders = load_orders(G, p('orders', f'multitask_{tag}.pt'),
                         sorted({score_key(m, t) for t in args.tasks for m in args.methods}))
    circuits = {(t, m): IncrementalCircuit(G, orders[score_key(m, t)], E) for t in args.tasks for m in args.methods}

    val = torch.load(p('data', 'val_alignments.pt'), weights_only=False)[:args.n_val]
    test = torch.load(p('data', 'test_alignments.pt'), weights_only=False)[:args.n_test]
    splits = {'val': batches_by_steps(val, device), 'test': batches_by_steps(test, device)}

    out_path = p('results', f'multitask_{tag}.jsonl')
    os.makedirs(p('results'), exist_ok=True)
    rows = read_rows(out_path)
    done = {(r['type'], r.get('task'), r.get('task2'), r.get('method'), r.get('method2'), r['K']) for r in rows}
    stopped = {r['task']: r['K'] for r in rows if r['type'] == 'stop'}
    evaluators = {}
    base = {'config': args.config, 'seed': args.seed, 'corruption': args.corruption}

    with open(out_path, 'a') as out:
        for K in sorted(args.Ks):
            t0 = time.time()
            for c in circuits.values():
                c.advance(K)
            new = []
            for task in args.tasks:
                if task in stopped and K > stopped[task]:
                    continue
                agreements = []
                for m in args.methods:
                    prev = next((r for r in rows if r['type'] == 'metric' and r['task'] == task
                                 and r['method'] == m and r['K'] == K), None)
                    if prev is None:
                        if task not in evaluators:
                            evaluators[task] = TaskEvaluator(model, G, task, splits, device)
                        prev = {'type': 'metric', **base, 'task': task, 'method': m, 'K': K,
                                'sparsity': 1 - circuits[(task, m)].n_edges / n_edges_total,
                                **evaluators[task].evaluate(circuits[(task, m)])}
                        new.append(prev)
                        rows.append(prev)
                    agreements.append(min(prev[s]['circuit']['agreement'] for s in ('val', 'test')))
                if task not in stopped and min(agreements) >= args.stop_agreement:
                    stopped[task] = K
                    new.append({'type': 'stop', **base, 'task': task, 'K': K, 'min_agreement': min(agreements)})
            for task in args.tasks:
                for m1, m2 in itertools.combinations(args.methods, 2):
                    # symmetric; rows may be stored in either order (switch_abs_default.py renamed the methods)
                    if ('jaccard', task, None, m1, m2, K) not in done and ('jaccard', task, None, m2, m1, K) not in done:
                        j, wj = jaccard(circuits[(task, m1)], circuits[(task, m2)], G)
                        new.append({'type': 'jaccard', **base, 'task': task, 'method': m1, 'method2': m2, 'K': K,
                                    'jaccard': j, 'weighted_jaccard': wj})
            for m in args.methods:
                if m == 'weight':
                    continue
                for t1, t2 in itertools.combinations(args.tasks, 2):
                    if ('task_jaccard', t1, t2, m, None, K) not in done:
                        j, wj = jaccard(circuits[(t1, m)], circuits[(t2, m)], G)
                        new.append({'type': 'task_jaccard', **base, 'task': t1, 'task2': t2, 'method': m, 'K': K,
                                    'jaccard': j, 'weighted_jaccard': wj})
            for r in new:
                out.write(json.dumps(r) + '\n')
            out.flush()
            evaluated = [r for r in new if r['type'] == 'metric']
            if evaluated:
                summary = ' '.join(f"{r['task']}/{r['method']}={r['val']['circuit']['agreement']:.2f}" for r in evaluated)
                print(f'[{tag}] K={K} ({time.time() - t0:.1f}s) val agreement: {summary}', flush=True)
            for r in new:
                if r['type'] == 'stop':
                    print(f"[{tag}] {r['task']}: all circuits agree with the model at K={K}; stopping this task", flush=True)
            if all(t in stopped for t in args.tasks) and all(K >= stopped[t] for t in args.tasks) and args.stop_jaccard:
                break


def run_cross_corruption(args):
    '''Jaccard between gap- and random-scored circuits of the same task / method (needs both orders caches).'''
    device = torch.device(args.device)
    model = load_model(args.config, args.seed, device)
    G = MultiTaskDPGNNComputationGraph(model)
    E = EdgeIndex(G)
    edges = list(G.edges)
    caches = {c: torch.load(p('orders', f'multitask_{args.config}_seed{args.seed}_{c}.pt'), weights_only=False)
              for c in ['gap', 'random']}
    out_path = p('results', f'multitask_cross_{args.config}_seed{args.seed}.jsonl')
    with open(out_path, 'w') as out:
        for task in args.tasks:
            for m in args.methods:
                key = score_key(m, task)
                if m == 'weight' or any(key not in c for c in caches.values()):
                    continue
                cg = IncrementalCircuit(G, [edges[i] for i in caches['gap'][key].tolist()], E)
                cr = IncrementalCircuit(G, [edges[i] for i in caches['random'][key].tolist()], E)
                for K in sorted(args.Ks):
                    j, wj = jaccard(cg.advance(K), cr.advance(K), G)
                    out.write(json.dumps({'type': 'cross', 'config': args.config, 'seed': args.seed, 'task': task,
                                          'method': m, 'K': K, 'jaccard': j, 'weighted_jaccard': wj}) + '\n')
    print(f'wrote {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='checkpoints/multitask/<config>/seed_<seed>/best_model.pt')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--corruption', choices=['gap', 'random', 'zero'], default='gap',
                        help='zero: tokens and edge_attr zeroed (generate_corrupted_data.py --zero_from_clean)')
    parser.add_argument('--tasks', nargs='+', default=list(TASKS))
    parser.add_argument('--methods', nargs='+', default=METHODS)
    parser.add_argument('--Ks', type=int, nargs='+', default=KS)
    parser.add_argument('--stop_agreement', type=float, default=0.999,
                        help='stop a task once every circuit agrees with the model on this fraction of cells (val & test)')
    parser.add_argument('--stop_jaccard', action='store_true',
                        help='also stop computing Jaccard rows once every task has stopped (default: full K grid)')
    parser.add_argument('--ig_steps', type=int, default=20)
    parser.add_argument('--n_val', type=int, default=200)
    parser.add_argument('--n_test', type=int, default=100)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--cross_corruption', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.cross_corruption:
        run_cross_corruption(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
