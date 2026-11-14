'''
Circuit-selection algorithms (rerun of new_experiments/salsa-clrs_ablations.ipynb): top-K and
longest-path circuits with the corrected scores, grown incrementally over the K grid
(incremental_circuits.TopKCircuit / LongestPathCircuit; checked against MINAR by verify_algorithms.py)
and evaluated as in run_circuits.py (zero-weight ablation, evaluation samples 128..255).
Greedy circuits are the ones in results/{corruption}_seed{seed}.jsonl and are not recomputed.

    python run_circuit_algorithms.py --seed 0          # zero corruption, weight_grad / EAP / EAP-IG

One JSON row per (task, method, algorithm, K) in results/algorithms_{corruption}_seed{seed}.jsonl,
plus one 'build' row per (task, method, algorithm) with the construction time; reruns skip done rows.
'''
import argparse
import json
import os
import time

import torch

from common import algorithms, build_graph, build_model, load_all_scores, p
from incremental_circuits import EdgeIndex, LongestPathCircuit, TopKCircuit
from run_circuits import NOTEBOOK_KS, TaskEvaluator, circuit_metrics, score_key

BUILDERS = {'top_K': TopKCircuit, 'longest_path': LongestPathCircuit}
METHODS = ['weight_grad', 'EAP', 'EAP-IG']  # salsa-clrs_ablations.ipynb


def read_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r['type'] == 'metric':
                    done.add((r['task'], r['method'], r['algorithm'], r['K']))
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--corruption', choices=['zero', 'random'], default='zero')
    parser.add_argument('--tasks', nargs='+', default=algorithms)
    parser.add_argument('--methods', nargs='+', default=METHODS)
    parser.add_argument('--algorithms', nargs='+', default=list(BUILDERS), choices=list(BUILDERS))
    parser.add_argument('--Ks', type=int, nargs='+', default=NOTEBOOK_KS)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device)
    model = build_model(args.seed, device)
    G = build_graph(model)
    load_all_scores(G, args.seed, args.corruption)
    edge_index = EdgeIndex(G)
    out_path = p('results', f'algorithms_{args.corruption}_seed{args.seed}.jsonl')
    done = read_done(out_path)
    Ks = sorted(args.Ks)
    tag = f'[seed {args.seed} {args.corruption}]'

    with open(out_path, 'a') as out:
        for task in args.tasks:
            evaluator = None
            for method in args.methods:
                for algorithm in args.algorithms:
                    if all((task, method, algorithm, K) in done for K in Ks):
                        continue
                    if evaluator is None:
                        evaluator = TaskEvaluator(model, G, task, device)
                    t0 = time.time()
                    circuit = BUILDERS[algorithm](G, score_key(method, task), edge_index)
                    build_time, eval_time = time.time() - t0, 0.0
                    rows = []
                    for K in Ks:
                        t = time.time()
                        circuit.advance(K)
                        build_time += time.time() - t
                        if (task, method, algorithm, K) in done:
                            continue
                        t = time.time()
                        rows.append({'type': 'metric', 'seed': args.seed, 'corruption': args.corruption,
                                     'task': task, 'method': method, 'algorithm': algorithm, 'K': K,
                                     **circuit_metrics(evaluator, circuit)})
                        eval_time += time.time() - t
                    build = {'type': 'build', 'seed': args.seed, 'corruption': args.corruption, 'task': task,
                             'method': method, 'algorithm': algorithm, 'build_s': build_time, 'eval_s': eval_time}
                    if algorithm == 'longest_path':
                        build['post_path_dps'] = len(circuit.post_cache)
                    for row in rows + [build]:
                        out.write(json.dumps(row) + '\n')
                    out.flush()
                    chars = ' '.join(f"{r['K']}:{r['char_score']:.2f}" for r in rows)
                    print(f'{tag} {task} {method} {algorithm}: build {build_time:.0f}s, eval {eval_time:.0f}s; '
                          f'char {chars}', flush=True)


if __name__ == '__main__':
    main()
