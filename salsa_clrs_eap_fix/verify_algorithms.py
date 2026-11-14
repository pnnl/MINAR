'''
Checks for the incremental top-K and longest-path circuits (seed 0, zero corruption, library scores,
for which new_experiments/ has cached MINAR circuits and metrics from salsa-clrs_ablations.ipynb):
  1. TopKCircuit / LongestPathCircuit == cached MINAR top_K / longest_path circuits (prune=True)
  2. their Fid^- / Fid^+ reproduce the notebook's metrics
'''
import os
import time

import torch

from common import NEW_EXPERIMENTS, build_graph, build_model, load_all_scores
from incremental_circuits import EdgeIndex, LongestPathCircuit, TopKCircuit
from run_circuits import TaskEvaluator, circuit_metrics, score_key

SEED = 0
TASKS = ['bfs', 'dijkstra', 'bridges']
METHODS = [('EAP-IG', 'EAP-IG-lib'), ('weight_grad', 'weight_grad')]  # (notebook name, name here)
KS = [1000, 5000, 10000]
BUILDERS = {'top_K': TopKCircuit, 'longest_path': LongestPathCircuit}
if len(__import__('sys').argv) > 1:
    BUILDERS = {a: BUILDERS[a] for a in __import__('sys').argv[1:]}

device = torch.device('cuda')
model = build_model(SEED, device)
G = build_graph(model)
load_all_scores(G, SEED, 'zero')
E = EdgeIndex(G)
ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


mdir = os.path.join(NEW_EXPERIMENTS, 'metrics')
for algorithm, builder in BUILDERS.items():
    suffix = f'{algorithm}_new_prune=True_model_in_progress_199_seed_{SEED}.pt'
    t = time.time()
    cached = torch.load(os.path.join(NEW_EXPERIMENTS, 'circuits', f'salsa_clrs_circuits_{suffix}'),
                        map_location='cpu', weights_only=False)
    old = {k: torch.load(os.path.join(mdir, f'val_{k}_{suffix}'), weights_only=False)
           for k in ['fid_circuit', 'fid_ablate']}
    print(f'loaded cached {algorithm} circuits in {time.time() - t:.0f}s', flush=True)
    max_diff = 0.0
    for task in TASKS:
        evaluator = TaskEvaluator(model, G, task, device)
        for nb_method, method in METHODS:
            t = time.time()
            c = builder(G, score_key(method, task), E, connectors=False)  # MINAR
            for K in KS:
                c.advance(K)
                ref = cached[(task, K, nb_method)]
                check(f'{algorithm} {task} {nb_method} K={K}', set(ref.edges) == c.active,
                      f'({ref.number_of_edges()} vs {c.n_edges} edges, {time.time() - t:.1f}s so far)')
                r = circuit_metrics(evaluator, c)
                for k in old:
                    max_diff = max(max_diff, abs(r[k] - old[k][(task, K, nb_method)]))
    check(f'{algorithm} metrics reproduce the notebook', max_diff < 1e-4, f'(max |diff| {max_diff:.1e})')
    del cached

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
