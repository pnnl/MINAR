'''
Checks for the incremental top-K and longest-path circuits of run_circuit_algorithms.py (seed 0, zero corruption; GPU):
  1. TopKCircuit / LongestPathCircuit (MINAR.incremental) == MINAR's `Circuit` with circuit_algorithm 'top_K' /
     'longest_path' (`SALSACLRSCircuit`, prune=True, include_all_outputs=False), edges and masks, with addition edges
     as connectors (default) and, for top-K, without
  2. their metrics reproduce results/algorithms_zero_seed0.jsonl

    python verify_algorithms.py [top_K] [longest_path]
'''
import json
import sys
import time

import torch

from common import build_graph, build_model, load_all_scores, p
import SALSACLRSComputationGraph as SC  # on sys.path via common
from MINAR.incremental import EdgeIndex, LongestPathCircuit, TopKCircuit
from run_circuits import TaskEvaluator, circuit_metrics, score_key

SEED = 0
TASKS = ['bfs', 'dijkstra', 'bridges']
METHODS = ['EAP-IG', 'weight_grad']
KS = [1000, 5000, 10000]
CIRCUIT_TASKS, CIRCUIT_KS = ['bfs', 'dijkstra'], [1000, 5000]  # MINAR longest-path Circuit takes ~1 min per K
BUILDERS = {'top_K': TopKCircuit, 'longest_path': LongestPathCircuit}
if len(sys.argv) > 1:
    BUILDERS = {a: BUILDERS[a] for a in sys.argv[1:]}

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


stored = {}
with open(p('results', f'algorithms_zero_seed{SEED}.jsonl')) as f:
    for r in map(json.loads, f):
        if r['type'] == 'metric':
            stored[(r['task'], r['method'], r['algorithm'], r['K'])] = r

for algorithm, builder in BUILDERS.items():
    # 1. incremental == Circuit
    for task in CIRCUIT_TASKS:
        for method in METHODS:
            key = score_key(method, task)
            for connectors in ([True, False] if algorithm == 'top_K' else [True]):
                c = builder(G, key, E, connectors=connectors)
                for K in CIRCUIT_KS:
                    c.advance(K)
                    t = time.time()
                    C = SC.SALSACLRSCircuit(model, G, K, key=key, circuit_algorithm=algorithm, prune=True,
                                            include_all_outputs=False, connectors=connectors)
                    same = set(C.edges) == c.edges and all(torch.equal(m.cpu(), c.masks[n]) for n, m in C.edge_masks().items())
                    check(f'{algorithm} {task} {method} K={K} connectors={connectors}: incremental == Circuit', same,
                          f'({c.n_edges} weight edges, {len(c.connectors)} connectors; Circuit {time.time() - t:.0f}s)')
    # 2. stored metrics
    max_diff, worst = 0.0, None
    for task in TASKS:
        evaluator = TaskEvaluator(model, G, task, device)
        for method in METHODS:
            c = builder(G, score_key(method, task), E)
            for K in KS:
                c.advance(K)
                r, ref = circuit_metrics(evaluator, c), stored[(task, method, algorithm, K)]
                if r['n_edges'] != ref['n_edges']:
                    max_diff, worst = float('inf'), (task, method, K, 'n_edges', r['n_edges'], ref['n_edges'])
                for k in ['acc_circuit', 'acc_ablate', 'fid_circuit', 'fid_ablate', 'char_score']:
                    if abs(r[k] - ref[k]) > max_diff:
                        max_diff, worst = abs(r[k] - ref[k]), (task, method, K, k, r[k], ref[k])
    check(f'{algorithm} metrics reproduce results/algorithms_zero_seed{SEED}.jsonl', max_diff < 1e-5,
          f'(max |diff| {max_diff:.1e}; worst {worst})')

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
