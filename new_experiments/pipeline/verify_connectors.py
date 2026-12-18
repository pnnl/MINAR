'''
Checks for addition edges as connectors (MINAR.ComputationGraph docstring), seeds 0-2, zero corruption (CPU):
  1. heap greedy order == brute-force greedy with destination membership (rescan of all ranked edges
     at every step), and the pruned circuits agree
  2. unweighted tasks (edge_attr = 0, so its edges score 0 for every gradient method): greedy, top-K
     and longest-path circuits are the same as MINAR's (connectors=False) at every K
  3. weighted tasks: invariants (every selected edge_attr -> lin edge has its connector; every kept
     connector is fed; n_edges and masks count weight edges only; the full order gives all-ones masks)
     and how many edge_attr edges the circuits now contain

    python verify_connectors.py
'''
import sys
import time

import numpy as np
import torch

from common import build_graph, build_model, load_all_scores
from MINAR.incremental import (EdgeIndex, IncrementalCircuit, LongestPathCircuit, TopKCircuit, greedy_order,
                               is_addition, prune_edges, sorted_edges_by_score)
from run_circuits import NOTEBOOK_KS, score_key

UNWEIGHTED = ['bfs', 'dfs', 'articulation_points', 'bridges']
WEIGHTED = ['dijkstra', 'mst_prim', 'bellman_ford']
GRADIENT_METHODS = ['weight_grad', 'EAP', 'EAP-IG']
ok = True


def check(name, cond, detail=''):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)


def brute_force_greedy(G, key, K):
    '''Destination-membership greedy by rescanning: returns (weight edges in order, opened connectors).'''
    addition = [(u, v) for u, v, d in G.edges(data=True) if d.get('addition', False)]
    ranked = [e for e, _ in sorted_edges_by_score(G, key) if not is_addition(G, *e)]
    names = list(G.nodes)
    nid = {n: i for i, n in enumerate(names)}
    heads = np.array([nid[v] for _, v in ranked])
    in_circuit = np.zeros(len(names), bool)
    taken = np.zeros(len(ranked), bool)
    opened, chosen = set(), []

    def close():  # open every addition edge whose destination is in the circuit, until nothing changes
        changed = True
        while changed:
            changed = False
            for u, v in addition:
                if in_circuit[nid[v]] and (u, v) not in opened:
                    opened.add((u, v))
                    in_circuit[nid[u]] = True
                    changed = True

    in_circuit[[nid[v] for v in G.layers[-1]]] = True
    close()
    while len(chosen) < K:
        i = int(np.argmax(in_circuit[heads] & ~taken))  # first ranked edge on the frontier
        taken[i] = True
        chosen.append(ranked[i])
        in_circuit[nid[ranked[i][0]]] = True
        close()
    return chosen, opened


device = torch.device('cpu')
for seed in range(3):
    model = build_model(seed, device)
    G = build_graph(model)
    load_all_scores(G, seed, 'zero')
    E = EdgeIndex(G)
    addition = {(u, v) for u, v, d in G.edges(data=True) if d.get('addition', False)}

    # 1. brute force (seed 0, one weighted and one unweighted task)
    if seed == 0:
        for task, K in [('dijkstra', 3000), ('bfs', 1000)]:
            key = score_key('EAP-IG', task)
            t = time.time()
            chosen, opened = brute_force_greedy(G, key, K)
            order = greedy_order(G, key)
            heap_weight_edges = [e for e in order if not is_addition(G, *e)][:K]
            ic = IncrementalCircuit(G, order, E).advance(K)
            kept = prune_edges(G, set(chosen) | opened)
            check(f'seed {seed} {task} K={K}: heap order == brute force', heap_weight_edges == chosen,
                  f'({time.time() - t:.0f}s)')
            check(f'seed {seed} {task} K={K}: pruned circuits agree',
                  ic.active == kept - addition and ic.connectors == kept & addition,
                  f'({ic.n_edges} weight edges, {sum(u == "edge_attr" for u, _ in ic.active)} from edge_attr, '
                  f'{len(ic.connectors)} connectors)')

    # 2. unweighted tasks: same circuits as MINAR (greedy for all gradient methods; top-K and
    #    longest path for EAP-IG on seed 0, the slow part)
    same = True
    for task in UNWEIGHTED:
        for m in GRADIENT_METHODS + ['weight_grad-per_sample', 'EAP-per_sample', 'EAP-IG-per_sample']:
            key = score_key(m, task)
            if key not in G.edges[next(iter(G.edges))]:
                continue
            new = IncrementalCircuit(G, greedy_order(G, key), E)
            old = IncrementalCircuit(G, greedy_order(G, key, connectors=False), E, connectors=False)
            for K in NOTEBOOK_KS:
                new.advance(K)
                old.advance(K)
                same &= new.active == old.active and all(torch.equal(new.masks[n], old.masks[n]) for n in new.masks)
    check(f'seed {seed} unweighted tasks: greedy circuits == MINAR (all gradient methods, all K)', same)
    if seed == 0:
        for cls in [TopKCircuit, LongestPathCircuit]:
            for task in ['bfs', 'dfs']:
                key = score_key('EAP-IG', task)
                new, old = cls(G, key, E), cls(G, key, E, connectors=False)
                same = True
                for K in [1000, 5000, 10000]:
                    new.advance(K)
                    old.advance(K)
                    same &= new.active == old.active - addition
                check(f'seed {seed} {task} {cls.__name__}: weight edges == MINAR (K=1000/5000/10000)', same,
                      f'(MINAR also counts {len(old.active & addition)} addition edges at K=10000)')

    # 3. weighted tasks: invariants and edge_attr content at K=10000
    counts = {}
    for task in WEIGHTED:
        for m in ['weight_grad', 'EAP', 'EAP-IG']:
            key = score_key(m, task)
            circuits = {'greedy': IncrementalCircuit(G, greedy_order(G, key), E).advance(10000)}
            if seed == 0 and m == 'EAP-IG':
                circuits['top_K'] = TopKCircuit(G, key, E).advance(10000)
                circuits['longest_path'] = LongestPathCircuit(G, key, E).advance(10000)
            for alg, c in circuits.items():
                ea = [(u, v) for u, v in c.active if u == 'edge_attr']
                fed = all(any(w == u for w, _ in c.connectors) for _, u in ea)  # lin node -> its connector kept
                tails_fed = all(u in G.layers[0] or 'input' in u or any(x == u for _, x in c.active)
                                for u, _ in c.connectors)
                count_ok = not (c.active & addition) and \
                    sum(float(mk.sum()) for mk in c.masks.values()) == len(c.active)
                ok_all = fed and tails_fed and count_ok
                if not ok_all:
                    check(f'seed {seed} {task} {m} {alg} invariants', False, f'(fed {fed}, tails {tails_fed}, count {count_ok})')
                counts[(task, m, alg)] = (len(ea), len(c.connectors), c.n_edges)
    check(f'seed {seed} weighted tasks: invariants (K=10000)', True)
    for (task, m, alg), (n_ea, n_conn, n) in counts.items():
        print(f'      {task:12} {m:11} {alg:12}: {n_ea:3d} edge_attr edges, {n_conn:4d} connectors, {n} weight edges')

    full = IncrementalCircuit(G, greedy_order(G, 'weight'), E)
    full.advance(len(full.order))
    check(f'seed {seed} full greedy order: all-ones masks', all(bool((mk == 1).all()) for mk in full.masks.values()),
          f'({full.n_edges} weight edges, {len(full.connectors)} connectors)')

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
