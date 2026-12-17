'''
Heap-based order of MINAR's greedy circuit algorithm.

Greedy circuits are nested: the K-edge greedy circuit (before pruning) is the first K edges of this order, so
one order per (graph, score) gives every K. `run_bf_checks.OrderedCircuit` builds MINAR circuits from it, and
`verify_bf.py` checks that they equal MINAR's `Circuit(..., K=K)`.
'''
import heapq
from typing import Optional

import networkx as nx


def greedy_edge_order(G: nx.DiGraph, sorted_edges: list, K: Optional[int] = None) -> list:
    '''
    Order in which the greedy circuit algorithm adds edges: starting from the output layer `G.layers[-1]`,
    repeatedly add the highest-ranked edge whose head is already in the circuit. Equivalent to MINAR's O(K E)
    rescan, since the frontier only grows and ranks are fixed by `sorted_edges` (ties broken by position).

    Args:
        G: computation graph with a `layers` attribute
        sorted_edges: list of `(edge, score)` pairs sorted by score (descending)
        K: maximum number of edges to return (default: the full order)
    '''
    rank = {edge: r for r, (edge, _) in enumerate(sorted_edges)}
    circuit_nodes = set(G.layers[-1])
    heap = [(rank[(u, v)], (u, v)) for v in circuit_nodes for u in G.predecessors(v) if (u, v) in rank]
    heapq.heapify(heap)
    order = []
    K = len(rank) if K is None else K
    while len(order) < K and heap:
        _, (u, v) = heapq.heappop(heap)
        order.append((u, v))
        if u not in circuit_nodes:
            circuit_nodes.add(u)
            for w in G.predecessors(u):
                if (w, u) in rank:
                    heapq.heappush(heap, (rank[(w, u)], (w, u)))
    return order
