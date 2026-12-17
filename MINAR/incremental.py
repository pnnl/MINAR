'''
Incremental circuits: grow a circuit and its weight masks in place as K increases.

Greedy circuits are nested: the greedy circuit with K edges (before pruning) is a prefix of the greedy
order (`greedy_order` / `greedy_edge_order`). So instead of building a `Circuit` per K, walk the order once.

Pruning (`Circuit(..., prune=True)`) repeatedly removes non-input nodes with no incoming edges and
non-output nodes with no outgoing edges. For a greedy circuit grown from the outputs every edge's head
already reaches an output, so pruning only removes edges whose tail is not reachable from a root (a node
in `G.layers[0]` or with 'input' in its name). `IncrementalCircuit` maintains exactly that set: an edge
becomes active once its tail is reachable, and activating it may make further pending edges active.

Addition edges are connectors with `connectors=True` (see `MINAR.ComputationGraph`): they do not count
towards K or `n_edges`, are kept in `connectors` instead of `active`, and are never masked.
`connectors=False` reproduces the original MINAR circuits (`Circuit(..., connectors=False)`).

Masks are `{module name: Tensor}` with the weight's shape, 1 = edge in the circuit (CPU); see
`EdgeIndex` and `MINAR.ComputationGraph.module_grid` for the layout. `masked` applies them by zeroing
weights; `MINAR.patching.patched` by patching in corrupted activations.
'''
import itertools
from collections import defaultdict
from contextlib import contextmanager
from typing import Optional

import networkx as nx
import torch

from .ComputationGraph import (addition_edges, greedy_edge_order, greedy_order, is_addition,  # noqa: F401
                               module_grid, open_connectors, order_prefix, sorted_edges_by_score)
from .utils import backtrack_path, longest_path_dp


class EdgeIndex:
    '''
    Maps each maskable computation edge `(u, v)` of `G` to its weight entry `(module name, row, col)`,
    with the convention of `Circuit` (`module_grid`): rows are the module's nodes sorted by index, columns
    the non-addition predecessors in order of first appearance. Addition edges are not weights and are
    not maskable.

    Attributes:
        entries (dict): `{(u, v): (name, i, j)}`
        shapes (dict): `{name: weight shape}`
    '''
    def __init__(self, G):
        self.entries = {}
        self.shapes = {}
        for name, module in G.modules.items():
            if getattr(module, 'weight', None) is None:
                continue
            input_list, module_nodes = module_grid(G, name)
            for (j, u), (i, v) in itertools.product(enumerate(input_list), enumerate(module_nodes)):
                if G.has_edge(u, v):
                    self.entries[(u, v)] = (name, i, j)
            self.shapes[name] = tuple(module.weight.shape)

    def empty_masks(self) -> dict:
        '''All-zero masks (no edge in the circuit), on the CPU.'''
        return {name: torch.zeros(shape) for name, shape in self.shapes.items()}

    def masks(self, edges) -> dict:
        '''Masks with 1 at the weight entry of every edge of `edges` (edges without an entry are ignored).'''
        masks = self.empty_masks()
        for e in edges:
            entry = self.entries.get(e)
            if entry is not None:
                name, i, j = entry
                masks[name][i, j] = 1.0
        return masks


class IncrementalCircuit:
    '''
    Greedy circuit (with MINAR's pruning) that grows as K increases.

    Args:
        G: computation graph
        order (list): greedy edge order (from `greedy_order` with the same `connectors`)
        edge_index (EdgeIndex, optional): edge -> weight entry map for G (default: `EdgeIndex(G)`)
        connectors (bool): addition edges are connectors: they do not count towards K and go to
            `connectors` instead of `active`. False: MINAR (every edge counts). (Default: `True`)

    Attributes (after `advance(K)`):
        active (set): the circuit's weight edges (every edge with `connectors=False`) after pruning
        connectors (set): the circuit's addition edges after pruning (empty with `connectors=False`)
        masks (dict): `{module name: mask}`, 1 = edge in the circuit (CPU)
        n_edges (int): `len(active)`
    `active | connectors` equals the edge set of `Circuit(model, G, K=K, key=..., connectors=...)`.
    '''
    def __init__(self, G, order, edge_index: Optional[EdgeIndex] = None, connectors: bool = True):
        self.G = G
        self.order = order
        self.edge_index = EdgeIndex(G) if edge_index is None else edge_index
        self.use_connectors = connectors
        layer0 = set(G.layers[0])
        self.is_root = lambda v: v in layer0 or 'input' in v
        self.K = 0    # weight edges (all edges if connectors=False) taken from the order
        self.pos = 0  # position in the order
        self.active = set()
        self.connectors = set()
        self.reachable = set()
        self.pending = defaultdict(list)
        self.masks = self.edge_index.empty_masks()  # 1 = edge in circuit (CPU)

    def _is_connector(self, u, v):
        return self.use_connectors and is_addition(self.G, u, v)

    def _activate(self, edge):
        stack = [edge]
        while stack:
            u, v = stack.pop()
            if self._is_connector(u, v):
                self.connectors.add((u, v))
            else:
                self.active.add((u, v))
            entry = self.edge_index.entries.get((u, v))
            if entry is not None:
                name, i, j = entry
                self.masks[name][i, j] = 1.0
            if v not in self.reachable:
                self.reachable.add(v)
                stack.extend(self.pending.pop(v, []))

    def advance(self, K):
        '''Take weight edges from the order until K have been taken (connectors on the way are free); returns self.'''
        assert K >= self.K, 'circuits can only grow'
        while self.pos < len(self.order):
            u, v = self.order[self.pos]
            connector = self._is_connector(u, v)
            if not connector and self.K >= K:
                break
            self.pos += 1
            self.K += not connector
            if self.is_root(u) or u in self.reachable:
                self._activate((u, v))
            else:
                self.pending[u].append((u, v))
        return self

    @property
    def n_edges(self):
        return len(self.active)

    @property
    def edges(self):
        '''`active | connectors`.'''
        return self.active | self.connectors


@contextmanager
def masked(G, masks, mode, device=None):
    '''
    Temporarily multiply the weights of `G.modules` by `masks` (mode='circuit': keep only
    circuit edges) or `1 - masks` (mode='ablate': remove circuit edges). Equivalent to
    `Circuit.forward` / `Circuit.ablate_circuit`; biases are untouched.

    Args:
        G: computation graph (its `modules` are masked)
        masks (dict): `{module name: mask}`, 1 = circuit edge
        mode (str): 'circuit' or 'ablate'
        device (optional): device of the weights (default: each weight's device)
    '''
    assert mode in ('circuit', 'ablate')
    originals = {}
    try:
        for name, mask in masks.items():
            module = G.modules[name]
            originals[name] = module.weight.data.clone()
            m = mask.to(device if device is not None else module.weight.device)
            module.weight.data *= m if mode == 'circuit' else 1 - m
        yield
    finally:
        for name, w in originals.items():
            G.modules[name].weight.data.copy_(w)


# ---------------------------------------------------------------------------
# Top-K and longest-path circuits (`Circuit(..., circuit_algorithm='top_K' / 'longest_path')`)
# ---------------------------------------------------------------------------
def prune_edges(G, edges):
    '''
    MINAR's pruning of the circuit with edge set `edges`: repeatedly remove nodes with no incoming
    edges that are not roots (`G.layers[0]` or 'input' in the name) and nodes with no outgoing edges
    that are not outputs (`G.layers[-1]`). On a DAG the fixpoint keeps exactly the edges (u, v) with
    u reachable from a root and v reaching an output within `edges`.
    '''
    layer0, outputs = set(G.layers[0]), set(G.layers[-1])
    succ, pred = defaultdict(list), defaultdict(list)
    for u, v in edges:
        succ[u].append(v)
        pred[v].append(u)

    def closure(starts, nbrs):
        seen, stack = set(starts), list(starts)
        while stack:
            for w in nbrs[stack.pop()]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        return seen

    forward = closure([u for u in succ if u in layer0 or 'input' in u], succ)
    backward = closure([v for v in pred if v in outputs], pred)
    return {(u, v) for u, v in edges if u in forward and v in backward}


class _EdgeSetCircuit:
    '''
    Circuit given by a raw (unpruned) edge set; `active` / `masks` / `n_edges` after pruning.
    connectors=True: the open connectors (`open_connectors` of the outputs and the endpoints of the raw
    edges, as in `Circuit`) are added before pruning, which keeps those whose tail is fed; kept addition
    edges go to `connectors`, not `active`, and are not counted. False: MINAR (only the raw edges).
    '''
    def __init__(self, G, edge_index=None, connectors=True):
        self.G = G
        self.edge_index = EdgeIndex(G) if edge_index is None else edge_index
        self.use_connectors = connectors
        self.addition = addition_edges(G) if connectors else set()
        self.outputs = set(G.layers[-1])
        self.raw = set()
        self.K = 0
        self.active = set()
        self.connectors = set()
        self.masks = self.edge_index.empty_masks()

    def _ranked(self, sorted_edges):
        '''The ranked (selectable) edges: all of them, or all but the addition edges with connectors.'''
        return [e for e, _ in sorted_edges if e not in self.addition]

    def _update(self):
        opened = set()
        if self.use_connectors:
            opened = open_connectors(self.G, self.outputs | {v for e in self.raw for v in e})
        kept = prune_edges(self.G, self.raw | opened)
        self.active = kept - self.addition
        self.connectors = kept & self.addition
        self.masks = self.edge_index.masks(self.active)

    @property
    def n_edges(self):
        return len(self.active)

    @property
    def edges(self):
        '''`active | connectors`.'''
        return self.active | self.connectors


class TopKCircuit(_EdgeSetCircuit):
    '''The K highest-|score| edges, pruned (`Circuit(..., circuit_algorithm='top_K')`), grown incrementally.'''
    def __init__(self, G, key, edge_index=None, use_abs=True, connectors=True):
        super().__init__(G, edge_index, connectors)
        self.sorted_edges = self._ranked(sorted_edges_by_score(G, key, use_abs))

    def advance(self, K):
        assert K >= self.K, 'circuits can only grow'
        self.raw.update(self.sorted_edges[self.K:K])
        self.K = K
        self._update()
        return self


class LongestPathCircuit(_EdgeSetCircuit):
    '''
    `Circuit(..., circuit_algorithm='longest_path')` grown incrementally. `include_all_outputs` defaults
    to False here (`Circuit` defaults to True: start from the longest path into every output node).

    For each of the K highest-|score| edges (u, v) not yet in the circuit, add the path
    longest_path(layer0 -> u) + longest_path(v -> outputs). The circuits are nested in K, and the paths
    depend only on u and on v respectively: every layer0 -> u path comes from the same DP (sources =
    layer0), and v -> outputs paths are computed once per distinct v and cached. The paths go through
    addition edges (score 0) as in MINAR; with connectors those are not counted, and addition edges are
    not among the K selected edges.
    '''
    def __init__(self, G, key, edge_index=None, use_abs=True, include_all_outputs=False, connectors=True):
        super().__init__(G, edge_index, connectors)
        self.sorted_edges = self._ranked(sorted_edges_by_score(G, key, use_abs))
        self.weights = nx.get_edge_attributes(G, key)
        _, self.pre_pred = longest_path_dp(G, G.layers[0], top_sort=G.layers, weights=self.weights)
        self.post_cache = {}
        self.pos = 0  # position in sorted_edges
        if include_all_outputs:
            for output in G.layers[-1]:
                self._add_path(backtrack_path(self.pre_pred, output))
        self._update()

    def _post_path(self, v):
        if v not in self.post_cache:
            distances, predecessors = longest_path_dp(self.G, [v], top_sort=self.G.layers, weights=self.weights)
            # max() over the targets in `utils.longest_path`: first target with the largest distance
            end = max(self.G.layers[-1], key=lambda t: distances[t])
            self.post_cache[v] = backtrack_path(predecessors, end)
        return self.post_cache[v]

    def _add_path(self, path):
        # consecutive pairs that are not edges of G (a v that reaches no output gives the path
        # [..., u, output]) are dropped, as `edge_subgraph` does in `Circuit`
        self.raw.update(e for e in zip(path, path[1:]) if self.G.has_edge(*e))

    def advance(self, K):
        assert K >= self.K, 'circuits can only grow'
        while self.K < K and self.pos < len(self.sorted_edges):
            u, v = self.sorted_edges[self.pos]
            self.pos += 1
            if (u, v) not in self.raw:
                self._add_path(backtrack_path(self.pre_pred, u) + self._post_path(v))
                self.K += 1
        self._update()
        return self
