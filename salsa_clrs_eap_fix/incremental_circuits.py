'''
Incremental greedy circuits.

Greedy circuits are nested: the greedy circuit with K edges (before pruning) is the first K
edges of the greedy order (`ComputationGraph.greedy_edge_order`). So instead of building a
`Circuit` per K, we walk the order once and grow the circuit and its weight masks in place.

Pruning (`Circuit(..., prune=True)`) repeatedly removes non-input nodes with no incoming
edges and non-output nodes with no outgoing edges. For a greedy circuit grown from the
outputs every edge's head already reaches an output, so pruning only removes edges whose
tail is not reachable from a root (a node in `G.layers[0]` or with 'input' in its name).
`IncrementalCircuit` maintains exactly that set: an edge becomes active once its tail is
reachable, and activating it may make further pending edges active.

Addition edges (destination membership, the default `connectors=True`)
-----------------------------------------------------------------------
Addition (residual) edges carry no weight: they are never masked, so they are present in every
evaluated circuit. MINAR still ranks them like weight edges, with score 0, so they come last and
the weight edges behind them can never be reached. Here that is the `edge_attr` pathway
(edge_attr -> convs.*.lin -> addition into `input` / `convs.0.nn.lins.1`), whose
edge_attr -> lin edges are among the highest-scoring edges of the weighted tasks.

With `connectors=True` addition edges are connectors, not ranked edges: an addition edge is open
whenever its destination is in the circuit, does not count towards K or `n_edges`, and is not
part of `active`. The weight edges behind it then compete on their own scores. For a single-input
linear module such as convs.*.lin, the EAP score of the addition edge (coefficient 1) equals that
of the weight edge feeding it, so no score is lost. A connector whose tail is never fed (no
weight edge into it selected) is pruned. `connectors=False` reproduces MINAR.
'''
import heapq
import itertools
from collections import OrderedDict, defaultdict
from contextlib import contextmanager

import networkx as nx
import torch

from ComputationGraph import greedy_edge_order


def is_addition(G, u, v):
    return G[u][v].get('addition', False)


def sorted_edges_by_score(G, key, use_abs=True):
    '''Same ranking as `Circuit.__init__` (stable sort, descending).'''
    if use_abs:
        return sorted(nx.get_edge_attributes(G, key).items(), key=lambda item: abs(item[1]), reverse=True)
    return sorted(nx.get_edge_attributes(G, key).items(), key=lambda item: item[1], reverse=True)


def greedy_edge_order_connectors(G, sorted_edges):
    '''
    `greedy_edge_order` with addition edges as connectors: whenever a node joins the circuit, its
    incoming addition edges open at once (they are appended to the order at that position, and their
    tails join the circuit too), while its incoming weight edges join the frontier heap. The order
    holds every weight edge once (by rank among the frontier) plus the connectors where they open.
    '''
    rank = {edge: r for r, (edge, _) in enumerate(sorted_edges) if not is_addition(G, *edge)}
    circuit_nodes, heap, order = set(), [], []

    def join(node):
        stack = [node]
        while stack:
            x = stack.pop()
            if x in circuit_nodes:
                continue
            circuit_nodes.add(x)
            for w in G.predecessors(x):
                if is_addition(G, w, x):
                    order.append((w, x))
                    stack.append(w)
                elif (w, x) in rank:
                    heapq.heappush(heap, (rank[(w, x)], (w, x)))

    for v in G.layers[-1]:
        join(v)
    while heap:
        _, (u, v) = heapq.heappop(heap)
        order.append((u, v))
        join(u)
    return order


def greedy_order(G, key, use_abs=True, connectors=True):
    sorted_edges = sorted_edges_by_score(G, key, use_abs)
    if connectors:
        return greedy_edge_order_connectors(G, sorted_edges)
    return greedy_edge_order(G, sorted_edges)


class EdgeIndex:
    '''
    Maps each maskable computation edge (u, v) to its weight entry (module name, row, col),
    following the same convention as `Circuit._apply_masks`: rows are the module's nodes
    sorted by index, columns are the non-addition predecessors in order of first appearance.
    Addition edges are not weights and are not maskable.
    '''
    def __init__(self, G):
        self.entries = {}
        self.shapes = {}
        for name, module in G.modules.items():
            inputs = OrderedDict()
            module_nodes = []
            prefix = f'{name}.'
            for v in G.nodes():
                if v.startswith(prefix):
                    module_nodes.append(v)
                    for u in G.predecessors(v):
                        if not G[u][v].get('addition', False):
                            inputs[u] = None
            module_nodes.sort(key=lambda x: int(x.split('.')[-1]))
            input_list = list(inputs.keys())
            for (j, u), (i, v) in itertools.product(enumerate(input_list), enumerate(module_nodes)):
                if G.has_edge(u, v):
                    self.entries[(u, v)] = (name, i, j)
            self.shapes[name] = tuple(module.weight.shape)

    def empty_masks(self):
        return {name: torch.zeros(shape) for name, shape in self.shapes.items()}


class IncrementalCircuit:
    '''
    Greedy circuit (with MINAR's pruning) that grows as K increases.

    Args:
        G: computation graph
        order: greedy edge order (list of edges; from `greedy_order` with the same `connectors`)
        edge_index (EdgeIndex): edge -> weight entry map for G
        connectors (bool): addition edges are connectors (module docstring): they do not count
            towards K and go to `connectors` instead of `active`. False: MINAR (every edge counts).
    '''
    def __init__(self, G, order, edge_index, connectors=True):
        self.G = G
        self.order = order
        self.edge_index = edge_index
        self.use_connectors = connectors
        layer0 = set(G.layers[0])
        self.is_root = lambda v: v in layer0 or 'input' in v
        self.K = 0    # weight edges (all edges if connectors=False) taken from the order
        self.pos = 0  # position in the order
        self.active = set()
        self.connectors = set()
        self.reachable = set()
        self.pending = defaultdict(list)
        self.masks = edge_index.empty_masks()  # 1 = edge in circuit (CPU)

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


@contextmanager
def masked(G, masks, mode, device):
    '''
    Temporarily multiply the weights of `G.modules` by `masks` (mode='circuit': keep only
    circuit edges) or `1 - masks` (mode='ablate': remove circuit edges). Equivalent to
    `Circuit.forward` / `Circuit.ablate_circuit`; biases are untouched.
    '''
    originals = {}
    try:
        for name, module in G.modules.items():
            originals[name] = module.weight.data.clone()
            m = masks[name].to(device)
            module.weight.data *= m if mode == 'circuit' else 1 - m
        yield
    finally:
        for name, w in originals.items():
            G.modules[name].weight.data.copy_(w)


# ---------------------------------------------------------------------------
# Top-K and longest-path circuits (MINAR `Circuit(..., circuit_algorithm='top_K' / 'longest_path')`)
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
    connectors=True: every addition edge of G is available to pruning (it is open whenever its
    destination is in the circuit, and kept if its tail is fed); kept addition edges go to
    `connectors`, not `active`, and are not counted. False: MINAR (only the raw edges).
    '''
    def __init__(self, G, edge_index, connectors=True):
        self.G, self.edge_index = G, edge_index
        self.use_connectors = connectors
        self.addition = {(u, v) for u, v, d in G.edges(data=True) if d.get('addition', False)} if connectors else set()
        self.raw = set()
        self.K = 0
        self.active = set()
        self.connectors = set()
        self.masks = edge_index.empty_masks()

    def _ranked(self, sorted_edges):
        '''The ranked (selectable) edges: all of them, or all but the addition edges with connectors.'''
        return [e for e, _ in sorted_edges if e not in self.addition]

    def _update(self):
        kept = prune_edges(self.G, self.raw | self.addition)
        self.active = kept - self.addition
        self.connectors = kept & self.addition
        self.masks = self.edge_index.empty_masks()
        for e in self.active:
            entry = self.edge_index.entries.get(e)
            if entry is not None:
                name, i, j = entry
                self.masks[name][i, j] = 1.0

    @property
    def n_edges(self):
        return len(self.active)


class TopKCircuit(_EdgeSetCircuit):
    '''The K highest-|score| edges, pruned (`Circuit._build_circuit_top_K` + prune).'''
    def __init__(self, G, key, edge_index, use_abs=True, connectors=True):
        super().__init__(G, edge_index, connectors)
        self.sorted_edges = self._ranked(sorted_edges_by_score(G, key, use_abs))

    def advance(self, K):
        assert K >= self.K, 'circuits can only grow'
        self.raw.update(self.sorted_edges[self.K:K])
        self.K = K
        self._update()
        return self


def _longest_path_dp(G, sources, weights):
    '''The DP of `MINAR.utils.longest_path`, verbatim (same visiting order, strict improvement).'''
    distances = {v: float('-inf') for v in G.nodes}
    predecessors = {v: None for v in G.nodes}
    for u in sources:
        distances[u] = 0
    for layer in G.layers:
        for u in layer:
            for edge in G.edges(u):
                v = edge[1]
                if distances[v] < distances[u] + weights[edge]:
                    distances[v] = distances[u] + weights[edge]
                    predecessors[v] = u
    return distances, predecessors


def _backtrack(predecessors, end):
    path = [end]
    while predecessors[path[-1]] is not None:
        path.append(predecessors[path[-1]])
    path.reverse()
    return path


class LongestPathCircuit(_EdgeSetCircuit):
    '''
    `Circuit._build_circuit_longest` + prune, grown incrementally. `include_all_outputs` defaults to
    False as in `SALSACLRSCircuit` (MINAR's `Circuit` defaults to True: start from the longest path
    into every output node).

    MINAR adds, for each of the K highest-|score| edges (u, v) not yet in the circuit, the path
    longest_path(layer0 -> u) + longest_path(v -> outputs), each a full DP over G (~0.1 s).
    The circuits are nested in K, and the paths depend only on u and on v respectively:
      - every layer0 -> u path comes from the same DP (sources = layer0), so one DP gives them all;
      - v -> outputs paths are computed once per distinct v (same DP and argmax as MINAR) and cached.
    The paths go through addition edges (score 0) as in MINAR; with connectors those are not
    counted, and addition edges are not among the K selected edges.
    '''
    def __init__(self, G, key, edge_index, use_abs=True, include_all_outputs=False, connectors=True):
        super().__init__(G, edge_index, connectors)
        self.sorted_edges = self._ranked(sorted_edges_by_score(G, key, use_abs))
        self.weights = nx.get_edge_attributes(G, key)
        _, self.pre_pred = _longest_path_dp(G, G.layers[0], self.weights)
        self.post_cache = {}
        self.pos = 0  # position in sorted_edges
        if include_all_outputs:
            for output in G.layers[-1]:
                self._add_path(_backtrack(self.pre_pred, output))
        self._update()

    def _post_path(self, v):
        if v not in self.post_cache:
            distances, predecessors = _longest_path_dp(self.G, [v], self.weights)
            # max() over the targets dict in MINAR: first target with the largest distance
            end = max(self.G.layers[-1], key=lambda t: distances[t])
            self.post_cache[v] = _backtrack(predecessors, end)
        return self.post_cache[v]

    def _add_path(self, path):
        # as in MINAR, consecutive pairs are added even if they are not edges of G (a v that reaches
        # no output gives the path [..., u, output]); `edge_subgraph` drops those, and so do we
        self.raw.update(e for e in zip(path, path[1:]) if self.G.has_edge(*e))

    def advance(self, K):
        assert K >= self.K, 'circuits can only grow'
        # MINAR checks membership against all added pairs, including non-edges; the sorted edges are
        # edges of G, so checking against the edge set only is equivalent
        while self.K < K:
            u, v = self.sorted_edges[self.pos]
            self.pos += 1
            if (u, v) not in self.raw:
                self._add_path(_backtrack(self.pre_pred, u) + self._post_path(v))
                self.K += 1
        self._update()
        return self
