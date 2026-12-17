'''
Neuron-level computation graphs (`ComputationGraph`), edge attribution scores on them
(`ComputationGraph.calculate_scores`) and circuits (`Circuit`).

Greedy circuit order
--------------------
The greedy algorithm starts from the output layer `G.layers[-1]` (or `roots`) and repeatedly adds the
highest-ranked edge whose head is already in the circuit. Greedy circuits are nested, so the K-edge
greedy circuit (before pruning) is a prefix of one order (`greedy_edge_order`), computed with a heap.

Addition edges as connectors (`connectors=True`)
------------------------------------------------
Addition edges (edge attribute `addition=True`, created by `ComputationGraph.add_module` when a module's
output is *added* to existing nodes, e.g. a residual or an edge-feature projection) carry no weight: they
are never masked, so they are present in every evaluated circuit, and `calculate_scores` gives them score
0. Ranked like weight edges they come last, so the weight edges behind them can never be reached. With
`connectors=True` (the default) an addition edge is a connector instead of a ranked edge: it opens
whenever its destination is in the circuit, does not count towards K, and its tail joins the circuit,
so the weight edges into the tail compete on their own scores. A connector whose tail is never fed (no
selected edge into it, and not an input) is removed by pruning. `connectors=False` reproduces the
original MINAR circuits (addition edges ranked with their score).

Connectors are reported inline: a greedy order with connectors lists every weight edge once, in the
order it is added, and every addition edge right after the edge whose tail made it open (or at the start,
for addition edges into the roots). K always counts the weight (non-addition) edges only.
'''
import re
import copy
import heapq
import numpy as np
import torch
from torch import Tensor
import torch_geometric as pyg
import networkx as nx
import itertools
from collections import OrderedDict
from .EAPScores import (SCORE_FUNCTIONS, compute_eap_ig_scores, compute_eap_scores,  # noqa: F401
                         compute_weight_grad_scores)
from .utils import longest_path_dp, backtrack_path, _place_hook, _apply_model
from typing import Callable, Iterable, Optional, Union

def enumerated_product(*args):
    yield from zip(itertools.product(*(range(len(x)) for x in args)), itertools.product(*args))

class ComputationGraph(nx.DiGraph):
    '''
    Class to construct neuron-level model computation graphs from a GNN model.

    Args:
        model (torch.nn.Module): GNN model to build computation graph from
    '''
    def __init__(self,
                 model: torch.nn.Module,
                 module_name = None,
                 special_modules = None) -> None:
        super().__init__()
        
        self.model = model
        input_dim = model.in_channels if hasattr(model, 'in_channels') else model.in_features
        self.layers = [[f'input.{i}' for i in range(input_dim)]]
        self.modules = {}
        for v in self.layers[0]:
            self.add_node(v, layer = 0)
        l = 1
        for name, module in model.named_modules():
            if _place_hook(module) and 'act' not in name and 'trim' not in name:
                if special_modules is None or name not in special_modules:
                    layer = []
                    if name is None or name == '':
                        name = module_name if module_name is not None else 'output'
                    for i in range(module.out_channels if hasattr(module, 'out_channels') else module.out_features):
                        v = f'{name}.{i}'
                        self.add_node(v, layer = l)
                        layer.append(v)
                        if hasattr(module, 'weight'):
                            for u in self.layers[-1]:
                                j = int(re.match('.*?([0-9]+)$', u).group(1))
                                self.add_edge(u, v, weight = float(module.weight[i,j].detach()))
                    self.layers.append(layer)
                    self.modules[name] = module
                    l += 1
    
    def add_module(self, name, module,
                   module_inputs : Union[list, int, str],
                   module_outputs : Union[dict, int, str],
                   layer=None,
                   **kwargs) -> None:
        
        # Flag to indicate if module values are added to module_outputs rather than concatenated.
        # If `module_outputs` is an int or a str, we assume that this is the case.
        addition_output = False
        if isinstance(module_inputs, int):
            module_inputs = self.layers[module_inputs]
        elif isinstance(module_inputs, str):
            module_inputs = [module_inputs]
        if isinstance(module_outputs, int):
            module_outputs = {output_name : 1 for output_name in self.layers[module_outputs]}
            addition_output = True
        elif isinstance(module_outputs, str):
            module_outputs = {module_outputs : 1}
            addition_output = True

        module_G = ComputationGraph(module,
                                    special_modules=kwargs.get('special_modules', None),
                                    module_name=kwargs.get('module_name', name))
        
        assert len(module_inputs) == len(module_G.layers[0]), "module_inputs must match module's input count"
        mapping = {old: new for old, new in zip(module_G.layers[0], module_inputs)}
        nx.relabel_nodes(module_G, mapping, copy=False)
        module_G.layers[0] = module_inputs
        
        self.add_nodes_from(module_G.nodes)
        for v in module_G.nodes:
            self.nodes[v]['layer'] = self.nodes[v].get(layer if layer is not None else 0)
        self.add_edges_from(module_G.edges(data=True))

        for v, w in zip(module_G.layers[-1], module_outputs.keys()):
            if w not in self.nodes():
                self.add_node(w, layer = len(self.layers) - 1)
                self.layers[-1].append(w)
            self.add_edge(v, w, weight = float(module_outputs[w]))
            if addition_output:
                self[v][w]['addition'] = True
            if w in self.layers[0]:
                new_input = f'input.{w}'
                self.add_edge(new_input, w, weight = 1.0, addition=True)
        self.modules[name] = module
        
    def add_inputs(self,
                   new_inputs: dict,
                   default_weight: float = 1) -> None:
        '''
        Add additional inputs to the model (e.g. edge weights or attributes that are
        not reflected in the model's in_channels).

        Note that the new inputs will always be put in layer 0, but they can be connected to any layer
        in the computation graph.
        
        If `name : [layer]` is passed, the weight values will all be `default_weight`
        (e.g. the assumption will be that the new input is added to the activations
        rather than concatenated)

        Args:
            new_inputs (dict): `new_inputs` should be a dictionary of the additional inputs to layer with
                - `name : layer` or
                - `name : [layer]` or
                - `name : [layer, weight]`
                where `weight` is an array of length equal to the size of `layer`.
            default_weight (float, optional): (default: `1`)
        '''
        for name, values in new_inputs.items():

            if isinstance(values, list):
                layer = values[0]
            else:
                layer = values
            assert layer < len(self.layers)
            
            if isinstance(values, list) and len(values) == 2:
                weight = values[1]
            else:
                weight = default_weight * np.ones(len(self.layers[layer]))

            self.add_node(name, layer = 0)
            self.layers[0].append(name)
            for i, v in enumerate(self.layers[layer]):
                self.add_edge(name, v, weight = float(weight[i]))

    def add_residual_connections(self,
                                 connections: dict,
                                 default_weight: float = 1) -> None:
        '''
        Add residual connections to model computation graph.

        Args:
            connections (dict): a dictionary of the desired connections of the form:
                `source : destination` or
                `source : [destination, weight]` where `source` can be a node or a layer,
                    and `destination` can each be a node, a list of nodes, or a layer
                    and `weight` is an array of size `len(source)*len(destination)`
            default_weight (float, optional): (default: `1`)
        '''
        for source, values in connections.items():
            if isinstance(source, str):
                src_lst = [source]
            elif isinstance(source, int):
                src_lst = self.layers[source]

            if isinstance(values, list) and \
              len(values) == 2 and \
              np.asarray(values[1]).shape[0] == len(src_lst):
                destination = values[0]
                weight = np.asarray(values[1])
            else:
                destination = values
                weight = None
            if isinstance(destination, str):
                dst_lst = [destination]
            elif isinstance(destination, list):
                dst_lst = destination
            elif isinstance(destination, int):
                dst_lst = self.layers[destination]
            
            if weight is None:
                weight = default_weight * np.ones((len(src_lst), len(dst_lst)))

            for (i,j), (u,v) in enumerated_product(src_lst, dst_lst):
                self.add_edge(u,v, weight = weight[i,j])

    def correct_layers(self) -> None:
        '''
        Utility function to correct layer assignments for all nodes in the graph.
        This runs a topological sort and assigns each node a layer equal to
        max(predecessor layers) + 1 (or 0 for source nodes). It then rebuilds
        self.layers as a list of node lists per layer.
        '''
        try:
            topo_order = list(nx.topological_sort(self))
        except nx.NetworkXUnfeasible:
            raise ValueError("Graph contains cycles; cannot perform topological sort to correct layers")

        layer_of = {}
        for v in topo_order:
            preds = list(self.predecessors(v))
            if not preds:
                layer = 0
            else:
                layer = max(layer_of[p] for p in preds) + 1
            layer_of[v] = layer
            self.nodes[v]['layer'] = layer

        if layer_of:
            max_layer = max(layer_of.values())
            layers = [[] for _ in range(max_layer + 1)]
            for v in topo_order:
                layers[layer_of[v]].append(v)
        else:
            layers = [[]]

        self.layers = layers

    def calculate_scores(self,
                         clean_data: Iterable,
                         corrupted_data: Iterable,
                         loss: Optional[Callable] = None,
                         which: str = 'EAP',
                         key: Optional[str] = None,
                         abs_mode: str = 'after',
                         model: Optional[torch.nn.Module] = None,
                         **kwargs) -> dict[str, Tensor]:
        '''
        Calculate edge attribution scores of `self.modules` and store them as edge attribute `key`.

        Each pair `(data, data_corr)` of `zip(clean_data, corrupted_data)` (a graph or a batch of graphs)
        is scored with the score function of `which`; the scores are summed over the pairs and divided by
        the total number of nodes. Row `i` / column `j` of a module's `[in, out]` score maps to the edge
        from the `i`-th non-addition predecessor of node `f'{module}.{j}'` (extra inputs / residual
        predecessors beyond the module's input size use the trailing index of their name). Every edge gets
        `|score|`; addition edges into or out of scored nodes get 0 (after all modules are mapped), unscored
        edges 0.

        Args:
            clean_data (Iterable): clean inputs (graphs or batches)
            corrupted_data (Iterable): matching corrupted inputs
            loss (Callable, optional): `loss(out_corr, out)` (or give `loss_fn` in `kwargs`)
            which (str, optional): score method (default: `"EAP"`):
                `"weight_grad"`: gradient of the loss w.r.t. the edge weight
                `"EAP"`: Edge Attribution Patching from Syed et al. "Attribution Patching Outperforms
                    Automated Circuit Discovery." (https://arxiv.org/abs/2310.10348)
                `"EAP-IG"`: Edge Attribution Patching with Integrated Gradients from Hanna et al. "Have Faith
                    in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms."
                    (https://arxiv.org/abs/2403.17806)
            key (str, optional): edge attribute to store the scores under (default: `which`)
            abs_mode (str, optional): `"after"` (default): absolute value of the signed score summed over
                all inputs; `"per_sample"`: sum over graphs of the absolute per-graph score (batches are
                split by graph inside the score function).
            model (torch.nn.Module, optional): model to run (default: `self.model`), e.g. a wrapper whose
                submodules are `self.modules`.
            **kwargs (optional): passed to the score function (`steps`, `apply_fn`, `loss_fn`,
                `interpolate_fn`, `sigmoid_target`, `graph_index_fn`; see `MINAR.EAPScores`)

        Returns:
            `{module name: Tensor[in, out]}`: the signed (`"after"`) or absolute (`"per_sample"`) scores
            summed over inputs and divided by the total number of nodes (also stored in
            `self.raw_scores[key]`).
        '''
        if which not in SCORE_FUNCTIONS:
            raise NotImplementedError(f'unknown score method {which}')
        if abs_mode not in ('after', 'per_sample'):
            raise ValueError(f'unknown abs_mode {abs_mode}')
        score_function = SCORE_FUNCTIONS[which]
        key = which if key is None else key
        model = self.model if model is None else model
        modules = {name: module for name, module in self.modules.items()
                   if getattr(module, 'weight', None) is not None and module.weight.dim() == 2}
        total, total_nodes = None, 0
        for data, data_corr in zip(clean_data, corrupted_data):
            s = score_function(model, data, data_corr, loss, modules=modules,
                               per_sample=abs_mode == 'per_sample', **kwargs)
            total = s if total is None else {n: total[n] + s[n] for n in total}
            total_nodes += data.num_nodes
        if total is None:
            raise ValueError('no data to score')
        avg_scores = {n: (v / total_nodes).detach().cpu() for n, v in total.items()}
        self.set_edge_scores(avg_scores, key)
        if not hasattr(self, 'raw_scores'):
            self.raw_scores = {}
        self.raw_scores[key] = avg_scores
        return avg_scores

    def set_edge_scores(self, scores: dict[str, Tensor], key: str) -> None:
        '''
        Store `{module name: Tensor[in, out]}` scores as edge attribute `key` (absolute values; see
        `calculate_scores` for the mapping).
        '''
        for name, score in scores.items():
            for j in range(score.shape[1]):
                v = name + f'.{j}'
                # weight rows: the non-addition predecessors, in order (as `module_grid` / `EdgeIndex`)
                preds = [u for u in self.predecessors(v) if not self[u][v].get('addition', False)]
                for i, u in enumerate(preds):
                    if i < score.shape[0]:
                        self[u][v][key] = float(score[i, j].abs())
                    else:
                        m = re.match(r'.*?([0-9]+)$', u)
                        ind = 0 if m is None else int(m.group(1))
                        if ind >= score.shape[0]:
                            raise IndexError(f'{name}: extra predecessor {u!r} of {v!r} maps to row {ind} of a '
                                             f'score with {score.shape[0]} rows')
                        self[u][v][key] = float(score[ind, j].abs())
        # Addition (residual) edges into or out of a scored node carry no weight and get 0. This runs after all
        # modules are mapped, so that no addition edge is overwritten again by a module mapped later.
        for name, score in scores.items():
            for j in range(score.shape[1]):
                v = name + f'.{j}'
                for w in self.successors(v):
                    if self[v][w].get('addition', False):
                        self[v][w][key] = 0.0
                for u in self.predecessors(v):
                    if self[u][v].get('addition', False):
                        self[u][v][key] = 0.0
        for edge in self.edges:
            if key not in self.edges[edge]:
                self.edges[edge][key] = 0.0


# ---------------------------------------------------------------------------
# Edge orders
# ---------------------------------------------------------------------------
def is_addition(G: nx.DiGraph, u, v) -> bool:
    '''Whether `(u, v)` is an addition (connector) edge of `G`.'''
    return G[u][v].get('addition', False)


def addition_edges(G: nx.DiGraph) -> set:
    '''All addition edges of `G`.'''
    return {(u, v) for u, v, d in G.edges(data=True) if d.get('addition', False)}


def open_connectors(G: nx.DiGraph, nodes: Iterable) -> set:
    '''
    The connectors that are open for a circuit with node set `nodes`: the closure of the addition edges
    whose destination is in the circuit, where the tail of an open connector joins the circuit (and may
    open further connectors). This is the connector rule of `greedy_edge_order` (`connectors=True`).
    '''
    seen, stack, opened = set(nodes), list(nodes), set()
    while stack:
        x = stack.pop()
        for w in G.predecessors(x):
            if is_addition(G, w, x):
                opened.add((w, x))
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
    return opened


def sorted_edges_by_score(G: nx.DiGraph, key: str, use_abs: bool = True) -> list:
    '''
    `[(edge, score), ...]` of every edge with attribute `key`, sorted by (absolute) score, descending.
    The sort is stable, so ties keep the edge order of `G` (as in the original `Circuit`).
    '''
    if use_abs:
        return sorted(nx.get_edge_attributes(G, key).items(), key=lambda item: abs(item[1]), reverse=True)
    return sorted(nx.get_edge_attributes(G, key).items(), key=lambda item: item[1], reverse=True)


def greedy_edge_order(G: nx.DiGraph,
                      sorted_edges: list,
                      K: Optional[int] = None,
                      roots: Optional[Iterable] = None,
                      connectors: bool = True) -> list:
    '''
    Order in which the greedy circuit algorithm adds edges: starting from `roots` (default: the output
    layer `G.layers[-1]`), repeatedly add the highest-ranked edge whose head is already in the circuit
    (heap; ties broken by position in `sorted_edges`). The greedy circuit with K edges (before pruning) is
    the prefix of this order up to its K-th weight edge (`order_prefix`).

    Args:
        G (networkx.DiGraph): computation graph with a `layers` attribute
        sorted_edges (list): `(edge, score)` pairs sorted by score, descending (`sorted_edges_by_score`);
            edges missing from it are never added
        K (int, optional): stop after K weight edges (default: the full order)
        roots (Iterable, optional): nodes the circuit starts from (default: `G.layers[-1]`)
        connectors (bool, optional): treat addition edges as connectors (module docstring): they are not
            ranked; when a node joins the circuit its incoming addition edges are appended to the order at
            once and their tails join too. `False`: every edge is ranked (original MINAR). (Default: `True`)

    Returns:
        List of edges `(u, v)`. With `connectors=True` it contains each reachable weight edge once and the
        opened addition edges inline; `K` counts weight edges only, and the connectors opened by the K-th
        edge's tail are included.
    '''
    roots = G.layers[-1] if roots is None else roots
    if not connectors:
        rank = {edge: r for r, (edge, _) in enumerate(sorted_edges)}
        circuit_nodes = set(roots)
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

    for v in roots:
        join(v)
    n_weight = 0
    while heap and (K is None or n_weight < K):
        _, (u, v) = heapq.heappop(heap)
        order.append((u, v))
        n_weight += 1
        join(u)
    return order


def greedy_order(G: nx.DiGraph,
                 key: str,
                 use_abs: bool = True,
                 connectors: bool = True,
                 roots: Optional[Iterable] = None,
                 K: Optional[int] = None) -> list:
    '''`greedy_edge_order(G, sorted_edges_by_score(G, key, use_abs), K, roots, connectors)`.'''
    return greedy_edge_order(G, sorted_edges_by_score(G, key, use_abs), K=K, roots=roots, connectors=connectors)


def order_prefix(G: nx.DiGraph, order: list, K: Optional[int], connectors: bool = True) -> list:
    '''
    The first K edges of `order`. With `connectors=True` only weight edges count: the prefix ends before
    the (K+1)-th weight edge and includes the addition edges up to it (as `incremental.IncrementalCircuit`).
    '''
    if K is None:
        return list(order)
    if not connectors:
        return list(order[:K])
    prefix, n = [], 0
    for u, v in order:
        if is_addition(G, u, v):
            prefix.append((u, v))
            continue
        if n >= K:
            break
        prefix.append((u, v))
        n += 1
    return prefix


def module_grid(G: nx.DiGraph, name: str) -> tuple[list, list]:
    '''
    Layout of the weight of module `name` in `G`: `(input_list, module_nodes)`, where `module_nodes` are
    the nodes named `f'{name}.{j}'` sorted by `j` (weight rows) and `input_list` their non-addition
    predecessors in order of first appearance (weight columns). Edge `(input_list[c], module_nodes[r])` is
    `weight[r, c]`.
    '''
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
    return list(inputs.keys()), module_nodes


class Circuit(nx.DiGraph):
    '''
    Subgraph of a computation graph selected by attribution scores, with model evaluation restricted to it
    (`forward`) or with it removed (`ablate_circuit`).

    Args:
        model (torch.nn.Module): GNN model to build computation graph from and use for inference
        G (Optional[ComputationGraph]): base `ComputationGraph` object to select from. If
            `None`, `G` will be built using `model`.
        K (int, optional): number of (weight) edges to select (default: `10`)
        threshold (float, optional): score threshold for `circuit_algorithm="threshold"`
        key (str, optional): which score to use as weight during circuit selection.
            Scores must be calculated before they can be used (default: `"weight"`)
        as_view (bool, optional): whether or not to use `G` in-place as a view.
            If `False`, a copy of `G` will be made (default: `True`)
        use_abs (bool, optional): whether or not to take the absolute value of edge scores
            when selecting edges for the circuit (default: `True`)
        include_all_outputs (bool, optional): whether or not to start from the longest path into every output
            node. Only used by the `"longest_path"` algorithm (default: `True`)
        circuit_algorithm (str, optional): which algorithm to use for circuit selection:
            `"greedy"`: from the outputs, iteratively add the highest-scoring edge on the frontier (default)
            `"top_K"`: the K highest-scoring edges
            `"longest_path"`: for each of the K highest-scoring edges (u, v) not yet in the circuit, add the
                longest path input -> u -> v -> output
            `"threshold"`: every edge with score >= `threshold`
        prune (bool, optional): repeatedly remove non-input nodes without incoming edges and non-output nodes
            without outgoing edges (default: `True`)
        connectors (bool, optional): addition edges are connectors, not ranked edges (module docstring) for
            `"greedy"`, `"top_K"`, `"longest_path"`, `order` and `edges`. For `"top_K"`, `"longest_path"` and
            `edges` the open connectors (`open_connectors`: destination among the outputs `G.layers[-1]` or
            the endpoints of the selected edges, closed under joining tails) are added before pruning;
            pruning then removes those whose tail is never fed. `False` reproduces the original MINAR
            circuits (default: `True`)
        order (list, optional): precomputed edge order (e.g. `greedy_order(G, key, connectors=connectors)`);
            the circuit is `order_prefix(G, order, K, connectors)`. Overrides `circuit_algorithm`.
        edges (Iterable, optional): explicit edge set of the circuit (before pruning; with `connectors=True`
            the open connectors are added). Overrides `circuit_algorithm` and `K`.
        roots (Iterable, optional): start nodes of the `"greedy"` algorithm (default: `G.layers[-1]`).
            Pruning still keeps every node of `G.layers[-1]` as an output.
        eval_module (torch.nn.Module, optional): module put in `eval()` mode by `forward` and
            `ablate_circuit` (default: `model`). Give the full model when `model` is a submodule whose
            parent's forward depends on its own training flag (e.g. SALSA-CLRS: `model.processor` scored,
            `EncodeProcessDecode` run by `apply_fn`).
    '''
    def __init__(self,
                 model: torch.nn.Module,
                 G: Optional[ComputationGraph]=None,
                 K: int=10,
                 threshold: Optional[float]=None,
                 key: str='weight',
                 as_view:bool=True,
                 use_abs:bool=True,
                 include_all_outputs:bool=True,
                 circuit_algorithm="greedy",
                 prune=True,
                 connectors: bool=True,
                 order: Optional[list]=None,
                 edges: Optional[Iterable]=None,
                 roots: Optional[Iterable]=None,
                 eval_module: Optional[torch.nn.Module]=None) -> None:

        self.model = model
        self.eval_module = model if eval_module is None else eval_module
        self.model_state_dict = copy.deepcopy(model.state_dict())
        self.mask_handles = []
        # Storage for saved circuit parameter masks and their values
        self._circuit_param_masks = {}
        self._circuit_param_values = {}
        self.G = G if G is not None else ComputationGraph(model)
        self.use_connectors = connectors
        self._grids = None

        if order is not None and edges is not None:
            raise ValueError('give at most one of `order` and `edges`')
        self.layers = [[] for layer in self.G.layers]
        add_open_connectors = False
        if edges is not None:
            circuit_edges = self._build_circuit_from_edges(set(map(tuple, edges)))
            add_open_connectors = connectors
        elif order is not None:
            circuit_edges = self._build_circuit_from_edges(order_prefix(self.G, order, K, connectors))
        elif circuit_algorithm == "threshold":
            circuit_edges = self._build_circuit_threshold(threshold, key, use_abs)
        else:
            assert nx.get_edge_attributes(self.G, key) is not None
            sorted_edges = sorted_edges_by_score(self.G, key, use_abs)
            if circuit_algorithm == "greedy":
                self._roots = roots
                circuit_edges = self._build_circuit_greedy(K, sorted_edges)
            else:
                if connectors:  # addition edges are not ranked; the open ones are added below
                    sorted_edges = [(e, s) for e, s in sorted_edges if not is_addition(self.G, *e)]
                    add_open_connectors = True
                if circuit_algorithm == "longest_path":
                    circuit_edges = self._build_circuit_longest(K, key, iter(sorted_edges), include_all_outputs)
                elif circuit_algorithm == "top_K":
                    circuit_edges = self._build_circuit_top_K(K, iter(sorted_edges))
                else:
                    raise NotImplementedError(f"Unknown circuit_algorithm: {circuit_algorithm}")
        if add_open_connectors:
            nodes = set(self.G.layers[-1]) | {v for e in circuit_edges for v in e}
            opened = open_connectors(self.G, nodes) - set(circuit_edges)
            circuit_edges = set(circuit_edges) | opened
            self._add_to_layers(v for e in opened for v in e)
        super().__init__(self.G.to_directed(as_view=as_view).edge_subgraph(circuit_edges))

        # Prune isolated nodes until none remain
        if prune:
            isolated = self._find_isolated_nodes()
            while isolated:
                for isolated_node in isolated:
                    layer = self.nodes[isolated_node]['layer']
                    if isolated_node in self.layers[layer]:
                        self.layers[layer].remove(isolated_node)
                self.remove_nodes_from(isolated)
                isolated = self._find_isolated_nodes()

    @property
    def connector_edges(self) -> set:
        '''Addition edges of the circuit.'''
        return {(u, v) for u, v in self.edges if self.G[u][v].get('addition', False)}

    @property
    def weight_edges(self) -> set:
        '''Non-addition edges of the circuit.'''
        return {(u, v) for u, v in self.edges if not self.G[u][v].get('addition', False)}

    def _add_to_layers(self, nodes: Iterable) -> None:
        for v in nodes:
            l = self.G.nodes[v]['layer']
            if v not in self.layers[l]:
                self.layers[l].append(v)

    def _build_circuit_from_edges(self, edges: Iterable) -> set:
        '''
        Circuit edges from a greedy order prefix or an explicit edge set: all outputs and the tails of
        the edges go to `self.layers` (as the original greedy algorithm).
        '''
        edges = list(edges)
        self.layers[-1] = list(set(self.G.layers[-1]))
        self._add_to_layers(u for u, _ in edges)
        return set(edges)

    def _build_circuit_greedy(self, K: int, sorted_edges: list) -> set:
        '''
        Edges of the greedy circuit (before pruning): the prefix of `greedy_edge_order` with K weight edges
        (with `connectors=True`, the connectors it opens), from `roots` (default `G.layers[-1]`). Kept as an
        overridable hook with the original MINAR signature (subclasses may return any edge set; the outputs and
        the tails of the returned edges must be added to `self.layers`, e.g. via `_build_circuit_from_edges`).
        '''
        return self._build_circuit_from_edges(
            greedy_edge_order(self.G, sorted_edges, K, roots=getattr(self, '_roots', None),
                              connectors=self.use_connectors))

    def _build_circuit_longest(self, K: int, key: str, sorted_edges: iter, include_all_outputs: bool) -> set:
        '''
        Utility function to build circuit subgraph from computation graph.

        For each of the K highest-scoring edges (u, v) not yet in the circuit, add the path
        `longest_path(G, G.layers[0], [u]) + longest_path(G, [v], G.layers[-1])`. Every input -> u path comes
        from the same DP (sources `G.layers[0]`), and v -> output paths are cached per v; the paths are the
        ones `utils.longest_path` returns.

        Args:
            K (int): number of edges to add after selecting initial paths
            key (str): which score to use as weight during circuit selection
            sorted_edges (iter): iterator over edges sorted by their scores
            include_all_outputs (bool): whether to include all output nodes in the circuit
        '''
        circuit_edges = set()
        weights = nx.get_edge_attributes(self.G, key)
        _, pre_pred = longest_path_dp(self.G, self.G.layers[0], top_sort=self.G.layers, weights=weights)
        post_cache = {}

        def post_path(v):
            if v not in post_cache:
                distances, predecessors = longest_path_dp(self.G, [v], top_sort=self.G.layers, weights=weights)
                end = max(self.G.layers[-1], key=lambda t: distances[t])  # first target with the largest distance
                post_cache[v] = backtrack_path(predecessors, end)
            return post_cache[v]

        if include_all_outputs:
            for output in self.G.layers[-1]:
                self.layers[-1].append(output)
                path = backtrack_path(pre_pred, output)
                for j in range(1, len(path)):
                    circuit_edges.add((path[j-1], path[j]))
                    if path[j-1] not in self.layers[j-1]:
                        self.layers[j-1].append(path[j-1])

        k = 0
        while k < K:
            try:
                edge_to_add, _ = next(sorted_edges)
            except StopIteration:
                break
            if edge_to_add not in circuit_edges:
                path = backtrack_path(pre_pred, edge_to_add[0]) + post_path(edge_to_add[1])
                for j in range(1, len(path)):
                    circuit_edges.add((path[j-1], path[j]))
                    l = self.G.nodes[path[j-1]]['layer']
                    if path[j-1] not in self.layers[l]:
                        self.layers[l].append(path[j-1])
                k += 1
        # consecutive path nodes that are not edges of G (a v that reaches no output) are dropped
        return {e for e in circuit_edges if self.G.has_edge(*e)}

    def _build_circuit_top_K(self, K: int, sorted_edges: iter) -> set:
        '''
        Alternative utility function to build circuit subgraph from computation graph using the top K edges.

        Args:
            K (int): number of edges to add
            sorted_edges (iter): iterator over edges sorted by their scores
        '''
        circuit_edges = set()
        k = 0
        while k < K:
            try:
                edge_to_add, _ = next(sorted_edges)
            except StopIteration:
                break
            if edge_to_add not in circuit_edges:
                circuit_edges.add(edge_to_add)
                for v in edge_to_add:
                    l = self.G.nodes[v]['layer']
                    if v not in self.layers[l]:
                        self.layers[l].append(v)
                k += 1
        return circuit_edges

    def _build_circuit_threshold(self, threshold: float, key: str, use_abs: bool) -> set:
        '''
        Alternative utility function to build circuit subgraph from computation graph using a thresholding algorithm.

        Args:
            threshold (float): score threshold for including edges in the circuit
            key (str): which score to use as weight during circuit selection
            use_abs (bool): whether to use absolute value of scores when applying threshold
        '''
        circuit_edges = set()
        for edge, score in nx.get_edge_attributes(self.G, key).items():
            val = abs(score) if use_abs else score
            if val >= threshold:
                circuit_edges.add(edge)
                for v in edge:
                    l = self.G.nodes[v]['layer']
                    if v not in self.layers[l]:
                        self.layers[l].append(v)
        return circuit_edges

    def _find_isolated_nodes(self) -> list:
        '''
        Utility function to find isolated nodes in the circuit subgraph (i.e. parentless nodes that are not inputs or
        childless nodes that are not outputs).

        Returns:
            List of isolated nodes in the circuit subgraph.
        '''
        isolated_nodes = []
        for v in self.nodes:
            if self.in_degree(v) == 0 and (v not in self.G.layers[0] and 'input' not in v):
                isolated_nodes.append(v)
            elif self.out_degree(v) == 0 and v not in self.G.layers[-1]:
                isolated_nodes.append(v)
        return isolated_nodes

    def _module_grids(self) -> dict:
        '''`{module name: module_grid(G, name)}` for every weighted module of `G` (cached).'''
        if self._grids is None:
            self._grids = {name: module_grid(self.G, name) for name, module in self.G.modules.items()
                           if getattr(module, 'weight', None) is not None}
        return self._grids

    def edge_masks(self) -> dict[str, Tensor]:
        '''
        `{module name: mask}` with `mask.shape == module.weight.shape`, 1 where the weight's edge is in the
        circuit and 0 elsewhere (also for weight entries without an edge in `G`), on the weight's device.
        `forward` multiplies the weights by `mask`, `ablate_circuit` by `1 - mask`. Addition edges are not
        weights and are never masked.
        '''
        masks = {}
        for name, (input_list, module_nodes) in self._module_grids().items():
            module = self.G.modules[name]
            mask = torch.zeros_like(module.weight)
            for (j, u), (i, v) in itertools.product(enumerate(input_list), enumerate(module_nodes)):
                if self.has_edge(u, v):
                    mask[i, j] = 1.0
            masks[name] = mask
        return masks

    def _apply_masks(self, default_one: bool, invert: bool) -> None:
        '''
        Helper to build and register forward-pre hooks that mask module weights.

        Args:
            default_one (bool): whether to initialize masks with ones (True) or zeros (False)
            invert (bool): if True, use 1 - has_edge(u,v) for mask entries; otherwise use has_edge(u,v)
        '''
        def _mask_module(mask):
            def _mask_pre_hook(module, input):
                module.weight.data *= mask
            return _mask_pre_hook

        for name, (input_list, module_nodes) in self._module_grids().items():
            module = self.G.modules[name]
            mask = torch.ones_like(module.weight) if default_one else torch.zeros_like(module.weight)
            for (j, u), (i, v) in itertools.product(enumerate(input_list), enumerate(module_nodes)):
                val = float(self.has_edge(u, v))
                if invert:
                    val = 1.0 - val
                mask[i, j] = val
            self.mask_handles.append(module.register_forward_pre_hook(_mask_module(mask)))

    def _clear_masks(self) -> None:
        '''
        Utility function to clear parameter masks from model
        '''
        self.model.load_state_dict(self.model_state_dict)
        while self.mask_handles:
            h = self.mask_handles.pop()
            h.remove()

    def forward(self,
                data: pyg.data.Data,
                apply_fn: Optional[Callable] = None,
                **kwargs) -> Tensor:
        '''
        Apply GNN model using only the components included in the circuit subgraph.

        Args:
            data (torch_geometric.data.Data): input data for forward pass
            apply_fn (Callable, optional): `apply_fn(model, data, **kwargs)` (default `utils._apply_model`
                on `self.model`); e.g. `lambda m, d: full_model(d)` when `self.model` is a submodule
                (then give `eval_module=full_model` to the constructor). `self.eval_module` is put in
                `eval()` mode first
            **kwargs (optional): additional keyword arguments to model

        Returns:
            Output of the model restricted to circuit components.
        '''
        apply_fn = _apply_model if apply_fn is None else apply_fn
        self.eval_module.eval()
        self._apply_masks(default_one=False, invert=False)
        try:
            out = apply_fn(self.model, data, **kwargs)
        finally:
            self._clear_masks()
        return out

    def ablate_circuit(self,
                       data: pyg.data.Data,
                       apply_fn: Optional[Callable] = None,
                       **kwargs) -> Tensor:
        '''
        Ablate circuit components from model and apply to input data.

        Args:
            data (torch_geometric.data.Data): input data for forward pass
            apply_fn (Callable, optional): as in `forward`
            **kwargs (optional): additional keyword arguments to model

        Returns:
            Output of the model with circuit components ablated.
        '''
        apply_fn = _apply_model if apply_fn is None else apply_fn
        self.eval_module.eval()
        self._apply_masks(default_one=True, invert=True)
        try:
            out = apply_fn(self.model, data, **kwargs)
        finally:
            self._clear_masks()
        return out

    def save_circuit_parameter_mask(self, invert=False) -> None:
        '''
        Save masks indicating which parameter entries belong to the circuit along
        with snapshots of the current parameter values. Call this before training
        steps so the saved values can be restored later.
        '''
        self._circuit_param_masks = {}
        self._circuit_param_values = {}
        for name, module in self.G.modules.items():
            # Find nodes in the full computation graph that belong to this module
            module_nodes = []
            prefix = f'{name}.'
            for v in self.G.nodes():
                if v.startswith(prefix):
                    module_nodes.append(v)

            # Build input list (predecessors)
            inputs = OrderedDict()
            for v in module_nodes:
                for u in self.G.predecessors(v):
                    if not self.G[u][v].get('addition', False):
                        inputs[u] = None
            input_list = list(inputs.keys())

            if hasattr(module, 'weight'):
                module_nodes.sort(key=lambda x: int(x.split('.')[-1]))

                # Build boolean masks for weight and bias entries that are part of
                # the circuit (i.e. edges present in this Circuit subgraph).
                weight_mask = torch.zeros_like(module.weight, dtype=torch.bool)
                for (j, u), (i, v) in itertools.product(enumerate(input_list), enumerate(module_nodes)):
                    if self.has_edge(u, v):
                        weight_mask[i, j] = True

                bias_mask = None
                if hasattr(module, 'bias') and module.bias is not None:
                    bias_mask = torch.zeros_like(module.bias, dtype=torch.bool)
                    for i, v in enumerate(module_nodes):
                        connected = False
                        for u in input_list:
                            if self.has_edge(u, v):
                                connected = True
                                break
                        bias_mask[i] = connected

                # If requested, invert masks to mark non-circuit entries instead
                if invert:
                    weight_mask = ~weight_mask
                    if bias_mask is not None:
                        bias_mask = ~bias_mask

                # Snapshot current parameter values
                self._circuit_param_masks[name] = {'weight_mask': weight_mask, 'bias_mask': bias_mask}
                self._circuit_param_values[name] = {'weight': module.weight.data.clone(),
                                                   'bias': module.bias.data.clone() if hasattr(module, 'bias') and module.bias is not None else None}

    def restore_circuit_parameters(self, model) -> None:
        '''
        Set model parameter entries to their saved circuit values. Intended to be
        called after an optimizer step to ensure circuit parameters remain fixed
        to the saved snapshot.
        '''
        with torch.no_grad():
            for name, module in model.named_modules():
                if hasattr(module, 'weight'):
                    masks = self._circuit_param_masks.get(name, None)
                    vals = self._circuit_param_values.get(name, None)
                    if masks is None or vals is None:
                        print(f"Warning: No saved mask or parameter values found for module {name}. Skipping restoration for this module.")
                        continue

                    weight_mask = masks.get('weight_mask', None)
                    if weight_mask is not None:
                        module.weight[weight_mask] = vals['weight'][weight_mask]

                    bias_mask = masks.get('bias_mask', None)
                    if bias_mask is not None and vals.get('bias', None) is not None:
                        module.bias[bias_mask] = vals['bias'][bias_mask]
