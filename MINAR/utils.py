import networkx as nx
import torch
from torch import Tensor
from typing import Optional
import torch_geometric as pyg


def _apply_model(model: torch.nn.Module,
                 data: pyg.data.Data,
                 **kwargs) -> Tensor:
    '''
    Default way of running `model` on `data`.

    PyG-style models (with `supports_edge_weight` / `supports_edge_attr` attributes, e.g. `BasicGNN`)
    are called as `model(data.x, data.edge_index, edge_weight=..., edge_attr=..., **kwargs)`, passing
    only the edge features the model supports. Any other model is called as `model(data, **kwargs)`.
    '''
    if not (hasattr(model, 'supports_edge_weight') or hasattr(model, 'supports_edge_attr')):
        return model(data, **kwargs)
    supports_edge_weight = getattr(model, 'supports_edge_weight', False)
    supports_edge_attr = getattr(model, 'supports_edge_attr', False)
    if supports_edge_weight and supports_edge_attr:
        return model(data.x, data.edge_index, edge_weight=data.edge_weight, edge_attr=data.edge_attr, **kwargs)
    elif supports_edge_weight:
        return model(data.x, data.edge_index, edge_weight=data.edge_weight, **kwargs)
    elif supports_edge_attr:
        return model(data.x, data.edge_index, edge_attr=data.edge_attr, **kwargs)
    else:
        return model(data.x, data.edge_index, **kwargs)


def _place_hook(module: torch.nn.Module,
                hook_str: str = 'register_forward_hook') -> bool:
    '''
    Whether `module` is a node module of the computation graph: a leaf module that is not an
    identity, an aggregation or a dropout.
    '''
    return hasattr(module, hook_str) and \
            len(list(module.children())) == 0 and \
            not isinstance(module, torch.nn.Identity) and \
            not isinstance(module, pyg.nn.aggr.Aggregation) and \
            not isinstance(module, torch.nn.Dropout)


def longest_path_dp(G: nx.DiGraph,
                    sources: list,
                    top_sort: Optional[list] = None,
                    key: Optional[str] = 'weight',
                    weights: Optional[dict] = None) -> tuple[dict, dict]:
    '''
    Longest-path dynamic program over the topologically sorted layers of a DAG.

    Args:
        G (networkx.DiGraph): DAG
        sources (list): source nodes (distance 0)
        top_sort (list[list], optional): topologically sorted layers of `G`; if `None`,
            `nx.topological_generations(G)` (Default: `None`)
        key (str, optional): edge attribute used as the edge weight (Default: `'weight'`)
        weights (dict, optional): precomputed `{edge: weight}`; overrides `key` (Default: `None`)

    Returns:
        `(distances, predecessors)`: the longest distance from any source to every node (`-inf` if
        unreachable) and the predecessor on that path (`None` for sources and unreachable nodes).
        Ties keep the first predecessor found (strict improvement only).
    '''
    if weights is None:
        weights = nx.get_edge_attributes(G, key)
    if top_sort is None:
        top_sort = [list(generation) for generation in nx.topological_generations(G)]
    distances = {v: float('-inf') for v in G.nodes}
    predecessors = {v: None for v in G.nodes}
    for u in sources:
        distances[u] = 0
    for layer in top_sort:
        for u in layer:
            for edge in G.edges(u):
                v = edge[1]
                if distances[v] < distances[u] + weights[edge]:
                    distances[v] = distances[u] + weights[edge]
                    predecessors[v] = u
    return distances, predecessors


def backtrack_path(predecessors: dict, end) -> list:
    '''Path ending at `end` following `predecessors` (from `longest_path_dp`) back to its start.'''
    path = [end]
    while predecessors[path[-1]] is not None:
        path.append(predecessors[path[-1]])
    path.reverse()
    return path


def longest_path(G: nx.DiGraph,
                 sources: list[str],
                 targets: list[str],
                 top_sort: Optional[list[list[str]]]=None,
                 key: Optional[str]='weight'):
    '''
    Utility function to compute the longest path between sources and targets
    in a topologically sorted DAG.

    Args:
        G (networkx.DiGraph): DAG to compute longest paths in
        sources (list[str]): list of source nodes
        targets (list[str]): list of target nodes
        top_sort (list[list[str]], optional): topologically sorted layers
            of G. `top_sort` should be a list of lists containing each topological layer
            of G, topologically sorted, where each layer is a list of nodes. If `None`,
            this function will call `nx.topological_generations(G)`
            (Default: None)
        key (str, optional): edge attribute to use as the edge weight
            (Default: weight)

    Returns:
        The longest path (list of nodes) from a source to the first target with the largest distance.
    '''
    distances, predecessors = longest_path_dp(G, sources, top_sort=top_sort, key=key)
    tgt_distances = {tgt: distances[tgt] for tgt in targets}
    end, _ = max(tgt_distances.items(), key=lambda item: item[1])
    return backtrack_path(predecessors, end)
