'''
Parallel Bellman-Ford + BFS data with separate sources.

The original data (../../data/{training,test}_data.pt) uses node 0 as the source of both algorithms, so the BFS
label `reachable` is also the Bellman-Ford mask. Here every graph keeps its Bellman-Ford fields (x, y, source
node 0) and gets a BFS source s != 0, drawn uniformly with np.random.default_rng(0), one copy per graph:

    reachable_sp   = the original `reachable` (<= 2 hops from node 0): mask of the SP loss
    x_bfs          = one-hot at s
    reachable_bfs  = <= 2 hops from s along edge_index (self-loops ignored): BFS target
    bfs_source     = s

`reachable` is removed so that nothing silently uses it. Saves ../../data/separate_{training,test}_data.pt.

The original 41 training graphs are tiny (3-6 nodes), so with 2-hop BFS only 2 of their 137 nodes are unreachable
from the new BFS source: too little signal to learn BFS. The training set therefore also gets N_EXTRA generated
graphs (paths, cycles and random trees with 5-10 nodes, edge weights U(1, 10), drawn with
np.random.default_rng(1) so the rest of the data is unchanged). Their Bellman-Ford label is the exact 2-step
Bellman-Ford distance from node 0 (min over walks of <= 2 edges) on nodes within 2 hops of node 0, BETA elsewhere,
the same as the original path graphs.
'''
import os

import networkx as nx
import numpy as np
import torch
import torch_geometric as pyg
from torch_geometric.data import Data

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, '..', '..', 'data'))
HOPS = 2
BETA = 100.  # data_generation.beta
N_EXTRA = {'path': 15, 'cycle': 10, 'tree': 15}


def extra_graph(kind, rng):
    '''A generated training graph with 2-step Bellman-Ford labels from node 0 and BFS fields from a source != 0.'''
    n = int(rng.integers(5, 11))
    if kind == 'path':
        G = nx.path_graph(n)
    elif kind == 'cycle':
        G = nx.cycle_graph(n)
    else:
        G = nx.random_labeled_tree(n, seed=int(rng.integers(2**31))) if hasattr(nx, 'random_labeled_tree') \
            else nx.random_tree(n, seed=int(rng.integers(2**31)))
    w = {e: float(rng.uniform(1., 10.)) for e in G.edges()}
    nx.set_edge_attributes(G, w, 'weight')
    dist = {v: (0. if v == 0 else np.inf) for v in G}  # 2 Bellman-Ford steps (self-loops of weight 0)
    for _ in range(HOPS):
        dist = {v: min([dist[v]] + [dist[u] + G[u][v]['weight'] for u in G.neighbors(v)]) for v in G}
    reach_sp = torch.tensor([bool(np.isfinite(dist[v])) for v in range(n)])
    src, dst, attr = [], [], []
    for (u, v), a in w.items():
        src += [u, v]
        dst += [v, u]
        attr += [a, a]
    edge_index, edge_attr = pyg.utils.add_self_loops(torch.tensor([src, dst]), torch.tensor(attr).reshape(-1, 1).float(),
                                                     fill_value=0., num_nodes=n)
    x = torch.full((n, 1), BETA)
    x[0] = 0.
    d = Data(x=x, x_bfs=torch.zeros((n, 1)), y=torch.tensor([dist[v] if reach_sp[v] else BETA for v in range(n)]).float(),
             reachable=reach_sp, edge_index=edge_index, edge_attr=edge_attr)
    return d


def hops_from(d, s, cutoff=HOPS):
    G = nx.DiGraph()
    G.add_nodes_from(range(d.num_nodes))
    G.add_edges_from((u, v) for u, v in d.edge_index.T.tolist() if u != v)
    reach = nx.single_source_shortest_path_length(G, s, cutoff=cutoff)
    return torch.tensor([v in reach for v in range(d.num_nodes)])


def separate(ds, rng):
    out, n_bad_sp = [], 0
    for d in ds:
        d = d.clone()
        n_bad_sp += int(not torch.equal(hops_from(d, 0), d.reachable.cpu().bool()))
        s = int(rng.integers(1, d.num_nodes))
        d.reachable_sp = d.reachable.clone()
        d.x_bfs = torch.zeros_like(d.x_bfs)
        d.x_bfs[s] = 1.
        d.reachable_bfs = hops_from(d, s)
        d.bfs_source = s
        del d.reachable
        out.append(d)
    return out, n_bad_sp


def main():
    rng = np.random.default_rng(0)
    rng_extra = np.random.default_rng(1)
    for split in ['training', 'test']:
        orig = torch.load(os.path.join(DATA, f'{split}_data.pt'), weights_only=False)
        new, n_bad_sp = separate(orig, rng)
        if split == 'training':
            extra = [extra_graph(k, rng_extra) for k, n in N_EXTRA.items() for _ in range(n)]
            extra_new, bad = separate(extra, rng_extra)
            assert bad == 0
            print(f'  + {len(extra)} generated graphs ({sum(d.num_nodes for d in extra)} nodes)')
            orig, new = orig + extra, new + extra_new
        # sanity checks: Bellman-Ford fields untouched, BFS labels right, sources distinct
        same_bf = all(torch.equal(a.x, b.x) and torch.equal(a.y, b.y) and torch.equal(a.edge_index, b.edge_index)
                      and torch.equal(a.edge_attr, b.edge_attr) and torch.equal(a.reachable, b.reachable_sp)
                      for a, b in zip(orig, new))
        distinct = all(d.bfs_source != 0 and d.x_bfs[0] == 0 and d.x_bfs.sum() == 1 for d in new)
        label_ok = all(torch.equal(d.reachable_bfs, hops_from(d, d.bfs_source)) for d in new)
        n = sum(d.num_nodes for d in new)
        agree = sum(int((d.reachable_sp == d.reachable_bfs).sum()) for d in new) / n
        print(f'{split}: {len(new)} graphs, {n} nodes; BF fields unchanged: {same_bf}; sources distinct: {distinct}; '
              f'BFS labels ok: {label_ok}; original `reachable` == 2 hops from node 0 on {len(new) - n_bad_sp}/{len(new)} graphs; '
              f'BFS reachable {float(sum(d.reachable_bfs.sum() for d in new)) / n:.3f} of nodes '
              f'(SP-reachable {float(sum(d.reachable_sp.sum() for d in new)) / n:.3f}); '
              f'reachable_sp == reachable_bfs on {agree:.3f} of nodes', flush=True)
        assert same_bf and distinct and label_ok
        torch.save(new, os.path.join(DATA, f'separate_{split}_data.pt'))


if __name__ == '__main__':
    main()
