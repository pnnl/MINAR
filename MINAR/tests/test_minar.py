'''
Tests for MINAR (scores, greedy orders, circuits, incremental circuits, patching).

Uses the Bellman-Ford model of bellman_ford_experiments (seed 0, a few test graphs, zero corruption of x and
edge_attr, MSE loss), a small synthetic GNN whose computation graph has addition edges (built with
`ComputationGraph.add_module`, as for SALSA-CLRS), and a recurrent processor whose weight-shared modules
are called several times per forward pass (as SALSA-CLRS / sequence alignment).

    python MINAR/tests/test_minar.py        (or: pytest MINAR/tests/test_minar.py)
'''
import functools
import os
import random
import sys
import time

import networkx as nx
import torch
import torch_geometric as pyg

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
BF = os.path.join(ROOT, 'bellman_ford_experiments')
sys.path.insert(0, ROOT)

from MINAR import (Circuit, ComputationGraph, EdgeIndex, IncrementalCircuit, LongestPathCircuit,  # noqa: E402
                   TopKCircuit, addition_edges, circuit_masks, compute_eap_ig_scores, compute_eap_scores,
                   compute_weight_grad_scores, greedy_edge_order, greedy_order, interpolate_data, is_addition,
                   masked, open_connectors, patched, prune_edges, record_corrupted_inputs, sorted_edges_by_score,
                   weighted_modules)
from MINAR import EAPScores  # noqa: E402
from MINAR.utils import _apply_model  # noqa: E402

torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
DEVICE = torch.device('cpu')
GRAPHS = [0, 1, 2, 4]  # BF test graphs with 3, 4, 121 and 34 nodes
MSE = torch.nn.MSELoss()
MSE_SUM = torch.nn.MSELoss(reduction='sum')


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@functools.lru_cache(None)
def bf():
    '''(model, clean graphs, corrupted graphs, clean batch, corrupted batch) for the Bellman-Ford model.'''
    sys.path.insert(0, BF)
    from model.MinAggGNN import MinAggGNN
    model = MinAggGNN(1, 8, 2, 1, edge_dim=1)
    model.load_state_dict(torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', 'seed_0', 'model_final.pt'),
                                     map_location=DEVICE))
    model = model.to(DEVICE).eval()
    data = torch.load(os.path.join(BF, 'data', 'test_data.pt'), map_location=DEVICE, weights_only=False)
    clean = [data[i] for i in GRAPHS]
    corr = [d.clone() for d in clean]
    for d in corr:  # the notebooks' corruption
        d.x = torch.zeros_like(d.x)
        d.edge_attr = torch.zeros_like(d.edge_attr)
    batch = pyg.data.Batch.from_data_list(clean)
    batch_corr = pyg.data.Batch.from_data_list(corr)
    return model, clean, corr, batch, batch_corr


def build_bf_graph(model):
    '''The notebooks' computation graph of MinAggGNN(1, 8, 2, 1, edge_dim=1) (bellman_ford_experiments/post_rebuttal/bf_graph.py).'''
    G = ComputationGraph(model)
    G.add_inputs({'edge_attr': [1, model.convs[0].agg_mlp.lins[0].weight[:, -1]],
                  'input_self': [3, model.convs[0].up_mlp.lins[0].weight[:, -1]]})
    G.add_residual_connections({'edge_attr': [5, model.convs[1].agg_mlp.lins[0].weight[:, -1].reshape(1, -1).cpu().detach()]})
    G.add_residual_connections({4: [7, model.convs[1].up_mlp.lins[0].weight[:, -8:].T.cpu().detach()]})
    return G


@functools.lru_cache(None)
def bf_scored():
    '''BF graph with EAP (key 'EAP') and EAP-IG (key 'EAP-IG', 5 steps) scores on the test graphs.'''
    model, clean, corr, _, _ = bf()
    G = build_bf_graph(model)
    G.calculate_scores(clean, corr, MSE, which='EAP')
    G.calculate_scores(clean, corr, MSE, which='EAP-IG', steps=5)
    return G


class TinyGNN(torch.nn.Module):
    '''
    Small GNN with two "side" modules whose outputs are added (addition edges):
        x_in = x[:, :4] + node_lin(x[:, 4:])                     (addition into the input nodes)
        h0   = relu(lins.0(x_in) + sum_{edges into v} edge_lin(edge_attr))   (addition into lins.0)
        out  = lins.2(relu(lins.1(h0)))
    '''
    supports_edge_weight = False
    supports_edge_attr = True

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.in_channels = 4
        self.lins = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 5), torch.nn.Linear(5, 2)])
        self.edge_lin = torch.nn.Linear(1, 4)
        self.node_lin = torch.nn.Linear(1, 4)

    def forward(self, x, edge_index, edge_attr=None):
        x_in = x[:, :4] + self.node_lin(x[:, 4:])
        e = self.edge_lin(edge_attr)
        agg = torch.zeros(x.shape[0], e.shape[1], dtype=e.dtype).index_add(0, edge_index[1], e)
        h = torch.relu(self.lins[0](x_in) + agg)
        h = torch.relu(self.lins[1](h))
        return self.lins[2](h)


def build_tiny_graph(model):
    G = ComputationGraph(model, special_modules=['edge_lin', 'node_lin'])
    G.add_module('edge_lin', model.edge_lin, module_inputs='edge_attr', module_outputs=1, layer=0)
    G.add_module('node_lin', model.node_lin, module_inputs='s', module_outputs=0, layer=0)
    G.correct_layers()
    return G


def tiny_data(seed, n=6, m=14):
    g = torch.Generator().manual_seed(seed)
    edge_index = torch.randint(n, (2, m), generator=g)
    return pyg.data.Data(x=torch.randn(n, 5, generator=g), edge_index=edge_index,
                         edge_attr=torch.rand(m, 1, generator=g))


@functools.lru_cache(None)
def tiny():
    model = TinyGNN().eval()
    clean = [tiny_data(s) for s in range(3)]
    corr = [pyg.data.Data(x=torch.zeros_like(d.x), edge_index=d.edge_index, edge_attr=torch.zeros_like(d.edge_attr))
            for d in clean]
    return model, clean, corr


def tiny_graph_with_scores(seed, ties=True):
    '''Tiny computation graph with random scores under key 'score' (rounded to create ties).'''
    model, _, _ = tiny()
    G = build_tiny_graph(model)
    rng = random.Random(seed)
    for e in G.edges:
        s = rng.uniform(-1, 1)
        G.edges[e]['score'] = round(s, 1) if ties else s
    return model, G


class SharedRecurrent(torch.nn.Module):
    '''
    Recurrent processor with weights shared over 3 steps (every module but enc / dec is called 3 times per
    forward pass), an in-place activation on a module output, and a module on edge rows:
        h = relu(enc(x));  3 x: m_e = msg([h_src(e), edge_attr_e]),  h = h + relu_(lin(h + sum_{e -> v} m_e))
        out = dec(h)
    Called as `model(data)` (no `supports_edge_*` attributes).
    '''
    def __init__(self, seed=0, steps=3):
        super().__init__()
        torch.manual_seed(seed)
        self.steps = steps
        self.enc = torch.nn.Linear(3, 6)
        self.msg = torch.nn.Linear(7, 6)
        self.lin = torch.nn.Linear(6, 6)
        self.dec = torch.nn.Linear(6, 2)

    def forward(self, data):
        src, dst = data.edge_index
        h = torch.relu(self.enc(data.x))
        for _ in range(self.steps):
            m = self.msg(torch.cat([h[src], data.edge_attr], dim=-1))
            agg = torch.zeros_like(h).index_add(0, dst, m)
            h = h + self.lin(h + agg).relu_()
        return self.dec(h)


@functools.lru_cache(None)
def recurrent():
    '''(model, modules, clean graphs, corrupted graphs, clean batch, corrupted batch).'''
    model = SharedRecurrent().eval()
    clean = []
    for s in range(3):
        g = torch.Generator().manual_seed(100 + s)
        n, m = 5 + 2 * s, 12 + 3 * s
        clean.append(pyg.data.Data(x=torch.randn(n, 3, generator=g), edge_index=torch.randint(n, (2, m), generator=g),
                                   edge_attr=torch.rand(m, 1, generator=g)))
    corr = [pyg.data.Data(x=0.3 * torch.randn(d.x.shape, generator=torch.Generator().manual_seed(7)),
                          edge_index=d.edge_index, edge_attr=torch.zeros_like(d.edge_attr)) for d in clean]
    return (model, weighted_modules(model), clean, corr,
            pyg.data.Batch.from_data_list(clean), pyg.data.Batch.from_data_list(corr))


# ---------------------------------------------------------------------------
# Reference implementations (MINAR before the rewrite)
# ---------------------------------------------------------------------------
def ref_greedy_rescan(G, sorted_edges, K):
    '''The original O(K E) greedy of `Circuit._build_circuit_greedy`, returning the order of added edges.'''
    circuit_nodes = set(G.layers[-1])
    circuit_edges, order = set(), []
    while len(order) < K:
        frontier_edges = [edge for edge, score in sorted_edges if (edge[1] in circuit_nodes) and edge not in circuit_edges]
        if not frontier_edges:
            break
        edge_to_add = frontier_edges[0]
        circuit_edges.add(edge_to_add)
        circuit_nodes.add(edge_to_add[0])
        order.append(edge_to_add)
    return order


def ref_greedy_connectors(G, key, K=None):
    '''Destination-membership greedy by rescanning (the rule of new_experiments/pipeline/verify_connectors.py).'''
    addition = [(u, v) for u, v, d in G.edges(data=True) if d.get('addition', False)]
    ranked = [e for e, _ in sorted_edges_by_score(G, key) if not is_addition(G, *e)]
    in_circuit, taken, opened, chosen = set(G.layers[-1]), set(), set(), []

    def close():
        changed = True
        while changed:
            changed = False
            for u, v in addition:
                if v in in_circuit and (u, v) not in opened:
                    opened.add((u, v))
                    in_circuit.add(u)
                    changed = True

    close()
    while K is None or len(chosen) < K:
        frontier = [e for e in ranked if e[1] in in_circuit and e not in taken]
        if not frontier:
            break
        taken.add(frontier[0])
        chosen.append(frontier[0])
        in_circuit.add(frontier[0][0])
        close()
    return chosen, opened


def ref_greedy_from(G, key, root):
    '''Root-restricted greedy by rescanning: the greedy of the per-output circuits of the parallel model.'''
    import heapq
    sorted_edges = sorted(nx.get_edge_attributes(G, key).items(), key=lambda it: abs(it[1]), reverse=True)
    rank = {e: r for r, (e, _) in enumerate(sorted_edges)}
    nodes = {root}
    heap = [(rank[(u, root)], (u, root)) for u in G.predecessors(root)]
    heapq.heapify(heap)
    order = []
    while heap:
        _, (u, v) = heapq.heappop(heap)
        order.append((u, v))
        if u not in nodes:
            nodes.add(u)
            for w in G.predecessors(u):
                heapq.heappush(heap, (rank[(w, u)], (w, u)))
    return order


def ref_top_K(G, sorted_edges, K):
    circuit_edges = set()
    for edge, _ in sorted_edges:
        if len(circuit_edges) >= K:
            break
        circuit_edges.add(edge)
    return circuit_edges


def longest_path(G, sources, targets, top_sort=None, key='weight'):
    '''The original `MINAR.utils.longest_path`, verbatim.'''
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
    tgt_distances = {tgt: distances[tgt] for tgt in targets}
    end, _ = max(tgt_distances.items(), key=lambda item: item[1])
    path = [end]
    while predecessors[path[-1]] is not None:
        path.append(predecessors[path[-1]])
    path.reverse()
    return path


def ref_longest(G, key, sorted_edges, K, include_all_outputs):
    '''The original `Circuit._build_circuit_longest` (one `longest_path` DP per path).'''
    circuit_edges = set()
    if include_all_outputs:
        for output in G.layers[-1]:
            path = longest_path(G, G.layers[0], [output], top_sort=G.layers, key=key)
            circuit_edges.update(zip(path, path[1:]))
    sorted_edges = iter(sorted_edges)
    k = 0
    while k < K:
        edge_to_add, _ = next(sorted_edges)
        if edge_to_add not in circuit_edges:
            pre_path = longest_path(G, G.layers[0], [edge_to_add[0]], top_sort=G.layers, key=key)
            post_path = longest_path(G, [edge_to_add[1]], G.layers[-1], top_sort=G.layers, key=key)
            path = pre_path + post_path
            circuit_edges.update(zip(path, path[1:]))
            k += 1
    return circuit_edges


def ref_circuit(G, edges):
    '''The original Circuit construction: `edge_subgraph` + iterative removal of isolated nodes.'''
    C = nx.DiGraph(G.to_directed(as_view=True).edge_subgraph(edges))
    while True:
        isolated = [v for v in C.nodes
                    if (C.in_degree(v) == 0 and v not in G.layers[0] and 'input' not in v)
                    or (C.out_degree(v) == 0 and v not in G.layers[-1])]
        if not isolated:
            return C
        C.remove_nodes_from(isolated)


def same_graph(C, R):
    return set(C.edges) == set(R.edges) and set(C.nodes) == set(R.nodes)


def ref_weight_grad(model, data, data_corr, loss, modules):
    '''The original `compute_weight_grad_scores` (backward, weight.grad.T).'''
    model.zero_grad(set_to_none=True)
    L = loss(_apply_model(model, data_corr), _apply_model(model, data))
    L.backward()
    out = {n: m.weight.grad.detach().clone().T for n, m in modules.items()}
    model.zero_grad(set_to_none=True)
    return out


def record_inputs(model, modules, data):
    '''`({name: [input of call 0, call 1, ...]}, output)` of a no-grad run.'''
    store = {}
    with torch.no_grad():
        hs = [m.register_forward_hook(lambda mod, i, o, n=n: store.setdefault(n, []).append(i[0].detach().clone()))
              for n, m in modules.items()]
        out = _apply_model(model, data)
        for h in hs:
            h.remove()
    return store, out


def directional_derivative_errors(model, modules, pairs, loss, n_entries=5, seed=0):
    '''
    Worst relative error between EAP[i, j] and d/dt L(out_corr, model(x)) at t = 0 when, at every call t of the
    module, its output j gets + t * w_ji * (z'_{t,i} - z_{t,i}) (bellman_ford_experiments/post_rebuttal/verify_bf.py check 1, per call).
    '''
    g = torch.Generator().manual_seed(seed)
    worst = 0.0
    for d, dc in pairs:
        eap = compute_eap_scores(model, d, dc, loss, modules=modules)
        zc, out_corr = record_inputs(model, modules, dc)
        zin, _ = record_inputs(model, modules, d)
        for n, m in modules.items():
            for _ in range(n_entries):
                i = int(torch.randint(m.weight.shape[1], (1,), generator=g))
                j = int(torch.randint(m.weight.shape[0], (1,), generator=g))
                t = torch.zeros((), requires_grad=True)
                deltas = [m.weight[j, i].detach() * (c[..., i] - z[..., i]) for z, c in zip(zin[n], zc[n])]
                call = [0]

                def hook(mod, inp, out, j=j, deltas=deltas, t=t, call=call):
                    out = out.clone()
                    out[..., j] = out[..., j] + t * deltas[call[0]]
                    call[0] += 1
                    return out
                h = m.register_forward_hook(hook)
                L = loss(out_corr, _apply_model(model, d))
                h.remove()
                assert call[0] == len(deltas), (n, call[0], len(deltas))
                (dt,) = torch.autograd.grad(L, t)
                ref, val = float(dt), float(eap[n][i, j])
                worst = max(worst, abs(val - ref) / max(abs(ref), 1e-8) if abs(ref) > 1e-10 else abs(val))
    return worst


def maxdiff(a, b):
    return float((a - b).abs().max())


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def test_eap_is_directional_derivative():
    model, clean, corr, _, _ = bf()
    G = build_bf_graph(model)
    worst = directional_derivative_errors(model, G.modules, list(zip(clean, corr))[:3], MSE)
    assert worst < 1e-4, f'BF: worst relative error {worst:.2e}'
    tmodel, tclean, tcorr = tiny()
    TG = build_tiny_graph(tmodel)
    worst = directional_derivative_errors(tmodel, TG.modules, list(zip(tclean, tcorr)), MSE, n_entries=8)
    assert worst < 1e-4, f'tiny: worst relative error {worst:.2e}'


def test_eap_ig_one_step_equals_eap():
    model, clean, corr, _, _ = bf()
    mods = build_bf_graph(model).modules
    for d, dc in zip(clean[2:], corr[2:]):
        a = compute_eap_scores(model, d, dc, MSE, modules=mods)
        b = compute_eap_ig_scores(model, d, dc, MSE, steps=1, modules=mods)
        for n in a:
            assert torch.allclose(a[n], b[n], atol=1e-7, rtol=1e-5), n


def test_eap_ig_is_average_of_path_gradients():
    '''
    EAP-IG(m) == (z' - z)^T mean_k g_k * W^T with g_k = dL/d(module output) at x' + k/m (x - x'), k = 1..m,
    computed independently here with full backward hooks (as the SALSA-CLRS / sequence-alignment experiments originally did).
    '''
    model, clean, corr, _, _ = bf()
    mods = build_bf_graph(model).modules
    d, dc = clean[3], corr[3]
    steps = 3
    ig = compute_eap_ig_scores(model, d, dc, MSE, steps=steps, modules=mods)
    zc, out_corr = record_inputs(model, mods, dc)
    z, _ = record_inputs(model, mods, d)
    grad_sum = {}
    for k in range(1, steps + 1):
        a = k / steps
        di = d.clone()
        di.x = (dc.x + a * (d.x - dc.x)).requires_grad_()
        di.edge_attr = dc.edge_attr + a * (d.edge_attr - dc.edge_attr)
        grads = {}
        hs = [m.register_full_backward_hook(lambda mod, gi, go, n=n: grads.__setitem__(n, go[0].detach()))
              for n, m in mods.items()]
        MSE(out_corr, _apply_model(model, di)).backward()
        for h in hs:
            h.remove()
        model.zero_grad(set_to_none=True)
        for n, g in grads.items():
            grad_sum[n] = grad_sum.get(n, 0) + g
    for n, m in mods.items():
        ref = ((zc[n][0] - z[n][0]).T @ (grad_sum[n] / steps)) * m.weight.detach().T
        assert torch.allclose(ig[n], ref, rtol=1e-4, atol=1e-6 * float(ref.abs().max())), n


def test_weight_grad_matches_backward():
    model, clean, corr, _, _ = bf()
    mods = build_bf_graph(model).modules
    for d, dc in zip(clean, corr):
        a = compute_weight_grad_scores(model, d, dc, MSE, modules=mods)
        b = ref_weight_grad(model, d, dc, MSE, mods)
        for n in a:
            assert torch.allclose(a[n], b[n], rtol=1e-6, atol=1e-9), n
    for p in model.parameters():
        assert p.grad is None


def test_custom_pipeline_matches_default():
    '''apply_fn / loss_fn / interpolate_fn are used as documented (same numbers as the defaults).'''
    model, clean, corr, _, _ = bf()
    mods = build_bf_graph(model).modules
    d, dc = clean[3], corr[3]
    calls = {'apply': 0, 'interp': 0}

    def apply_fn(m, obj):
        calls['apply'] += 1
        x, edge_attr = obj if isinstance(obj, tuple) else (obj.x, obj.edge_attr)
        return m(x, d.edge_index, edge_attr=edge_attr)

    def interpolate_fn(data, data_corr, alpha):
        calls['interp'] += 1
        return (data_corr.x + alpha * (data.x - data_corr.x), data_corr.edge_attr + alpha * (data.edge_attr - data_corr.edge_attr))

    def loss_fn(out_corr, out, data):
        assert data is d
        return MSE(out_corr, out)
    a = compute_eap_ig_scores(model, d, dc, MSE, steps=4, modules=mods)
    b = compute_eap_ig_scores(model, d, dc, steps=4, modules=mods, apply_fn=apply_fn, loss_fn=loss_fn,
                              interpolate_fn=interpolate_fn)
    assert calls == {'apply': 6, 'interp': 4}, calls
    for n in a:
        assert torch.allclose(a[n], b[n], rtol=1e-5, atol=1e-9), n


def test_per_sample():
    model, clean, corr, batch, batch_corr = bf()
    # one graph per item: per_sample == after
    for which, kw in [('EAP', {}), ('EAP-IG', {'steps': 3}), ('weight_grad', {})]:
        G1, G2 = build_bf_graph(model), build_bf_graph(model)
        a = G1.calculate_scores(clean[3:4], corr[3:4], MSE, which=which, abs_mode='after', **kw)
        b = G2.calculate_scores(clean[3:4], corr[3:4], MSE, which=which, abs_mode='per_sample', **kw)
        for n in a:
            assert torch.allclose(a[n].abs(), b[n], rtol=1e-5, atol=1e-12), (which, n)
        assert all(abs(G1.edges[e][which] - G2.edges[e][which]) <= 1e-5 * abs(G1.edges[e][which]) + 1e-12
                   for e in G1.edges), which
    # a batch is split by graph: with a summed loss the per-graph terms of the batch are the single-graph scores
    for which, kw in [('EAP', {}), ('EAP-IG', {'steps': 3}), ('weight_grad', {})]:
        G1, G2 = build_bf_graph(model), build_bf_graph(model)
        a = G1.calculate_scores(clean, corr, MSE_SUM, which=which, abs_mode='per_sample', **kw)
        b = G2.calculate_scores([batch], [batch_corr], MSE_SUM, which=which, abs_mode='per_sample', **kw)
        for n in a:
            assert torch.allclose(a[n], b[n], rtol=1e-4, atol=1e-6 * float(a[n].abs().max())), (which, n)
        # and 'after' on the batch is the signed sum of the single-graph scores
        G3, G4 = build_bf_graph(model), build_bf_graph(model)
        a = G3.calculate_scores(clean, corr, MSE_SUM, which=which, **kw)
        b = G4.calculate_scores([batch], [batch_corr], MSE_SUM, which=which, **kw)
        for n in a:
            assert torch.allclose(a[n], b[n], rtol=1e-4, atol=1e-6 * float(a[n].abs().max())), (which, n)


def test_calculate_scores_mapping():
    model, clean, corr, _, _ = bf()
    G = bf_scored()
    for key in ['EAP', 'EAP-IG']:
        assert all(key in G.edges[e] for e in G.edges)
        raw = G.raw_scores[key]
        name = 'convs.1.up_mlp.lins.0'  # inputs: 64 from convs.1.agg_mlp.lins.1, then the 8 residual inputs
        v = f'{name}.3'
        preds = list(G.predecessors(v))
        assert len(preds) == raw[name].shape[0] == 72
        for i, u in enumerate(preds):
            assert G[u][v][key] == float(raw[name][i, 3].abs())
    # tiny graph: addition edges get 0, extra (addition) predecessors fall back to the trailing index
    tmodel, tclean, tcorr = tiny()
    TG = build_tiny_graph(tmodel)
    raw = TG.calculate_scores(tclean, tcorr, MSE, which='EAP')
    assert set(raw) == {'lins.0', 'lins.1', 'lins.2', 'edge_lin', 'node_lin'}
    for u, v in addition_edges(TG):
        assert TG[u][v]['EAP'] == 0.0, (u, v)
    assert all('EAP' in TG.edges[e] for e in TG.edges)
    assert TG['input.1']['lins.0.2']['EAP'] == float(raw['lins.0'][1, 2].abs())
    assert TG['edge_attr']['edge_lin.3']['EAP'] == float(raw['edge_lin'][0, 3].abs())
    assert any(TG.edges[e]['EAP'] > 0 for e in TG.edges)


def test_regex_fallback_mapping():
    '''A non-addition predecessor beyond the module's input size maps to the row of its name's trailing index.'''
    tmodel, tclean, tcorr = tiny()
    TG = build_tiny_graph(tmodel)
    TG.add_residual_connections({'input.1': 'lins.1.2'})  # 5th predecessor of lins.1.2 (lins.1 has 4 inputs)
    preds = list(TG.predecessors('lins.1.2'))
    assert len(preds) == 5 and preds[-1] == 'input.1' and not is_addition(TG, 'input.1', 'lins.1.2')
    raw = TG.calculate_scores(tclean, tcorr, MSE, which='EAP')
    assert raw['lins.1'].shape == (4, 5)
    assert TG['input.1']['lins.1.2']['EAP'] == float(raw['lins.1'][1, 2].abs()) > 0
    for i, u in enumerate(preds[:4]):
        assert TG[u]['lins.1.2']['EAP'] == float(raw['lins.1'][i, 2].abs())


def test_shared_weights_sum_over_calls():
    '''Modules called several times per forward pass: EAP sums over the calls (directional derivative with
    per-call patching), EAP-IG(1) == EAP, and per_sample works for every method.'''
    model, mods, clean, corr, batch, batch_corr = recurrent()
    calls = {}
    hs = [m.register_forward_hook(lambda mod, i, o, n=n: calls.__setitem__(n, calls.get(n, 0) + 1)) for n, m in mods.items()]
    _apply_model(model, clean[0])
    for h in hs:
        h.remove()
    assert calls == {'enc': 1, 'msg': 3, 'lin': 3, 'dec': 1}, calls
    worst = directional_derivative_errors(model, mods, list(zip(clean, corr)) + [(batch, batch_corr)], MSE, n_entries=8)
    assert worst < 1e-4, f'recurrent: worst relative error {worst:.2e}'
    # the score is the sum of the per-call terms, not the last call's term (the old library's bug)
    eap = compute_eap_scores(model, batch, batch_corr, MSE, modules=mods)
    zc, out_corr = record_inputs(model, mods, batch_corr)
    z, _ = record_inputs(model, mods, batch)
    grads = EAPScores._output_grads(model, batch, batch, mods, out_corr, lambda oc, o, data: MSE(oc, o), _apply_model)
    for n in ['msg', 'lin']:
        W_T = mods[n].weight.detach().T
        per_call = [((c - x).T @ g) * W_T for x, c, g in zip(z[n], zc[n], grads[n])]
        assert len(per_call) == 3 and torch.allclose(eap[n], sum(per_call), rtol=1e-5, atol=1e-8)
        assert maxdiff(eap[n], per_call[-1]) > 1e-3 * float(eap[n].abs().max())
    for d, dc in zip(clean + [batch], corr + [batch_corr]):
        a = compute_eap_scores(model, d, dc, MSE, modules=mods)
        b = compute_eap_ig_scores(model, d, dc, MSE, steps=1, modules=mods)
        for n in a:
            assert torch.allclose(a[n], b[n], atol=1e-7, rtol=1e-5), n
    # per_sample: one graph == |after|; a batch == the single-graph scores (summed loss)
    for which, kw in [('EAP', {}), ('EAP-IG', {'steps': 3}), ('weight_grad', {})]:
        fn = {'EAP': compute_eap_scores, 'EAP-IG': compute_eap_ig_scores, 'weight_grad': compute_weight_grad_scores}[which]
        for d, dc in zip(clean, corr):
            a = fn(model, d, dc, MSE, modules=mods, **kw)
            b = fn(model, d, dc, MSE, modules=mods, per_sample=True, **kw)
            for n in a:
                assert torch.allclose(a[n].abs(), b[n], rtol=1e-5, atol=1e-6 * float(b[n].max())), (which, n)
        single = [fn(model, d, dc, MSE_SUM, modules=mods, **kw) for d, dc in zip(clean, corr)]
        ref = {n: sum(s[n].abs() for s in single) for n in mods}
        signed = {n: sum(s[n] for s in single) for n in mods}
        got = fn(model, batch, batch_corr, MSE_SUM, modules=mods, per_sample=True, **kw)
        after = fn(model, batch, batch_corr, MSE_SUM, modules=mods, **kw)
        for n in mods:
            tol = 1e-5 * float(ref[n].abs().max())
            assert torch.allclose(got[n], ref[n], rtol=1e-4, atol=tol), (which, n, maxdiff(got[n], ref[n]))
            assert torch.allclose(after[n], signed[n], rtol=1e-4, atol=tol), (which, n)


def _per_row_reference(model, mods, d, dc, loss):
    '''sum_rows |sum_t (z'_t - z_t)_row^T g_t,row * W^T| by an explicit loop over rows (per-node EAP).'''
    zc, out_corr = record_inputs(model, mods, dc)
    z, _ = record_inputs(model, mods, d)
    grads = EAPScores._output_grads(model, d, d, mods, out_corr, lambda oc, o, data: loss(oc, o), _apply_model)
    ref = {}
    for n, m in mods.items():
        R = z[n][0].shape[0]
        tot = torch.zeros(m.weight.shape[1], m.weight.shape[0])
        for r in range(R):
            S = sum(torch.outer(c[r] - x[r], g[r]) for x, c, g in zip(z[n], zc[n], grads[n]))
            tot += (S * m.weight.detach().T).abs()
        ref[n] = tot
    return ref


def test_per_sample_groups_chunked():
    '''One group per row (graph_index_fn=arange, the per-node pilot) and chunking of the groups.'''
    model, mods, clean, corr, batch, batch_corr = recurrent()
    per_row = lambda data, n: torch.arange(n)  # noqa: E731
    got = compute_eap_scores(model, batch, batch_corr, MSE, modules=mods, per_sample=True, graph_index_fn=per_row)
    ref = _per_row_reference(model, mods, batch, batch_corr, MSE)
    for n in mods:
        assert torch.allclose(got[n], ref[n], rtol=1e-5, atol=1e-6 * float(ref[n].max())), n
    old = EAPScores.PER_SAMPLE_CHUNK_BYTES
    try:
        for which, kw in [('EAP', {}), ('EAP-IG', {'steps': 2}), ('weight_grad', {})]:
            fn = EAPScores.SCORE_FUNCTIONS[which]
            for gi in [per_row, None]:  # per row, per graph
                EAPScores.PER_SAMPLE_CHUNK_BYTES = old
                a = fn(model, batch, batch_corr, MSE, modules=mods, per_sample=True, graph_index_fn=gi, **kw)
                for budget in [1, 3 * 6 * 7 * 4 + 200]:  # one group per chunk; a few groups (with padding) per chunk
                    EAPScores.PER_SAMPLE_CHUNK_BYTES = budget
                    b = fn(model, batch, batch_corr, MSE, modules=mods, per_sample=True, graph_index_fn=gi, **kw)
                    for n in mods:
                        assert torch.allclose(a[n], b[n], rtol=1e-5, atol=1e-7 * float(a[n].max())), (which, budget, n)
            # |.| per row >= |.| per graph >= |.| after summing (triangle inequality)
            EAPScores.PER_SAMPLE_CHUNK_BYTES = old
            rows = fn(model, batch, batch_corr, MSE, modules=mods, per_sample=True, graph_index_fn=per_row, **kw)
            graphs = fn(model, batch, batch_corr, MSE, modules=mods, per_sample=True, **kw)
            after = fn(model, batch, batch_corr, MSE, modules=mods, **kw)
            for n in mods:
                assert bool((rows[n] >= graphs[n] * (1 - 1e-5) - 1e-9).all()), (which, n)
                assert bool((graphs[n] >= after[n].abs() * (1 - 1e-5) - 1e-9).all()), (which, n)
    finally:
        EAPScores.PER_SAMPLE_CHUNK_BYTES = old


def test_abs_group_sums_matches_naive():
    '''_abs_group_sums equals the explicit S_b = sum_t sum_{n in b} x_n^T g_n, for one row per group (the dense
    fast path), uneven and unsorted groups, groups absent from some calls, empty calls, and any chunk budget.'''
    gen = torch.Generator().manual_seed(0)
    n_in, n_out, G = 5, 4, 9
    W = torch.randn(n_out, n_in, generator=gen, dtype=torch.float64)

    def naive(terms, weight):
        S = torch.zeros(G, n_in, n_out, dtype=torch.float64)
        for x, g, idx in terms:
            for n in range(x.shape[0]):
                S[idx[n]] += torch.outer(x[n], g[n])
        if weight is not None:
            S = S * weight.T
        return S.abs().sum(0), S.sum(0)

    def call(index):
        index = torch.as_tensor(index, dtype=torch.long)
        return (torch.randn(len(index), n_in, generator=gen, dtype=torch.float64),
                torch.randn(len(index), n_out, generator=gen, dtype=torch.float64), index)

    per_row = [call(range(G)) for _ in range(3)]                       # per node: one row per group, every call
    mixed = per_row[:1] + [call([3, 0, 0, 7, 3, 3, 8, 1]),             # unsorted, uneven, groups missing
                           call([]),                                   # an empty call
                           call([2, 2, 2, 2, 5]),                      # only two groups
                           call(list(range(G - 1)))]                   # one row per group, but G-1 groups
    for terms in (per_row, mixed):
        for weight in (None, W):
            ref_abs, ref_sum = naive(terms, weight)
            for budget in (None, 1, 600, 3000):  # default; one group per chunk; a few groups per chunk
                got_abs, got_sum = EAPScores._abs_group_sums(terms, weight, chunk_bytes=budget)
                assert torch.allclose(got_abs, ref_abs, rtol=1e-12, atol=1e-12), (budget, weight is None)
                assert torch.allclose(got_sum, ref_sum, rtol=1e-12, atol=1e-12), (budget, weight is None)


def test_interpolate_data():
    d = pyg.data.Data(pos=torch.rand(4, 1), s=torch.ones(4, 1), edge_index=torch.tensor([[0, 1], [1, 2]]),
                      edge_weight=torch.rand(2))
    d.inputs = ['pos', 's']
    dc = d.clone()
    dc.pos = torch.zeros(4, 1)
    dc.edge_weight = torch.zeros(2)
    out = interpolate_data(d, dc, 0.25)  # SALSA-CLRS style: node inputs named in data.inputs, no x
    assert torch.allclose(out.pos, 0.25 * d.pos) and torch.allclose(out.edge_weight, 0.25 * d.edge_weight)
    assert torch.equal(out.s, d.s) and torch.equal(out.edge_index, d.edge_index)
    assert torch.equal(d.pos, out.pos / 0.25) and dc.pos.abs().sum() == 0  # inputs not mutated
    out = interpolate_data(d, dc, 0.5, keys=('pos',))
    assert torch.equal(out.edge_weight, d.edge_weight)

    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    tok = pyg.data.Data(x=torch.tensor([[1], [2]]), edge_index=torch.tensor([[0], [1]]))
    tok_c = pyg.data.Data(x=torch.tensor([[0], [0]]), edge_index=torch.tensor([[0], [1]]))
    assert raises(lambda: interpolate_data(tok, tok_c, 0.5))  # token ids cannot be interpolated
    same = pyg.data.Data(x=torch.rand(3, 2), edge_index=torch.tensor([[0], [1]]))
    other = pyg.data.Data(x=same.x.clone(), edge_index=torch.tensor([[1], [2]]))
    assert raises(lambda: interpolate_data(same, other, 0.5))  # the corruption is not in the interpolated keys
    missing = pyg.data.Data(x=same.x.clone(), edge_index=same.edge_index, edge_attr=torch.rand(1, 1))
    assert raises(lambda: interpolate_data(missing, same, 0.5))  # edge_attr only in the clean data


def test_linear_modules_only():
    class EmbedNormLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(5, 4)
            self.norm = torch.nn.LayerNorm(4)
            self.conv = torch.nn.Conv1d(1, 1, 1)
            self.lin = torch.nn.Linear(4, 3)
            self.lin2 = pyg.nn.Linear(3, 2)

        def forward(self, data):
            return self.lin2(self.lin(self.norm(self.emb(data.x))))
    model = EmbedNormLinear().eval()
    assert set(weighted_modules(model)) == {'lin', 'lin2'}
    d = pyg.data.Data(x=torch.tensor([1, 2, 3]), num_nodes=3)
    dc = pyg.data.Data(x=torch.tensor([0, 0, 0]), num_nodes=3)
    a = compute_eap_scores(model, d, dc, MSE)
    assert set(a) == {'lin', 'lin2'} and a['lin'].shape == (4, 3) and a['lin2'].shape == (3, 2)
    for bad in ['emb', 'norm', 'conv']:
        for fn in [compute_eap_scores, compute_weight_grad_scores]:
            try:
                fn(model, d, dc, MSE, modules={bad: getattr(model, bad)})
                raise RuntimeError(f'{bad} accepted')
            except ValueError:
                pass
    # arguments after `loss` are keyword-only (positional `modules` used to mean `steps` for EAP-IG)
    for fn in [compute_eap_scores, compute_eap_ig_scores, compute_weight_grad_scores]:
        try:
            fn(model, d, dc, MSE, weighted_modules(model))
            raise RuntimeError(f'{fn.__name__} took a positional argument after loss')
        except TypeError:
            pass


class WideAddition(torch.nn.Module):
    '''lins.0: Linear(4, 8) (out_features > in_features) with edge_lin: Linear(1, 8) added into its outputs.'''
    supports_edge_weight = False
    supports_edge_attr = True

    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.in_channels = 4
        self.lins = torch.nn.ModuleList([torch.nn.Linear(4, 8), torch.nn.Linear(8, 2)])
        self.edge_lin = torch.nn.Linear(1, 8)

    def forward(self, x, edge_index, edge_attr=None):
        e = self.edge_lin(edge_attr)
        agg = torch.zeros(x.shape[0], e.shape[1], dtype=e.dtype).index_add(0, edge_index[1], e)
        return self.lins[1](torch.relu(self.lins[0](x) + agg))


def test_addition_edges_into_wide_module():
    '''Addition predecessors are not weight rows: an addition edge into a module with out > in features maps to
    0 (it used to go through the regex fallback and index past the score's rows).'''
    model = WideAddition().eval()
    G = ComputationGraph(model, special_modules=['edge_lin'])
    G.add_module('edge_lin', model.edge_lin, module_inputs='edge_attr', module_outputs=1, layer=0)
    G.correct_layers()
    adds = addition_edges(G)
    assert adds and all(v.startswith('lins.0.') for _, v in adds)
    clean = [tiny_data(s) for s in range(2)]
    for d in clean:
        d.x = d.x[:, :4]
    corr = [pyg.data.Data(x=torch.zeros_like(d.x), edge_index=d.edge_index, edge_attr=torch.zeros_like(d.edge_attr))
            for d in clean]
    for which in ['EAP', 'EAP-IG', 'weight_grad']:
        raw = G.calculate_scores(clean, corr, MSE, which=which)
        assert raw['lins.0'].shape == (4, 8)
        for u, v in adds:
            assert G[u][v][which] == 0.0, (which, u, v)
        for j in range(8):
            v = f'lins.0.{j}'
            preds = [u for u in G.predecessors(v) if not is_addition(G, u, v)]
            assert len(preds) == 4
            for i, u in enumerate(preds):
                assert G[u][v][which] == float(raw['lins.0'][i, j].abs())
        assert any(G.edges[e][which] > 0 for e in G.edges)


def test_graph_index():
    d = pyg.data.Data(x=torch.zeros(5, 2), edge_index=torch.tensor([[0, 3, 4], [1, 4, 3]]),
                      batch=torch.tensor([0, 0, 0, 1, 1]))
    assert torch.equal(EAPScores.graph_index(d, 5), d.batch)  # plain Data with a batch vector: 2 graphs
    assert torch.equal(EAPScores.graph_index(d, 3), torch.tensor([0, 1, 1]))
    one = pyg.data.Data(x=torch.zeros(3, 2), edge_index=torch.tensor([[0], [1]]), batch=torch.zeros(3, dtype=torch.long))
    assert torch.equal(EAPScores.graph_index(one, 3), torch.zeros(3, dtype=torch.long))
    assert torch.equal(EAPScores.graph_index(pyg.data.Data(x=torch.zeros(3, 2)), 3), torch.zeros(3, dtype=torch.long))
    _, _, _, _, batch, _ = recurrent()
    assert torch.equal(EAPScores.graph_index(batch, batch.num_nodes), batch.batch)
    # per_sample on a plain Data with a batch vector splits by graph (it used to return |batch score|)
    model, mods, clean, corr, batch, batch_corr = recurrent()
    plain = pyg.data.Data(x=batch.x, edge_index=batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch)
    plain_c = pyg.data.Data(x=batch_corr.x, edge_index=batch_corr.edge_index, edge_attr=batch_corr.edge_attr,
                            batch=batch_corr.batch)
    a = compute_eap_scores(model, batch, batch_corr, MSE_SUM, modules=mods, per_sample=True)
    b = compute_eap_scores(model, plain, plain_c, MSE_SUM, modules=mods, per_sample=True)
    for n in mods:
        assert torch.allclose(a[n], b[n], rtol=1e-6, atol=1e-9), n


def test_identical_pair_scores_zero():
    '''An unchanged (clean, corrupted) pair scores exactly 0 with every method (EAP-IG used to raise).'''
    model, mods, clean, corr, batch, batch_corr = recurrent()
    d = clean[0]
    same = interpolate_data(d, d.clone(), 0.5)
    assert torch.equal(same.x, d.x) and same is not d
    for fn, kw in [(compute_eap_scores, {}), (compute_eap_ig_scores, {'steps': 3}), (compute_weight_grad_scores, {})]:
        for per_sample in [False, True]:
            s = fn(model, d, d.clone(), MSE, modules=mods, per_sample=per_sample, **kw)
            assert all(float(v.abs().max()) == 0 for v in s.values()), fn.__name__
    # calculate_scores over pairs with one unchanged pair: that pair adds 0
    bmodel, bclean, bcorr, _, _ = bf()
    G1, G2 = build_bf_graph(bmodel), build_bf_graph(bmodel)
    a = G1.calculate_scores(bclean[:2], bcorr[:2], MSE, which='EAP-IG', steps=3)
    b = G2.calculate_scores(bclean[:2] + [bclean[2]], bcorr[:2] + [bclean[2].clone()], MSE, which='EAP-IG', steps=3)
    n_a, n_b = sum(g.num_nodes for g in bclean[:2]), sum(g.num_nodes for g in bclean[:3])
    for n in a:
        assert torch.allclose(a[n] * n_a, b[n] * n_b, rtol=1e-6, atol=1e-12), n


class InputDependentSteps(torch.nn.Module):
    '''`lin` is called twice when 0.4 < mean(x) < 0.6, else once (the call count depends on the input values).'''
    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.lin = torch.nn.Linear(2, 2)
        self.dec = torch.nn.Linear(2, 1)

    def forward(self, data):
        h = data.x
        for _ in range(2 if 0.4 < float(data.x.mean()) < 0.6 else 1):
            h = torch.tanh(self.lin(h))
        return self.dec(h)


def test_ig_steps_with_different_call_counts_raise():
    model = InputDependentSteps().eval()
    d = pyg.data.Data(x=torch.ones(3, 2), num_nodes=3)
    dc = pyg.data.Data(x=torch.zeros(3, 2), num_nodes=3)
    compute_eap_ig_scores(model, d, dc, MSE, steps=3)  # alpha = 1/3, 2/3, 1: one call each
    try:  # alpha = 1/4, 1/2, 3/4, 1: the alpha = 1/2 run calls lin twice
        compute_eap_ig_scores(model, d, dc, MSE, steps=4)
        raise RuntimeError('EAP-IG accepted steps with different call counts')
    except ValueError:
        pass


def test_weight_grad_sum_check_tolerance():
    '''The per_sample weight_grad check uses the SALSA-CLRS pipeline's tolerance for graphs (an error of 5e-4 max|grad| fails) and
    allows the rounding of many cancelling terms for custom groupings.'''
    model, mods, clean, corr, batch, batch_corr = recurrent()
    compute_weight_grad_scores(model, batch, batch_corr, MSE, modules=mods, per_sample=True)
    orig = EAPScores._abs_group_sums

    def perturbed(terms, weight=None, chunk_bytes=None):
        total, signed = orig(terms, weight, chunk_bytes)
        return total, signed + 5e-4 * float(signed.abs().max())
    EAPScores._abs_group_sums = perturbed
    try:
        compute_weight_grad_scores(model, batch, batch_corr, MSE, modules=mods, per_sample=True)
        raise RuntimeError('a split off by 5e-4 max|grad| passed the check')
    except AssertionError:
        pass
    finally:
        EAPScores._abs_group_sums = orig
    rows = compute_weight_grad_scores(model, batch, batch_corr, MSE, modules=mods, per_sample=True,
                                      graph_index_fn=lambda data, n: torch.arange(n))
    assert set(rows) == set(mods)


def test_calculate_scores_wrapper_model():
    '''calculate_scores(model=outer, loss_fn=..., key=...) on a graph of inner modules (the SALSA-CLRS /
    sequence-alignment path) equals the score function on the outer model; data is left untouched.'''
    model, mods, clean, corr, batch, batch_corr = recurrent()

    class Outer(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, data):
            return self.inner(data), data.x.sum()  # tuple output, as EncodeProcessDecode
    outer = Outer(model).eval()
    G = ComputationGraph(model.lin, module_name='lin')
    assert set(G.modules) == {'lin'}
    loss_fn = lambda oc, o, data: MSE_SUM(o[0], oc[0])  # noqa: E731
    for which, kw in [('EAP', {}), ('EAP-IG', {'steps': 3}), ('weight_grad', {})]:
        for abs_mode in ['after', 'per_sample']:
            raw = G.calculate_scores(clean, corr, which=which, key=f'k_{which}', abs_mode=abs_mode, model=outer,
                                     loss_fn=loss_fn, **kw)
            fn = EAPScores.SCORE_FUNCTIONS[which]
            ref = sum(fn(outer, d, dc, modules=G.modules, loss_fn=loss_fn, per_sample=abs_mode == 'per_sample',
                         **kw)['lin'] for d, dc in zip(clean, corr)) / sum(d.num_nodes for d in clean)
            assert torch.allclose(raw['lin'], ref, rtol=1e-6, atol=1e-9), (which, abs_mode)
            assert G.raw_scores[f'k_{which}'] is raw
            assert G['input.2']['lin.1'][f'k_{which}'] == float(raw['lin'][2, 1].abs())
            for d in clean + corr:
                assert not d.x.requires_grad and not d.edge_attr.requires_grad and d.x.grad is None


# ---------------------------------------------------------------------------
# Greedy orders
# ---------------------------------------------------------------------------
def test_heap_greedy_equals_rescan():
    G = bf_scored()
    for key in ['EAP', 'EAP-IG']:
        sorted_edges = sorted_edges_by_score(G, key)
        ref = ref_greedy_rescan(G, sorted_edges, 150)
        assert greedy_edge_order(G, sorted_edges, 150, connectors=False) == ref
        assert greedy_edge_order(G, sorted_edges, connectors=False)[:150] == ref
        # no addition edges in the BF graph: connectors change nothing
        assert greedy_order(G, key, K=150) == ref
    for seed in range(5):
        _, TG = tiny_graph_with_scores(seed)
        sorted_edges = sorted_edges_by_score(TG, 'score')
        full = greedy_edge_order(TG, sorted_edges, connectors=False)
        assert full == ref_greedy_rescan(TG, sorted_edges, TG.number_of_edges())
        for K in [0, 1, 5, 17]:
            assert greedy_edge_order(TG, sorted_edges, K, connectors=False) == full[:K]


def test_heap_greedy_connectors_equals_brute_force():
    for seed in range(5):
        _, TG = tiny_graph_with_scores(seed)
        order = greedy_order(TG, 'score')
        additions = addition_edges(TG)
        weight_edges = [e for e in order if e not in additions]
        chosen, opened = ref_greedy_connectors(TG, 'score')
        assert weight_edges == chosen
        assert {e for e in order if e in additions} == opened
        assert len(set(order)) == len(order)
        for K in [0, 1, 3, 8, 20]:
            chosen_K, opened_K = ref_greedy_connectors(TG, 'score', K)
            prefix = greedy_order(TG, 'score', K=K)
            assert [e for e in prefix if e not in additions] == chosen_K
            assert {e for e in prefix if e in additions} == opened_K
            ic = IncrementalCircuit(TG, order).advance(K)
            kept = prune_edges(TG, set(chosen_K) | opened_K)
            assert ic.active == kept - additions and ic.connectors == kept & additions


def test_greedy_roots():
    G = bf_scored()
    model = bf()[0]
    out = G.layers[-1][0]
    ref = ref_greedy_from(G, 'EAP', out)
    assert greedy_order(G, 'EAP', connectors=False, roots=[out]) == ref
    assert greedy_order(G, 'EAP', roots=[out]) == ref
    C1 = Circuit(model, G, K=20, key='EAP', roots=[out])
    C2 = Circuit(model, G, edges=ref[:20])
    assert same_graph(C1, C2)


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------
def test_circuit_order_and_edges():
    G = bf_scored()
    model = bf()[0]
    for key in ['EAP', 'EAP-IG']:
        order = greedy_order(G, key)
        for K in [10, 50]:
            c1 = Circuit(model, G, K=K, key=key)
            c2 = Circuit(model, G, K=K, key=key, order=order)
            c3 = Circuit(model, G, edges=order[:K])
            assert same_graph(c1, c2) and same_graph(c1, c3), (key, K)
            assert c1.layers == c2.layers
    for seed in range(3):
        tmodel, TG = tiny_graph_with_scores(seed)
        for connectors in [True, False]:
            order = greedy_order(TG, 'score', connectors=connectors)
            for K in [1, 4, 9, 30]:
                c1 = Circuit(tmodel, TG, K=K, key='score', connectors=connectors)
                c2 = Circuit(tmodel, TG, K=K, key='score', connectors=connectors, order=order)
                assert same_graph(c1, c2), (seed, connectors, K)


def test_circuit_without_connectors_is_original_minar():
    G = bf_scored()
    model = bf()[0]
    for key in ['EAP', 'EAP-IG']:
        sorted_edges = sorted_edges_by_score(G, key)
        for K in [10, 50]:
            ref = ref_circuit(G, set(ref_greedy_rescan(G, sorted_edges, K)))
            assert same_graph(Circuit(model, G, K=K, key=key, connectors=False), ref), (key, K)
            assert same_graph(Circuit(model, G, K=K, key=key), ref), (key, K)  # no addition edges in BF
        K = 30
        ref = ref_circuit(G, ref_top_K(G, sorted_edges, K))
        assert same_graph(Circuit(model, G, K=K, key=key, circuit_algorithm='top_K', connectors=False), ref)
        K = 10
        for inc in [True, False]:
            ref = ref_circuit(G, ref_longest(G, key, sorted_edges, K, inc))
            C = Circuit(model, G, K=K, key=key, circuit_algorithm='longest_path', include_all_outputs=inc,
                        connectors=False)
            assert same_graph(C, ref), (key, inc)
    for seed in range(5):
        tmodel, TG = tiny_graph_with_scores(seed)
        sorted_edges = sorted_edges_by_score(TG, 'score')
        for K in [1, 3, 7, 15, 40]:
            ref = ref_circuit(TG, set(ref_greedy_rescan(TG, sorted_edges, K)))
            assert same_graph(Circuit(tmodel, TG, K=K, key='score', connectors=False), ref), (seed, K)
            ref = ref_circuit(TG, ref_top_K(TG, sorted_edges, K))
            assert same_graph(Circuit(tmodel, TG, K=K, key='score', circuit_algorithm='top_K', connectors=False), ref)
            for inc in ([True, False] if K <= 7 else []):  # larger K run out of edges not yet on a path
                ref = ref_circuit(TG, ref_longest(TG, 'score', sorted_edges, K, inc))
                C = Circuit(tmodel, TG, K=K, key='score', circuit_algorithm='longest_path', include_all_outputs=inc,
                            connectors=False)
                assert same_graph(C, ref), (seed, K, inc)


def test_circuit_connectors_match_incremental():
    for seed in range(5):
        tmodel, TG = tiny_graph_with_scores(seed)
        E = EdgeIndex(TG)
        additions = addition_edges(TG)
        for connectors in [True, False]:
            ic = IncrementalCircuit(TG, greedy_order(TG, 'score', connectors=connectors), E, connectors=connectors)
            tk = TopKCircuit(TG, 'score', E, connectors=connectors)
            lp = LongestPathCircuit(TG, 'score', E, connectors=connectors)
            lp_all = LongestPathCircuit(TG, 'score', E, include_all_outputs=True, connectors=connectors)
            for K in [0, 1, 2, 5, 10, 25]:
                for inc, alg, kw in [(ic, 'greedy', {}), (tk, 'top_K', {}),
                                     (lp, 'longest_path', {'include_all_outputs': False}),
                                     (lp_all, 'longest_path', {'include_all_outputs': True})]:
                    inc.advance(K)
                    C = Circuit(tmodel, TG, K=K, key='score', circuit_algorithm=alg, connectors=connectors, **kw)
                    assert set(C.edges) == inc.edges, (seed, connectors, alg, K, kw)
                    assert C.weight_edges == (inc.active if connectors else inc.active - additions)
                    if connectors:
                        assert C.connector_edges == inc.connectors
                    if alg != 'longest_path':
                        assert inc.n_edges <= K
                    masks = C.edge_masks()
                    for n in masks:
                        assert torch.equal(masks[n], inc.masks[n]), (seed, alg, K, n)
                    assert all(torch.equal(circuit_masks(C)[n], E.masks(C.edges)[n]) for n in masks)
            if connectors:  # every kept connector is fed, and the full order gives all-ones masks
                ic.advance(len(ic.order))
                assert all(u in TG.layers[0] or 'input' in u or any(x == u for _, x in ic.edges)
                           for u, _ in ic.connectors)
                assert all(bool((m == 1).all()) for m in ic.masks.values())


def test_circuit_builds_graph_when_G_is_none():
    model = bf()[0]
    C = Circuit(model, G=None, K=1, key='weight', circuit_algorithm='longest_path')
    assert isinstance(C.G, ComputationGraph) and C.G.number_of_edges() > 0 and C.number_of_edges() > 0


def test_connectors_without_pruning_are_open_only():
    '''With prune=False only the open connectors are in the circuit (destination in the circuit, closed under
    joining tails), for every algorithm; with pruning the circuits are unchanged.'''
    some_closed = False
    for seed in range(5):
        tmodel, TG = tiny_graph_with_scores(seed)
        additions = addition_edges(TG)
        outputs = set(TG.layers[-1])
        order = greedy_order(TG, 'score')
        for K in [1, 2, 4, 9]:
            variants = [dict(circuit_algorithm='greedy'), dict(circuit_algorithm='top_K'),
                        dict(circuit_algorithm='longest_path', include_all_outputs=False),
                        dict(circuit_algorithm='longest_path', include_all_outputs=True),
                        dict(order=order), dict(edges=[e for e in order if e not in additions][:K])]
            for kw in variants:
                C = Circuit(tmodel, TG, K=K, key='score', prune=False, **kw)
                nodes = outputs | {v for e in C.weight_edges for v in e}
                assert C.connector_edges == open_connectors(TG, nodes), (seed, K, kw)
                some_closed |= C.connector_edges != additions
                P = Circuit(tmodel, TG, K=K, key='score', **kw)
                assert set(P.edges) == prune_edges(TG, set(C.edges)), (seed, K, kw)
                # the rule the SALSA-CLRS results were computed with (the pipeline's former _EdgeSetCircuit): prune the
                # selected weight edges together with ALL addition edges
                assert set(P.edges) == prune_edges(TG, C.weight_edges | additions), (seed, K, kw)
    assert some_closed  # the check is not vacuous
    # the same on the incremental circuits
    for seed in range(5):
        _, TG = tiny_graph_with_scores(seed)
        additions = addition_edges(TG)
        for circ in [TopKCircuit(TG, 'score'), LongestPathCircuit(TG, 'score'),
                     LongestPathCircuit(TG, 'score', include_all_outputs=True)]:
            for K in [1, 3, 6, 12]:
                circ.advance(K)
                assert circ.edges == prune_edges(TG, circ.raw | additions), (seed, type(circ).__name__, K)


def test_greedy_hook_override():
    '''Subclasses overriding `_build_circuit_greedy` (as the Bellman-Ford experiments' OrderedCircuit / SetCircuit
    once did) still get their own edge set.'''
    model = bf()[0]
    G = bf_scored()

    class SetCircuit(Circuit):
        def __init__(self, model, G, edges):
            self._edges = set(map(tuple, edges))
            super().__init__(model, G, K=max(len(self._edges), 1), key='weight')

        def _build_circuit_greedy(self, K, sorted_edges):
            self.layers[-1] = list(set(self.G.layers[-1]))
            for u, _ in self._edges:
                layer = self.G.nodes[u]['layer']
                if u not in self.layers[layer]:
                    self.layers[layer].append(u)
            return self._edges
    order = greedy_order(G, 'EAP-IG')
    top = [e for e, _ in sorted_edges_by_score(G, 'EAP')]
    differs = False
    for K in [5, 20, 60]:
        for edges in [order[:K], top[:K]]:
            C = SetCircuit(model, G, edges)
            R = Circuit(model, G, edges=edges)
            assert same_graph(C, R) and C.layers == R.layers, K
            differs |= not same_graph(C, Circuit(model, G, K=K, key='weight'))
    assert differs  # without the hook, SetCircuit would be the greedy circuit on 'weight'


def test_circuit_eval_module():
    model, mods, clean, corr, batch, batch_corr = recurrent()

    class Wrapper(torch.nn.Module):  # e.g. EncodeProcessDecode around a scored processor
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, data):
            assert not self.training, 'outer model in train mode'
            return self.inner(data)
    outer = Wrapper(model)
    G = ComputationGraph(model.lin, module_name='lin')
    assert set(G.modules) == {'lin'}
    order = [(u, v) for u, v in G.edges]
    C = Circuit(model, G, order=order, K=5, eval_module=outer, connectors=False)
    outer.train()
    out = C.forward(batch, apply_fn=lambda m, d: outer(d))
    assert not outer.training and not model.training and out.shape == (batch.num_nodes, 2)
    outer.train()
    C.ablate_circuit(batch, apply_fn=lambda m, d: outer(d))
    assert not outer.training
    outer.eval()


# ---------------------------------------------------------------------------
# Patching
# ---------------------------------------------------------------------------
def _patching_checks(model, G, C, batch, batch_corr, tol):
    zeros = {n: [torch.zeros_like(x) for x in xs]
             for n, xs in record_corrupted_inputs(model, G, [batch])[0].items()}
    corr = record_corrupted_inputs(model, G, [batch_corr])[0]
    masks = circuit_masks(C)
    with torch.no_grad():
        clean_out = _apply_model(model, batch)
        corr_out = _apply_model(model, batch_corr)
        ref_circuit_out, ref_ablate_out = C.forward(batch), C.ablate_circuit(batch)
        with patched(G, masks, 'circuit', zeros):
            got = _apply_model(model, batch)
        assert maxdiff(got, ref_circuit_out) <= tol, "x'=0 circuit != Circuit.forward"
        with patched(G, masks, 'ablate', zeros):
            got = _apply_model(model, batch)
        assert maxdiff(got, ref_ablate_out) <= tol, "x'=0 ablate != Circuit.ablate_circuit"
        with masked(G, masks, 'circuit'):
            assert maxdiff(_apply_model(model, batch), ref_circuit_out) <= tol
        with masked(G, masks, 'ablate'):
            assert maxdiff(_apply_model(model, batch), ref_ablate_out) <= tol
        ones = {n: torch.ones_like(m) for n, m in masks.items()}
        none = {n: torch.zeros_like(m) for n, m in masks.items()}
        with patched(G, ones, 'circuit', corr):
            assert maxdiff(_apply_model(model, batch), clean_out) <= tol, 'keeping every edge != clean model'
        with patched(G, none, 'circuit', corr):
            assert maxdiff(_apply_model(model, batch), corr_out) <= tol, 'patching every edge != corrupted model'
        with patched(G, ones, 'ablate', corr):
            assert maxdiff(_apply_model(model, batch), corr_out) <= tol
        # one recorded call per module: a second forward under the same context must fail
        try:
            with patched(G, masks, 'circuit', corr):
                _apply_model(model, batch)
                _apply_model(model, batch)
            raise RuntimeError('step counter did not catch a second forward pass')
        except AssertionError:
            pass
        # the model is unchanged afterwards
        assert maxdiff(_apply_model(model, batch), clean_out) == 0
    return maxdiff(clean_out, corr_out)


def test_patching_call_checks():
    '''record_corrupted_inputs(expected_calls=...) and the exit check of patched (fewer calls than recorded).'''
    model, mods, clean, corr, batch, batch_corr = recurrent()
    G = ComputationGraph(model.lin, module_name='lin')
    rec = record_corrupted_inputs(model, G, [batch_corr], expected_calls=lambda d: model.steps)[0]
    assert len(rec['lin']) == 3
    try:
        record_corrupted_inputs(model, G, [batch_corr], expected_calls=lambda d: 2)
        raise RuntimeError('expected_calls not checked')
    except AssertionError:
        pass
    masks = {'lin': torch.ones_like(model.lin.weight)}
    with torch.no_grad():
        with patched(G, masks, 'circuit', rec):  # all 3 recorded calls used
            _apply_model(model, batch)
        with patched(G, masks, 'circuit', rec):  # not run at all: nothing to check
            pass
        model.steps = 2
        try:
            with patched(G, masks, 'circuit', rec):
                _apply_model(model, batch)
            raise RuntimeError('a patched run with fewer calls than recorded passed')
        except AssertionError:
            pass
        finally:
            model.steps = 3
        model.steps = 2
        try:
            with patched(G, masks, 'circuit', rec, check_calls=False):
                _apply_model(model, batch)
        finally:
            model.steps = 3


def test_patching():
    model, _, _, batch, batch_corr = bf()
    G = bf_scored()
    C = Circuit(model, G, K=10, key='EAP-IG')
    scale = float(_apply_model(model, batch).abs().max())
    gap = _patching_checks(model, G, C, batch, batch_corr, tol=1e-5 * max(scale, 1.0))
    assert gap > 1e-3  # the clean and corrupted models differ, so the checks are not vacuous
    tmodel, tclean, tcorr = tiny()
    tb, tbc = pyg.data.Batch.from_data_list(tclean), pyg.data.Batch.from_data_list(tcorr)
    for seed in range(3):
        _, TG = tiny_graph_with_scores(seed)
        TC = Circuit(tmodel, TG, K=6, key='score')
        _patching_checks(tmodel, TG, TC, tb, tbc, tol=1e-5)


# ---------------------------------------------------------------------------
def main():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith('test_') and callable(fn)]
    failed = 0
    for name, fn in tests:
        t = time.time()
        try:
            fn()
            print(f'PASS  {name} ({time.time() - t:.1f}s)', flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {name}: {type(e).__name__}: {e}', flush=True)
    print(f'{len(tests) - failed}/{len(tests)} passed')
    return failed


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
