'''
Textbook EAP / EAP-IG for the Bellman-Ford MinAggGNN computation graph (MINAR's `ComputationGraph`
with the notebooks' extra inputs and residual connections), next to MINAR's library scores.

For the computation edge psi_i -> psi_j with weight w_ji of a linear module (z = module input,
a = module output = pre-activation):
    EAP     sum_n (z'_ni - z_ni) * w_ji * dL/da_nj                         (Syed et al.)
    EAP-IG  as EAP with dL/da_nj averaged over the inputs x' + k/m (x - x'), k = 1..m   (Hanna et al.)
MINAR's library EAP pairs the change of the module *output* (after the following activation) with the
gradient w.r.t. the module *input* and has no weight factor; its EAP-IG uses alpha = 0..(m-1)/m.

Scores (`BFComputationGraph.calculate_scores(which=...)`), each graph of the test set scored separately:
    weight_grad, EAP, EAP-IG                 |sum over graphs of the signed score| / total nodes (the
                                             default abs_mode='after', MINAR's convention); with
                                             abs_mode='per_sample', sum over graphs of |score| instead
    weight_grad-lib, EAP-lib, EAP-IG-lib     MINAR's functions and convention (|sum over graphs|), i.e.
                                             the notebooks' scores. weight_grad-lib == weight_grad
The loss is the notebooks' `loss(out_corr, out_clean)`.

Normalization (`norm`): 'nodes' (default, MINAR since commit 72d21b1) divides the sum over graphs by the total
number of nodes, so every node weighs the same; 'graphs' (MINAR before 72d21b1) divides each graph's score by
its own node count and averages over graphs, so every graph weighs the same. The test graphs have 3-199 nodes,
so the two rank edges differently. circuit_sizes.ipynb's saved output was produced with 'graphs'.
'''
import os
import re
import sys

import networkx as nx
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, ROOT)
from MINAR.ComputationGraph import ComputationGraph  # noqa: E402
from MINAR.EAPScores import (compute_eap_ig_scores as lib_eap_ig, compute_eap_scores as lib_eap,  # noqa: E402
                             compute_weight_grad_scores as lib_weight_grad)
from MINAR.utils import _apply_model  # noqa: E402


def build_bf_graph(model, cls=None):
    '''The notebooks' computation graph of MinAggGNN(1, 8, 2, 1, edge_dim=1).'''
    G = (cls or BFComputationGraph)(model)
    G.add_inputs({'edge_attr': [1, model.convs[0].agg_mlp.lins[0].weight[:, -1]],
                  'input_self': [3, model.convs[0].up_mlp.lins[0].weight[:, -1]]})
    G.add_residual_connections({'edge_attr': [5, model.convs[1].agg_mlp.lins[0].weight[:, -1].reshape(1, -1).cpu().detach()]})
    G.add_residual_connections({4: [7, model.convs[1].up_mlp.lins[0].weight[:, -8:].T.cpu().detach()]})
    return G


def _record(modules, inputs, outputs=None):
    '''Forward hooks storing each call's module input (and output, to attach gradient hooks).'''
    def hook(name):
        def _h(module, inp, out):
            inputs.setdefault(name, []).append(inp[0].detach().clone())
            if outputs is not None:
                outputs.setdefault(name, []).append(out)
        return _h
    return [m.register_forward_hook(hook(n)) for n, m in modules.items()]


def _output_grads(model, data, modules, out_corr, loss):
    '''dL/d(module output) for every call of every module on `data` (inputs may be interpolated).'''
    outs = {}
    handles = _record(modules, {}, outs)
    out = _apply_model(model, data)
    for h in handles:
        h.remove()
    flat = [(n, i, o) for n, lst in outs.items() for i, o in enumerate(lst)]
    L = loss(out_corr, out)
    grads = torch.autograd.grad(L, [o for _, _, o in flat], allow_unused=True)
    res = {}
    for (n, i, o), g in zip(flat, grads):
        res.setdefault(n, []).append(torch.zeros_like(o) if g is None else g.detach())
    return res


def _textbook(model, data, data_corr, loss, modules, steps):
    model.zero_grad(set_to_none=True)
    clean_in, corr_in = {}, {}
    with torch.no_grad():
        h = _record(modules, corr_in)
        out_corr = _apply_model(model, data_corr)
        for x in h:
            x.remove()
        h = _record(modules, clean_in)
        _apply_model(model, data)
        for x in h:
            x.remove()
    if steps is None:  # EAP: gradient at the clean input
        grads = _output_grads(model, data, modules, out_corr, loss)
    else:              # EAP-IG: average over x' + k/m (x - x'), k = 1..m
        grads = None
        for k in range(1, steps + 1):
            a = k / steps
            d = data.clone()
            d.x = data_corr.x + a * (data.x - data_corr.x)
            if getattr(data, 'edge_attr', None) is not None:
                d.edge_attr = data_corr.edge_attr + a * (data.edge_attr - data_corr.edge_attr)
            g = _output_grads(model, d, modules, out_corr, loss)
            grads = g if grads is None else {n: [u + v for u, v in zip(grads[n], g[n])] for n in g}
        grads = {n: [u / steps for u in lst] for n, lst in grads.items()}
    scores = {}
    for n, m in modules.items():
        S = 0
        for z, zc, g in zip(clean_in[n], corr_in[n], grads[n]):
            S = S + (zc - z).T @ g
        scores[n] = (S * m.weight.detach().T).detach()
    return scores


def compute_eap_scores(model, data, data_corr, loss, modules):
    '''Textbook EAP, signed, `{module name: [in_features, out_features]}`.'''
    return _textbook(model, data, data_corr, loss, modules, None)


def compute_eap_ig_scores(model, data, data_corr, loss, modules, steps=20):
    '''Textbook EAP-IG (alpha = k/m, k = 1..m), signed.'''
    return _textbook(model, data, data_corr, loss, modules, steps)


class BFComputationGraph(ComputationGraph):
    def calculate_scores(self, clean_data, corrupted_data, loss, which='EAP', key=None, abs_mode='after', norm='nodes',
                         **kwargs):
        '''
        Score every computation edge and store it as edge attribute `key` (default `which`).
        Rows of the [in, out] score matrices map to predecessors exactly as in MINAR's
        `ComputationGraph.calculate_scores` (extra inputs / residual edges included).
        abs_mode (textbook scores only): 'after' (default) takes |.| once, after summing the signed
        per-graph scores; 'per_sample' sums |score| over graphs. Library scores always use 'after'.
        norm: 'nodes' (default) sum over graphs / total nodes; 'graphs' mean over graphs of score / graph nodes
        (MINAR before commit 72d21b1; see the module docstring).
        '''
        if abs_mode not in ('after', 'per_sample'):
            raise ValueError(f'unknown abs_mode {abs_mode}')
        if norm not in ('nodes', 'graphs'):
            raise ValueError(f'unknown norm {norm}')
        key = key or which
        f = (lambda v: v.abs()) if abs_mode == 'per_sample' else (lambda v: v)  # noqa: E731
        lib = which.endswith('-lib')
        base = which[:-4] if lib else which
        modules = self.modules
        total, total_nodes, n_graphs = None, 0, 0
        for data, data_corr in zip(clean_data, corrupted_data):
            if lib:
                fn = {'weight_grad': lib_weight_grad, 'EAP': lib_eap, 'EAP-IG': lib_eap_ig}[base]
                s = fn(self.model, data, data_corr, loss, **kwargs)
                s = {n: v for n, v in s.items() if n in modules}
            elif base == 'weight_grad':
                s = {n: f(v) for n, v in lib_weight_grad(self.model, data, data_corr, loss).items() if n in modules}
            elif base == 'EAP':
                s = {n: f(v) for n, v in compute_eap_scores(self.model, data, data_corr, loss, modules).items()}
            elif base == 'EAP-IG':
                s = {n: f(v) for n, v in compute_eap_ig_scores(self.model, data, data_corr, loss, modules,
                                                                    **kwargs).items()}
            else:
                raise ValueError(which)
            if norm == 'graphs':
                s = {n: v / data.num_nodes for n, v in s.items()}
            total = s if total is None else {n: total[n] + s[n] for n in total}
            total_nodes += data.num_nodes
            n_graphs += 1
        denom = total_nodes if norm == 'nodes' else n_graphs
        avg = {n: (v / denom).detach().cpu() for n, v in total.items()}
        self._set_edge_scores(avg, key)
        return avg

    def _set_edge_scores(self, avg_scores, key):
        '''Verbatim mapping from MINAR's ComputationGraph.calculate_scores.'''
        for name, score in avg_scores.items():
            for j in range(score.shape[1]):
                v = name + f'.{j}'
                for i, u in enumerate(self.predecessors(v)):
                    if i < score.shape[0]:
                        self[u][v][key] = float(score[i, j].abs())
                    else:
                        m = re.match(r'.*?([0-9]+)$', u)
                        ind = 0 if m is None else int(m.group(1))
                        self[u][v][key] = float(score[ind, j].abs())
                for w in self.successors(v):
                    if self[v][w].get('addition', False):
                        self[v][w][key] = 0.0
        for e in self.edges:
            if key not in self.edges[e]:
                self.edges[e][key] = 0.0
