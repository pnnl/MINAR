'''
Computation graph and attribution scores for the processor of the Needleman-Wunsch DPGNN (model/DPGNN.py), in the
style of salsa_clrs_eap_fix/SALSACLRSComputationGraph.py.

The graph is the neuron-level graph of ONE recurrent step of the DPLayer processor (weights are shared across steps,
so a masked edge is removed at every step and scores are summed over steps):

    [h(64), emb(64), edge_attr(3)] -> message_mlp.lins.0 (32) -> message_mlp.lins.1 (32) --max-->
    [h(64), emb(64), aggr(32)]     -> update_mlp.lins.0 (32)  -> update_mlp.lins.1 (64) = outputs

The encoder and decoder are outside the graph (unmasked). Edges into every module node are added in weight-column
order, matching incremental_circuits.EdgeIndex.

Scores (loss = MSE between the outputs on corrupted and clean inputs):
    weight_grad : dL/dW (as in MINAR)
    EAP         : sum_t sum_n (z'_i - z_i) * w_ji * dL/da_j      (z = module input, a = pre-activation)
    EAP-IG      : as EAP with dL/da_j averaged over x' + k/m (x - x'), k = 1..m, interpolating the embedding
'''
import gc
import os
import sys
from typing import override

import networkx as nx
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.abspath(os.path.join(HERE, '..', 'salsa_clrs_eap_fix')))
sys.path.append(os.path.join(HERE, '..'))
from ComputationGraph import ComputationGraph  # noqa: E402  (salsa_clrs_eap_fix version: heap greedy)
from MINAR.utils import _place_hook  # noqa: E402

PROC = 'layers.0'
MSG0, MSG1 = f'{PROC}.message_mlp.lins.0', f'{PROC}.message_mlp.lins.1'
UPD0, UPD1 = f'{PROC}.update_mlp.lins.0', f'{PROC}.update_mlp.lins.1'
MODULE_ORDER = [MSG0, MSG1, UPD0, UPD1]


def _apply_model(model, data, task):
    return model(data, task)


def _apply_loss(out_corr, out_clean):
    return torch.nn.functional.mse_loss(out_clean, out_corr)


def _weighted_modules(model) -> dict:
    '''Processor modules that are nodes of the computation graph.'''
    return {name: module for name, module in model.processor.named_modules()
            if name in MODULE_ORDER and _place_hook(module) and hasattr(module, 'weight')}


def _record_inputs(modules: dict, store: dict) -> list:
    '''Forward hooks appending each call's module input (one call per processor step).'''
    def _get_inputs(name):
        def _input_hook(module, input, output):
            store.setdefault(name, []).append(input[0].detach().clone())
        return _input_hook
    return [module.register_forward_hook(_get_inputs(name)) for name, module in modules.items()]


def _record_output_gradients(modules: dict, store: dict) -> list:
    '''Backward hooks storing dL/d(module output) per call (inserted at the front: reverse order).'''
    def _get_gradients(name):
        def _gradient_hook(module, grad_input, grad_output):
            store.setdefault(name, []).insert(0, grad_output[0].detach().clone())
        return _gradient_hook
    return [module.register_full_backward_hook(_get_gradients(name)) for name, module in modules.items()]


def compute_weight_grad_scores(model, data, data_corr, task, loss=_apply_loss) -> dict:
    r'''
    Score for a computation edge with weight :math:`w_{ji}`: :math:`\partial L / \partial w_{ji}`
    (the corrupted output is not detached, as in MINAR / the SALSA-CLRS code).
    '''
    modules = _weighted_modules(model)
    model.zero_grad(set_to_none=True)
    L = loss(_apply_model(model, data_corr, task), _apply_model(model, data, task))
    L.backward()
    scores = {name: module.weight.grad.detach().clone().cpu().T for name, module in modules.items()}
    model.zero_grad(set_to_none=True)
    return scores


def compute_eap_scores(model, data, data_corr, task, loss=_apply_loss) -> dict:
    r'''
    Edge attribution patching (textbook) for the edge :math:`\psi_i \to \psi_j` with weight :math:`w_{ji}`:
    ..math::
        \sum_t \sum_n (z_{n,i}'^{(t)} - z_{n,i}^{(t)}) w_{ji} \partials{a_{n,j}^{(t)}} L
    where :math:`z` is the module input, :math:`a` its (pre-activation) output and :math:`t` the processor step.
    Returns `{module name: Tensor[in_features, out_features]}`.
    '''
    modules = _weighted_modules(model)
    inputs, corr_inputs, gradients = {}, {}, {}
    with torch.no_grad():
        handles = _record_inputs(modules, corr_inputs)
        out_corr = _apply_model(model, data_corr, task)
        for h in handles:
            h.remove()
    handles = _record_inputs(modules, inputs) + _record_output_gradients(modules, gradients)
    out_clean = _apply_model(model, data, task)
    L = loss(out_corr, out_clean)
    L.backward()
    for h in handles:
        h.remove()
    scores = {}
    for name, module in modules.items():
        assert len(inputs[name]) == len(corr_inputs[name]) == len(gradients[name])
        score_matrix = 0
        for clean_in, corr_in, grad in zip(inputs[name], corr_inputs[name], gradients[name]):
            score_matrix = score_matrix + (corr_in - clean_in).T @ grad
        scores[name] = (score_matrix * module.weight.detach().T).detach().cpu()
    model.zero_grad(set_to_none=True)
    return scores


def compute_eap_ig_scores(model, data, data_corr, task, loss=_apply_loss, steps=20) -> dict:
    r'''
    EAP-IG (textbook): as `compute_eap_scores` with :math:`\partial L / \partial a_j` averaged over the inputs
    :math:`x' + \frac{k}{m}(x - x')`, :math:`k = 1..m`. Token ids cannot be interpolated, so the embedding (and
    edge_attr) is interpolated; the graph and step count are those of the clean input.
    '''
    modules = _weighted_modules(model)
    inputs, corr_inputs = {}, {}
    with torch.no_grad():
        handles = _record_inputs(modules, corr_inputs)
        out_corr = _apply_model(model, data_corr, task)
        for h in handles:
            h.remove()
        handles = _record_inputs(modules, inputs)
        _apply_model(model, data, task)
        for h in handles:
            h.remove()
        emb_clean, emb_corr = model.embed(data, task), model.embed(data_corr, task)
    grad_sums = {}
    for k in range(1, steps + 1):
        alpha = k / steps
        x_emb = (emb_corr + alpha * (emb_clean - emb_corr)).detach().requires_grad_()
        edge_attr = (data_corr.edge_attr + alpha * (data.edge_attr - data_corr.edge_attr)).detach().requires_grad_()
        gradients = {}
        handles = _record_output_gradients(modules, gradients)
        L = loss(out_corr, model.forward_from_embedding(x_emb, data, task, edge_attr))
        L.backward()
        for h in handles:
            h.remove()
        for name, grad_list in gradients.items():
            grad_sums[name] = grad_list if name not in grad_sums else [a + b for a, b in zip(grad_sums[name], grad_list)]
        gc.collect()
    scores = {}
    for name, module in modules.items():
        assert len(inputs[name]) == len(corr_inputs[name]) == len(grad_sums[name])
        score_matrix = 0
        for clean_in, corr_in, grad in zip(inputs[name], corr_inputs[name], grad_sums[name]):
            score_matrix = score_matrix + (corr_in - clean_in).T @ (grad / steps)
        scores[name] = (score_matrix * module.weight.detach().T).detach().cpu()
    model.zero_grad(set_to_none=True)
    return scores


SCORE_FUNCTIONS = {'weight_grad': compute_weight_grad_scores, 'EAP': compute_eap_scores,
                   'EAP-IG': compute_eap_ig_scores}


class DPGNNComputationGraph(ComputationGraph):
    '''Neuron-level graph of one recurrent step of the DPLayer processor of `model` (a nw_blowup_edits.NWDPGNN).'''
    def __init__(self, model) -> None:
        nx.DiGraph.__init__(self)
        self.dpgnn = model
        self.model = model.processor
        proc = model.processor
        hid = proc.in_channels  # 64 = hidden state size = embedding size
        h = [f'h.{i}' for i in range(hid)]
        emb = [f'emb.{i}' for i in range(hid)]
        ea = [f'edge_attr.{i}' for i in range(proc.get_submodule(MSG0).weight.shape[1] - 2 * hid)]
        self.layers = [h + emb + ea]
        for v in self.layers[0]:
            self.add_node(v, layer=0)
        self.modules = {}

        def nodes_of(name):
            return [f'{name}.{j}' for j in range(proc.get_submodule(name).weight.shape[0])]

        inputs = {MSG0: h + emb + ea, MSG1: nodes_of(MSG0), UPD0: h + emb + nodes_of(MSG1), UPD1: nodes_of(UPD0)}
        for l, name in enumerate(MODULE_ORDER, start=1):
            module = proc.get_submodule(name)
            W = module.weight.detach().cpu()
            assert W.shape[1] == len(inputs[name]), (name, W.shape, len(inputs[name]))
            outs = nodes_of(name)
            for j, v in enumerate(outs):
                self.add_node(v, layer=l)
                for i, u in enumerate(inputs[name]):  # column order
                    self.add_edge(u, v, weight=float(W[j, i]))
            self.layers.append(outs)
            self.modules[name] = module

    @override
    def calculate_scores(self, task, clean_data, corrupted_data, which='EAP', key=None, **kwargs) -> None:
        '''Sum scores over samples, divide by the total number of nodes, and store |sum| on every edge as `key`
        (default `f'{which}_{task}'`).'''
        fn = SCORE_FUNCTIONS[which]
        total, total_nodes = None, 0
        for data, data_corr in zip(clean_data, corrupted_data):
            s = fn(self.dpgnn, data, data_corr, task, **kwargs)
            total = s if total is None else {n: total[n] + s[n] for n in total}
            total_nodes += data.num_nodes
        key = key or f'{which}_{task}'
        self.raw_scores = getattr(self, 'raw_scores', {})
        self.raw_scores[key] = {n: S / total_nodes for n, S in total.items()}
        for name, S in self.raw_scores[key].items():
            for j in range(S.shape[1]):
                v = f'{name}.{j}'
                for i, u in enumerate(self.predecessors(v)):
                    self[u][v][key] = float(S[i, j].abs())


def score_index(H, task):
    '''The score cell: the last cell for NW (and LCS), the argmax of H for SW.'''
    return int(H.argmax()) if task == 'sw' else H.numel() - 1


def split_metrics(outputs, batches, task, reference=None):
    '''
    Cell accuracy (|pred - H| < 0.5), MSE and score-cell error vs ground truth; if `reference`
    (full-model outputs) is given, also agreement (|pred - ref| < 0.5) and MSE vs the full model.
    '''
    se, n, correct, score_err, agree, se_ref = 0.0, 0, 0, [], 0, 0.0
    for b, (y, batch) in enumerate(zip(outputs, batches)):
        H = batch[f'H_{task}']
        se += float(((y - H) ** 2).sum())
        n += H.numel()
        correct += int(((y - H).abs() < 0.5).sum())
        for g in range(batch.num_graphs):
            lo, hi = int(batch.ptr[g]), int(batch.ptr[g + 1])
            i = score_index(H[lo:hi], task)
            score_err.append(float((y[lo:hi][i] - H[lo:hi][i]).abs()))
        if reference is not None:
            agree += int(((y - reference[b]).abs() < 0.5).sum())
            se_ref += float(((y - reference[b]) ** 2).sum())
    out = {'acc': correct / n, 'mse': se / n, 'score_err': float(np.mean(score_err))}
    if reference is not None:
        out.update({'agreement': agree / n, 'mse_vs_model': se_ref / n})
    return out
