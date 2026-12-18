'''
Computation graph and attribution scores for the processor of the Needleman-Wunsch DPGNN (model/DPGNN.py).

The graph is the neuron-level graph of ONE recurrent step of the DPLayer processor (weights are shared across steps,
so a masked edge is removed at every step and scores are summed over steps):

    [h(64), emb(64), edge_attr(3)] -> message_mlp.lins.0 (32) -> message_mlp.lins.1 (32) --max-->
    [h(64), emb(64), aggr(32)]     -> update_mlp.lins.0 (32)  -> update_mlp.lins.1 (64) = outputs

The encoder and decoder are outside the graph (unmasked). Edges into every module node are added in weight-column
order, matching MINAR.EdgeIndex.

Scores are MINAR's (MINAR.EAPScores, loss = MSE between the outputs on corrupted and clean inputs):
    weight_grad : dL/dW
    EAP         : sum_t sum_n (z'_i - z_i) * w_ji * dL/da_j      (z = module input, a = module output, t = step)
    EAP-IG      : as EAP with dL/da_j averaged over x' + k/m (x - x'), k = 1..m
The node features are token ids, which cannot be interpolated, so EAP-IG interpolates the embedding output and
edge_attr instead (`interpolate_fn` below returns an `Embedded` input, which `apply_fn` runs through
`forward_from_embedding`); the graph and the step count are those of the clean input.
'''
import os
import sys
from typing import NamedTuple, override

import networkx as nx
import numpy as np
import torch
from torch import Tensor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, '..'))
from MINAR import ComputationGraph  # noqa: E402

PROC = 'layers.0'
MSG0, MSG1 = f'{PROC}.message_mlp.lins.0', f'{PROC}.message_mlp.lins.1'
UPD0, UPD1 = f'{PROC}.update_mlp.lins.0', f'{PROC}.update_mlp.lins.1'
MODULE_ORDER = [MSG0, MSG1, UPD0, UPD1]


def loss_fn(out_corr, out, data):
    '''MINAR `loss_fn`: MSE between the outputs on the clean and the corrupted input.'''
    return torch.nn.functional.mse_loss(out, out_corr)


class Embedded(NamedTuple):
    '''An input given by its node embedding (and edge features), for `forward_from_embedding`.'''
    emb: Tensor
    data: object
    edge_attr: Tensor


def make_apply_fn(task):
    '''MINAR `apply_fn(model, obj)`: run the DPGNN on a graph, or from an `Embedded` input.'''
    def apply_fn(model, obj):
        if isinstance(obj, Embedded):
            return model.forward_from_embedding(obj.emb, obj.data, task, obj.edge_attr)
        return model(obj, task)
    return apply_fn


def make_interpolate_fn(model, task):
    '''MINAR `interpolate_fn(data, data_corr, alpha)`: the embedding and edge_attr interpolated from the corrupted
    (alpha = 0) to the clean (alpha = 1) input, on the clean graph.'''
    def interpolate_fn(data, data_corr, alpha):
        with torch.no_grad():
            emb, emb_corr = model.embed(data, task), model.embed(data_corr, task)
        return Embedded(emb_corr + alpha * (emb - emb_corr), data,
                        data_corr.edge_attr + alpha * (data.edge_attr - data_corr.edge_attr))
    return interpolate_fn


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

    def score_kwargs(self, task) -> dict:
        '''The MINAR score plug-ins for the DPGNN: `apply_fn`, `loss_fn` and the embedding `interpolate_fn`.'''
        return {'apply_fn': make_apply_fn(task), 'loss_fn': loss_fn,
                'interpolate_fn': make_interpolate_fn(self.dpgnn, task)}

    @override
    def calculate_scores(self, task, clean_data, corrupted_data, which='EAP', key=None, **kwargs) -> dict:
        '''MINAR `ComputationGraph.calculate_scores` on the DPGNN for `task`: sum the scores over the pairs, divide
        by the total number of nodes, and store |sum| on every edge as `key` (default `f'{which}_{task}'`).
        `kwargs` (e.g. `steps`, `abs_mode`) go to MINAR and may override the plug-ins.'''
        return super().calculate_scores(clean_data, corrupted_data, which=which, key=key or f'{which}_{task}',
                                        model=self.dpgnn, **{**self.score_kwargs(task), **kwargs})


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
