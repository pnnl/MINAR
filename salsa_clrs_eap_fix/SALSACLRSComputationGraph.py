'''
New version of new_experiments/SALSACLRSComputationGraph.py.

Changes from the original:
    - `compute_eap_scores` and `compute_eap_ig_scores` compute the standard ("textbook")
      edge attribution patching score for the computation edge psi_i -> psi_j with weight w_ji:
          (z_i' - z_i) * w_ji * dL/da_j
      where z_i is the input of the module containing psi_j and a_j is psi_j's
      pre-activation output. The original paired the change in the module *output*
      with the gradient w.r.t. the module *input* and had no weight factor.
    - Scores are summed over all processor steps (the processor weights are shared
      across steps). The original overwrote the score on every step, keeping only the last.
    - EAP-IG interpolates with alpha = k/m for k = 1..m (the original used 0..(m-1)/m,
      i.e. it included the corrupted endpoint and never reached the clean input).
    - The corrupted forward pass runs under `torch.no_grad()`.
    - `calculate_scores` takes the absolute value once, after summing over samples (`abs_mode='after'`,
      the default and the original's convention), or optionally of each sample's score before summing
      (`abs_mode='per_sample'`) for weight_grad, EAP and EAP-IG. The batch score is split exactly into
      per-graph terms, so both modes weight every input-graph node equally.
    - `calculate_scores` zeroes the addition (residual) edges after mapping every module, so the result
      no longer depends on the order of the score dict (it did for per-sample weight_grad, whose dict is
      in backward-hook order).
    - `compute_weight_grad_scores` gained a `per_sample` argument; its default path (the plain batch
      gradient) is the library's weight_grad.
Everything else (loss, SALSACLRSComputationGraph, SALSACLRSCircuit) is copied verbatim.
'''
from operator import truth
import inspect
import os
import re
import gc
from typing import Optional, override
import torch
import torch_geometric as pyg
import networkx as nx

import sys

import torch_scatter
HERE = os.path.dirname(os.path.abspath(__file__))
NEW_EXPERIMENTS = os.path.join(HERE, '..', 'new_experiments')
sys.path.insert(0, HERE)
sys.path.append(os.path.join(HERE, '..'))
sys.path.append(NEW_EXPERIMENTS)
sys.path.append(os.path.join(NEW_EXPERIMENTS, 'SALSA-CLRS'))
from ComputationGraph import Circuit, ComputationGraph
from MINAR.EAPScores import _ensure_requires_grad
from MINAR.utils import _place_hook
from EncodeProcessDecode import EncodeProcessDecode

from salsaclrs import specs
from salsaclrs.data import SALSACLRSDataLoader
from baselines.core.utils import stack_hidden

lambda_hidden = 0.1 # Use the same hidden loss coefficient as during training

def _apply_salsa_clrs_model(model, data, **kwargs):
    out, hints, hidden = model(data, **kwargs)
    return out, hints, hidden

def _apply_salsa_clrs_loss(out_corr, out_clean, data, clrsloss, **kwargs):
    out_corr_, hint_corr, hidden_corr = out_corr
    out_clean_, hint_clean, hidden_clean = out_clean
    data_compare = data.clone()
    for output in data.outputs:
        data_compare[output] = out_corr_[output]
        type_ = specs.SPECS[data.task][output][2]
        if type_ == "mask":
            data_compare[output] = data_compare[output].sigmoid()
        elif type_ == "mask_one":
            data_compare[output] = torch_scatter.scatter_softmax(data_compare[output], data.batch, dim=0)
        elif type_ == "pointer":
            data_compare[output] = torch_scatter.scatter_softmax(data_compare[output], data.edge_index[0], dim=0)
        else:
            raise NotImplementedError
    # Hints are not used in eval mode
    out_loss, _, _ = clrsloss(data_compare, out_clean_, hint_clean, hidden_clean)
    hidden_loss = torch.nn.functional.mse_loss(hidden_corr, hidden_clean)
    total_loss = out_loss + lambda_hidden * hidden_loss
    return total_loss

def compute_weight_grad_scores(
        model: EncodeProcessDecode,
        data: pyg.data.Data,
        data_corr: pyg.data.Data,
        loss: torch.nn.modules.loss._Loss,
        per_sample: bool=False) -> dict[str,torch.Tensor]:
    r'''
    Compute score for a computation edge :math:`(\psi_i, \psi_j)` with weight
    :math:`w_{ij}` by
    .. math::
        \frac{\partial}{\partial w_{ij}} L(x_{\text{clean}}, x_{\text{corrupted}}).

    Args:
        model (EncodeProcessDecode): EncodeProcessDecode module to compute scores for.
        data (torch_geometric.data.Data): clean input Data object.
        data_corr (torch_geometric.data.Data): corrupted input Data object.
        loss (torch.nn.modules.loss._Loss): loss function to compute scores with.
        per_sample (bool, optional): If `True`, split the gradient of the batch loss into per-graph terms
            :math:`\sum_t \sum_{n \in b} x_n^\top g_n` over both forward passes (so the terms sum to the batch
            gradient and nodes are weighted as in the batch loss) and return :math:`\sum_b |\cdot|`.
            (Default: `False`)

    Returns:
        Dictionary of edge names and score values.
    '''
    scores = {}
    if per_sample:
        per_graph = {}
        def _get_terms(name):
            def _forward_hook(module, input, output):
                x = input[0].detach()
                index = _graph_index(data, x.shape[0])
                def _grad_hook(grad):
                    per_graph[name] = per_graph.get(name, 0) + _per_graph_outer(x, grad.detach(), index,
                                                                                 data.num_graphs)
                output.register_hook(_grad_hook)
            return _forward_hook
        handles = [module.register_forward_hook(_get_terms(name))
                   for name, module in _weighted_modules(model).items()]

    out_corr = _apply_salsa_clrs_model(model, data_corr)
    out_clean = _apply_salsa_clrs_model(model, data)
    L = _apply_salsa_clrs_loss(out_corr, out_clean, data, loss)
    L.backward()

    if per_sample:
        for h in handles:
            h.remove()
        for name, terms in per_graph.items():
            weight_grad = model.processor.get_submodule(name).weight.grad.T
            # float32: the batch gradient sums thousands of node x step terms in a different order, so the
            # absolute error scales with the largest gradient (worst seen: 1.4e-5 of it, BFS with 8 graphs)
            assert torch.allclose(terms.sum(0), weight_grad, rtol=1e-3, atol=1e-4 * float(weight_grad.abs().max())), \
                f'{name}: per-graph gradient terms do not sum to the batch gradient'
            scores[name] = terms.abs().sum(0).detach().cpu()
        model.zero_grad(set_to_none=True)
        L.grad = None
        return scores

    for name, module in model.processor.named_modules():
        if _place_hook(module, hook_str='register_full_backward_hook') and hasattr(module, 'weight'):
            scores[name] = module.weight.grad.detach().clone().cpu().T # / data.num_nodes
            
    # clean up gpu memory
    model.zero_grad(set_to_none=True)
    L.grad = None
    return scores

def _weighted_modules(model: EncodeProcessDecode) -> dict[str, torch.nn.Module]:
    '''
    Processor modules that are nodes of the computation graph (leaf modules with a weight matrix).
    '''
    return {name : module for name, module in model.processor.named_modules()
            if _place_hook(module) and hasattr(module, 'weight')}

def _record_inputs(modules: dict, store: dict) -> list:
    '''
    Register forward hooks that append each call's module input (one call per processor step).
    '''
    def _get_inputs(name):
        def _input_hook(module, input, output):
            store.setdefault(name, []).append(input[0].detach().clone())
        return _input_hook
    return [module.register_forward_hook(_get_inputs(name)) for name, module in modules.items()]

def _record_output_gradients(modules: dict, store: dict) -> list:
    '''
    Register backward hooks that store the gradient w.r.t. each call's module output.
    Backward hooks fire in reverse step order, so gradients are inserted at the front.
    '''
    def _get_gradients(name):
        def _gradient_hook(module, grad_input, grad_output):
            store.setdefault(name, []).insert(0, grad_output[0].detach().clone())
        return _gradient_hook
    return [module.register_full_backward_hook(_get_gradients(name)) for name, module in modules.items()]

def _graph_index(data: pyg.data.Data, n_rows: int) -> torch.Tensor:
    '''
    Graph id of each row of a processor module input (rows are the nodes or the edges of the batch).
    '''
    if n_rows == data.num_nodes and n_rows != data.num_edges:
        return data.batch
    if n_rows == data.num_edges and n_rows != data.num_nodes:
        return data.batch[data.edge_index[0]]
    raise ValueError(f'cannot assign {n_rows} rows to graphs ({data.num_nodes} nodes, {data.num_edges} edges)')

def _per_graph_outer(x: torch.Tensor, g: torch.Tensor, index: torch.Tensor, num_graphs: int) -> torch.Tensor:
    r'''
    Per-graph :math:`\sum_{n \in b} x_n^\top g_n`, shape `[num_graphs, in_features, out_features]`.
    '''
    index = index.to(x.device)
    order = torch.argsort(index, stable=True)  # rows grouped by graph (to_dense_batch needs a sorted index)
    x_dense, _ = pyg.utils.to_dense_batch(x[order], index[order], batch_size=num_graphs)  # zero-padded
    g_dense, _ = pyg.utils.to_dense_batch(g[order], index[order], batch_size=num_graphs)
    return x_dense.transpose(1, 2) @ g_dense

def compute_eap_scores(model: EncodeProcessDecode,
                       data: pyg.data.Data,
                       data_corr: pyg.data.Data,
                       loss: torch.nn.modules.loss._Loss,
                       per_sample: bool=False) -> dict[str,torch.Tensor]:
    r'''
    Compute edge attribution patching (EAP) score for a computation edge
    :math:`(\psi_i, \psi_j)` with weight :math:`w_{ji}`.

    The EAP score is given by
    ..math::
        \operatorname{EAP}_{(i,j)}(x,x') = \sum_t \sum_n (z_{n,i}'^{(t)}-z_{n,i}^{(t)}) w_{ji}
            \partials{a_{n,j}^{(t)}} L(\Psi(x),\Psi(x'))

    where :math:`x` is the clean data, :math:`x'` is the corrupted data,
    :math:`z_i` and :math:`z_i'` are the activations of neuron :math:`\psi_i`
    (the inputs of the module containing :math:`\psi_j`) on :math:`x` and :math:`x'`,
    :math:`a_j` is the (pre-activation) output of :math:`\psi_j`, :math:`n` ranges over
    nodes/edges in the batch and :math:`t` over processor steps (the processor weights are
    shared across steps). This is the first-order estimate of the change in loss from patching
    the message :math:`w_{ji} z_i` along the edge at every step.

    Args:
        model (EncodeProcessDecode): EncodeProcessDecode module to compute scores for.
        data (torch_geometric.data.Data): clean input Data object.
        data_corr (torch_geometric.data.Data): corrupted input Data object.
        loss (torch.nn.modules.loss._Loss): loss function to compute scores with.
        per_sample (bool, optional): If `True`, return :math:`\sum_b |\operatorname{EAP}_{(i,j)}^{(b)}|`,
            the sum over the graphs `b` of the batch of the absolute per-graph score (sums over steps and
            the graph's nodes/edges), instead of the signed batch score. (Default: `False`)

    Returns:
        Dictionary of module names and score matrices of shape `[in_features, out_features]`.
    '''
    data.apply_(_ensure_requires_grad)
    modules = _weighted_modules(model)
    inputs = {}
    corr_inputs = {}
    gradients = {}

    # get corrupted inputs
    with torch.no_grad():
        corr_handles = _record_inputs(modules, corr_inputs)
        out_corr = _apply_salsa_clrs_model(model, data_corr)
        for h in corr_handles:
            h.remove()

    # get clean inputs and output gradients
    handles = _record_inputs(modules, inputs) + _record_output_gradients(modules, gradients)
    out_clean = _apply_salsa_clrs_model(model, data)
    L = _apply_salsa_clrs_loss(out_corr, out_clean, data, loss)
    L.backward()
    for h in handles:
        h.remove()

    # compute scores, summed over processor steps
    scores = {}
    for name, module in modules.items():
        assert len(inputs[name]) == len(corr_inputs[name]) == len(gradients[name]), \
            f'{name}: clean and corrupted runs have different numbers of processor steps'
        if per_sample:
            index = _graph_index(data, inputs[name][0].shape[0])
            per_graph = 0
            for clean_in, corr_in, grad in zip(inputs[name], corr_inputs[name], gradients[name]):
                per_graph = per_graph + _per_graph_outer(corr_in - clean_in, grad, index, data.num_graphs)
            scores[name] = (per_graph * module.weight.detach().T).abs().sum(0).detach().cpu()
            continue
        score_matrix = 0
        for clean_in, corr_in, grad in zip(inputs[name], corr_inputs[name], gradients[name]):
            score_matrix = score_matrix + (corr_in - clean_in).T @ grad
        scores[name] = (score_matrix * module.weight.detach().T).detach().cpu() # / data.num_nodes

    # clean up gpu memory
    model.zero_grad(set_to_none=True)
    L.grad = None

    return scores

def compute_eap_ig_scores(model: EncodeProcessDecode,
                          data: pyg.data.Data,
                          data_corr: pyg.data.Data,
                          loss: torch.nn.modules.loss._Loss,
                          steps: int=5,
                          per_sample: bool=False) -> dict[str,torch.Tensor]:
    r'''
    Compute edge attribution patching with integrated gradients (EAP-IG) score
    for a computation edge :math:`(\psi_i, \psi_j)` with weight :math:`w_{ji}`.

    The EAP-IG score is given by
    ..math::
        \operatorname{EAP-IG}_{(i,j)}(x,x')
            = \sum_t \sum_n (z_{n,i}'^{(t)}-z_{n,i}^{(t)}) w_{ji} \frac{1}{m}\sum_{k=1}^m \partials{a_{n,j}^{(t)}}
                L\left(\Psi\left(x'+\frac{k}{m}(x-x')\right),\Psi(x')\right).

    where :math:`m` is the number of steps, :math:`x` is the clean data,
    :math:`x'` is the corrupted data, and the remaining notation is as in
    `compute_eap_scores`. The inputs (`data.inputs`, `edge_weight` and `edge_attr`)
    are interpolated from the corrupted to the clean data.

    Args:
        model (EncodeProcessDecode): EncodeProcessDecode module to compute scores for.
        data (torch_geometric.data.Data): clean input Data object.
        data_corr (torch_geometric.data.Data): corrupted input Data object.
        loss (torch.nn.modules.loss._Loss): loss function to compute scores with.
        steps (int, optional): How many steps to use for IG computation. Using
            `1` is equivalent to EAP. (Default: 5)
        per_sample (bool, optional): If `True`, sum the absolute per-graph scores over the batch
            (see `compute_eap_scores`). (Default: `False`)

    Returns:
        Dictionary of module names and score matrices of shape `[in_features, out_features]`.
    '''
    data_steps = []
    for step in range(1, steps + 1):
        tmp_data = data_corr.clone()
        for input in data.inputs:
            tmp_data[input] += (step / steps) * (data[input] - data_corr[input])
        if data.edge_weight is not None:
            tmp_data.edge_weight += (step / steps) * (data.edge_weight - data_corr.edge_weight)
        if data.edge_attr is not None:
            tmp_data.edge_attr += (step / steps) * (data.edge_attr - data_corr.edge_attr)
        data_steps.append(tmp_data)

    modules = _weighted_modules(model)
    inputs = {}
    corr_inputs = {}

    with torch.no_grad():
        # get corrupted inputs
        corr_handles = _record_inputs(modules, corr_inputs)
        out_corr = _apply_salsa_clrs_model(model, data_corr)
        for h in corr_handles:
            h.remove()

        # get clean inputs
        clean_handles = _record_inputs(modules, inputs)
        _apply_salsa_clrs_model(model, data)
        for h in clean_handles:
            h.remove()

    # get output gradients along the interpolation path
    grad_sums = {}
    for step in range(steps):
        gradients = {}
        backward_handles = _record_output_gradients(modules, gradients)
        data_steps[step].apply_(_ensure_requires_grad)
        out_step = _apply_salsa_clrs_model(model, data_steps[step])
        L = _apply_salsa_clrs_loss(out_corr, out_step, data, loss)
        L.backward()
        for h in backward_handles:
            h.remove()
        for name, grad_list in gradients.items():
            if name not in grad_sums:
                grad_sums[name] = grad_list
            else:
                grad_sums[name] = [a + b for a, b in zip(grad_sums[name], grad_list)]
        del out_step
        gc.collect()

    # compute scores, summed over processor steps
    scores = {}
    for name, module in modules.items():
        assert len(inputs[name]) == len(corr_inputs[name]) == len(grad_sums[name]), \
            f'{name}: clean and corrupted runs have different numbers of processor steps'
        if per_sample:
            index = _graph_index(data, inputs[name][0].shape[0])
            per_graph = 0
            for clean_in, corr_in, grad in zip(inputs[name], corr_inputs[name], grad_sums[name]):
                per_graph = per_graph + _per_graph_outer(corr_in - clean_in, grad / steps, index, data.num_graphs)
            scores[name] = (per_graph * module.weight.detach().T).abs().sum(0).detach().cpu()
            continue
        score_matrix = 0
        for clean_in, corr_in, grad in zip(inputs[name], corr_inputs[name], grad_sums[name]):
            score_matrix = score_matrix + (corr_in - clean_in).T @ (grad / steps)
        scores[name] = (score_matrix * module.weight.detach().T).detach().cpu() # / data.num_nodes

    # clean up gradients
    model.zero_grad(set_to_none=True)
    L.grad = None

    return scores

class SALSACLRSComputationGraph(ComputationGraph):
    def __init__(self, model, special_modules=None):

        self.EncodeProcessDecode = model
        super().__init__(model.processor, special_modules=special_modules)

    @override
    def calculate_scores(self,
                        algorithm,
                        clean_data,
                        corrupted_data,
                        loss,
                        which='EAP',
                        batch_size=32,
                        abs_mode='after',
                        **kwargs):
        '''
        Calculate edge attribution scores for a SALSACLRS EncodeProcessDecode model. 

        Args:
            clean_data (torch_geometric.data.Data): clean input data
            corrupted_data (torch_geometric.data.Data): corrupted input data
            loss (Callable): loss function to compute difference between clean and corrupted outputs
            which (str, optional): score method to use. Currently supported methods:
                `"weight_grad"`: Compute the gradient of the (clean) output with respect to the individual edge weight
                `"EAP"`: Edge Attribution Patching from Syed et al. "Attribution Patching Outperforms Automated Circuit Discovery."
                    (https://arxiv.org/abs/2310.10348)
                `"EAP-IG"`: Edge Attribution Patching with Integrated Gradients from Hanna et al.
                    "Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms."
                    (https://arxiv.org/abs/2403.17806)
                (default: `"EAP"`)
            abs_mode (str, optional): `"after"` (default): absolute value of the score summed over samples;
                `"per_sample"`: sum over samples of the absolute per-sample score. For per_sample, score
                functions with a `per_sample` argument split each batch by graph; others are run one graph
                per batch. Both modes divide by the total number of nodes. The two give similar circuits
                (edge-score Spearman ~0.97-0.98), and `"after"` is 1.5-3x faster; see README.md.
            **kwargs (optional): Additional keyword arguments for score calculation
        '''
        
        if which == 'weight_grad':
            score_function = compute_weight_grad_scores
        elif which == 'EAP':
            score_function = compute_eap_scores
        elif which == 'EAP-IG':
            score_function = compute_eap_ig_scores
        else:
            raise NotImplementedError()
        if abs_mode not in ('after', 'per_sample'):
            raise ValueError(f'unknown abs_mode {abs_mode}')
        split_batches = abs_mode == 'per_sample' and 'per_sample' in inspect.signature(score_function).parameters
        if split_batches:
            kwargs['per_sample'] = True
        elif abs_mode == 'per_sample':
            batch_size = 1
        all_scores = []
        avg_scores = {}
        total_nodes = 0

        clean_loader = SALSACLRSDataLoader(clean_data, batch_size=batch_size, shuffle=False, num_workers=1)
        corrupted_loader = SALSACLRSDataLoader(corrupted_data, batch_size=batch_size, shuffle=False, num_workers=1)
        for data, data_corr in zip(clean_loader, corrupted_loader):
            data.task = algorithm
            data_corr.task = algorithm
            if hasattr(data, 'weights'):
                data.edge_attr = data.weights.unsqueeze(1)
                data_corr.edge_attr = data_corr.weights.unsqueeze(1)
            else:
                data.edge_attr = torch.zeros((data.num_edges, 1), device=self.EncodeProcessDecode.device)
                data_corr.edge_attr = torch.zeros((data_corr.num_edges, 1), device=self.EncodeProcessDecode.device)
            scores = score_function(self.EncodeProcessDecode, data, data_corr, loss, **kwargs)
            if abs_mode == 'per_sample' and not split_batches:
                scores = {key: score.abs() for key, score in scores.items()}
            all_scores.append(scores)
            total_nodes += data.num_nodes
        for key in all_scores[0].keys():
            # avg_scores[key] = torch.mean(torch.stack([score_dict[key] for score_dict in all_scores]), 0)
            avg_scores[key] = torch.sum(torch.stack([score_dict[key] for score_dict in all_scores]), 0) / total_nodes
        for key, score in avg_scores.items():
            for j in range(score.shape[1]):
                v = key + f'.{j}'
                for i, u in enumerate(self.predecessors(v)):
                    if i < score.shape[0]:
                        nx.set_edge_attributes(self, {(u,v) : {f'{which}_{algorithm}' : float(score[i,j].abs())}})
                    else:
                        m = re.match(r'.*?([0-9]+)$', u)
                        if m is None:
                            ind = 0
                        else:
                            ind = int(m.group(1))
                        nx.set_edge_attributes(self, {(u,v) : {f'{which}_{algorithm}' : float(score[ind,j].abs())}})
        # Addition (residual) edges out of a scored node get 0. This runs after all modules are mapped: done
        # per module, as before, an addition edge into a module mapped later was overwritten again, so the
        # result depended on the order of `avg_scores` (backward-hook order for per-sample weight_grad).
        for key, score in avg_scores.items():
            for j in range(score.shape[1]):
                v = key + f'.{j}'
                for w in self.successors(v):
                    if self[v][w].get('addition', False):
                        nx.set_edge_attributes(self, {(v,w) : {f'{which}_{algorithm}' : 0.0}})
        for edge in self.edges:
            if f'{which}_{algorithm}' not in self.edges[edge]:
                nx.set_edge_attributes(self, {edge : {f'{which}_{algorithm}' : 0.0}})

class SALSACLRSCircuit(Circuit):

    def __init__(self,
                 model: torch.nn.Module,
                 G: Optional[ComputationGraph]=None,
                 K: int=10,
                 threshold: Optional[float]=None,
                 key: str='EAP',
                 as_view:bool=True,
                 use_abs:bool=True,
                 include_all_outputs:bool=False,
                 circuit_algorithm:str='greedy',
                 prune: Optional[bool]=True) -> None:
        
        self.EncodeProcessDecode = model
        super().__init__(model.processor, G, K, threshold, key, as_view, use_abs, include_all_outputs, circuit_algorithm, prune)
    
    @override
    def forward(self, data, **kwargs):
        self.EncodeProcessDecode.eval()
        self._apply_masks(default_one=False, invert=False)
        out, hints, hidden = _apply_salsa_clrs_model(self.EncodeProcessDecode, data, **kwargs)
        self._clear_masks()
        return out, hints, hidden

    @override
    def ablate_circuit(self,
                    data: pyg.data.Data,
                    **kwargs) -> torch.Tensor:
        self.EncodeProcessDecode.eval()
        self._apply_masks(default_one=True, invert=True)
        out, hints, hidden = _apply_salsa_clrs_model(self.EncodeProcessDecode, data, **kwargs)
        self._clear_masks()
        return out, hints, hidden