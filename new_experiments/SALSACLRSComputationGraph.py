'''
Computation graphs, edge attribution scores and circuits for the SALSA-CLRS `EncodeProcessDecode` model.

The scores, circuits and patching are MINAR's (`MINAR.EAPScores`, `MINAR.ComputationGraph`,
`MINAR.incremental`, `MINAR.patching`); this module only plugs the SALSA-CLRS model into them:

    apply_fn        `_apply_salsa_clrs_model`: `model(data) -> (outputs, hints, hidden)`
    loss_fn         `_apply_salsa_clrs_loss`: CLRS output loss of the clean run against the corrupted run's
                    (normalized) outputs, plus `lambda_hidden` times the MSE between the processor hidden
                    states (the coefficient used in training)
    interpolate_fn  `interpolate_salsa_clrs`: EAP-IG interpolates the node / edge inputs named in
                    `data.inputs` and `edge_weight` / `edge_attr`

Only the GINE processor (`model.processor`) is a computation graph; its modules are called once per
processor step, and the scores sum over steps, nodes / edges and the graphs of a batch.

    weight_grad   dL/dw_ji (both forward passes are differentiated)
    EAP           sum_t sum_n (z'_i - z_i) w_ji dL/da_j            (z: module input, a: module output)
    EAP-IG        as EAP, with dL/da_j averaged over the inputs x' + k/m (x - x'), k = 1..m

`SALSACLRSComputationGraph.calculate_scores` stores |score| as the edge attribute `f'{which}_{algorithm}'`,
divided by the total number of nodes. `abs_mode='after'` (default) takes |.| once, after summing over all
graphs; `abs_mode='per_sample'` sums |per-graph score| over the graphs (each batch is split by graph).
Addition (residual) edges get score 0 and are connectors in circuits (see `MINAR.ComputationGraph`).
`SALSACLRSCircuit` is MINAR's `Circuit` on the processor, run through the full model.
'''
import functools
import os
import sys
from typing import Iterable, Optional

import torch
import torch_geometric as pyg
import torch_scatter

HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.join(HERE, '..'), os.path.join(HERE, 'SALSA-CLRS'), HERE):
    if _path not in sys.path:
        sys.path.append(_path)

from MINAR.ComputationGraph import Circuit, ComputationGraph  # noqa: E402
from MINAR.EAPScores import (compute_eap_ig_scores as _eap_ig, compute_eap_scores as _eap,  # noqa: E402
                             compute_weight_grad_scores as _weight_grad, interpolate_data, weighted_modules)
from EncodeProcessDecode import EncodeProcessDecode  # noqa: E402,F401

from salsaclrs import specs  # noqa: E402
from salsaclrs.data import SALSACLRSDataLoader  # noqa: E402

lambda_hidden = 0.1  # Use the same hidden loss coefficient as during training
SPECIAL_MODULES = ['convs.0.lin', 'convs.1.lin']  # edge_attr projections, added via `add_module`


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


def _salsa_clrs_loss_fn(out_corr, out, data, clrsloss):
    '''MINAR `loss_fn(out_corr, out, data)` (picklable via functools.partial).'''
    return _apply_salsa_clrs_loss(out_corr, out, data, clrsloss)


def interpolate_salsa_clrs(data: pyg.data.Data, data_corr: pyg.data.Data, alpha: float) -> pyg.data.Data:
    '''EAP-IG input `x' + alpha (x - x')` for the inputs in `data.inputs`, `edge_weight` and `edge_attr`.'''
    return interpolate_data(data, data_corr, alpha, keys=tuple(data.inputs) + ('edge_weight', 'edge_attr'))


def prepare_salsa_clrs_batch(data: pyg.data.Data, task: str, device=None) -> pyg.data.Data:
    '''
    Set `data.task` and `data.edge_attr` (the edge weights as `[E, 1]`, zeros for unweighted tasks), as the
    model expects; move to `device` if given.
    '''
    if device is not None:
        data = data.to(device)
    data.task = task
    if hasattr(data, 'weights'):
        data.edge_attr = data.weights.unsqueeze(1)
    else:
        data.edge_attr = torch.zeros((data.num_edges, 1), device=data.edge_index.device if device is None else device)
    return data


def salsa_clrs_score_kwargs(model: EncodeProcessDecode, loss) -> dict:
    '''Keyword arguments that plug the SALSA-CLRS model into the MINAR score functions.'''
    return {'modules': weighted_modules(model.processor), 'apply_fn': _apply_salsa_clrs_model,
            'loss_fn': functools.partial(_salsa_clrs_loss_fn, clrsloss=loss),
            'interpolate_fn': interpolate_salsa_clrs}


def compute_weight_grad_scores(model: EncodeProcessDecode, data, data_corr, loss, per_sample: bool = False,
                               **kwargs) -> dict[str, torch.Tensor]:
    '''`MINAR.EAPScores.compute_weight_grad_scores` on the processor modules of a SALSA-CLRS model.'''
    return _weight_grad(model, data, data_corr, per_sample=per_sample, **{**salsa_clrs_score_kwargs(model, loss),
                                                                          **kwargs})


def compute_eap_scores(model: EncodeProcessDecode, data, data_corr, loss, per_sample: bool = False,
                       **kwargs) -> dict[str, torch.Tensor]:
    '''`MINAR.EAPScores.compute_eap_scores` on the processor modules of a SALSA-CLRS model.'''
    return _eap(model, data, data_corr, per_sample=per_sample, **{**salsa_clrs_score_kwargs(model, loss), **kwargs})


def compute_eap_ig_scores(model: EncodeProcessDecode, data, data_corr, loss, steps: int = 20,
                          per_sample: bool = False, **kwargs) -> dict[str, torch.Tensor]:
    '''`MINAR.EAPScores.compute_eap_ig_scores` on the processor modules of a SALSA-CLRS model.'''
    return _eap_ig(model, data, data_corr, steps=steps, per_sample=per_sample,
                   **{**salsa_clrs_score_kwargs(model, loss), **kwargs})


SCORE_FUNCTIONS = {'weight_grad': compute_weight_grad_scores, 'EAP': compute_eap_scores,
                   'EAP-IG': compute_eap_ig_scores}


class SALSACLRSComputationGraph(ComputationGraph):
    '''
    Computation graph of `model.processor` (a `MINAR.ComputationGraph`) that scores with the full
    `EncodeProcessDecode` model. Build it as

        G = SALSACLRSComputationGraph(model, special_modules=['convs.0.lin', 'convs.1.lin'])
        G.add_module('convs.0.lin', model.processor.convs[0].lin, module_inputs='edge_attr', module_outputs=0, layer=0)
        G.add_module('convs.1.lin', model.processor.convs[1].lin, module_inputs='edge_attr', module_outputs=2, layer=0)
        G.correct_layers()
    '''
    def __init__(self, model, special_modules=None):
        self.EncodeProcessDecode = model
        super().__init__(model.processor, special_modules=special_modules)

    def calculate_scores(self,
                         algorithm: str,
                         clean_data: Iterable,
                         corrupted_data: Iterable,
                         loss,
                         which: str = 'EAP',
                         batch_size: int = 32,
                         abs_mode: str = 'after',
                         **kwargs) -> dict[str, torch.Tensor]:
        '''
        Edge attribution scores of the processor for one task, stored as edge attribute `f'{which}_{algorithm}'`.

        Args:
            algorithm (str): task name (`data.task`; selects the encoder / decoder)
            clean_data (Iterable): clean SALSA-CLRS samples
            corrupted_data (Iterable): matching corrupted samples (same graphs and lengths)
            loss (Callable): the task's `CLRSLoss` (see `_apply_salsa_clrs_loss`)
            which (str, optional): `"weight_grad"`, `"EAP"` (Edge Attribution Patching, Syed et al.,
                https://arxiv.org/abs/2310.10348) or `"EAP-IG"` (EAP with integrated gradients, Hanna et al.,
                https://arxiv.org/abs/2403.17806). (Default: `"EAP"`)
            batch_size (int, optional): samples per batch (default: 32)
            abs_mode (str, optional): `"after"` (default): |score summed over all samples|; `"per_sample"`: sum
                over samples of |per-sample score| (each batch is split by graph). Both divide by the total
                number of nodes.
            **kwargs (optional): passed to the score function (e.g. `steps` for EAP-IG, default 20)

        Returns:
            `{module name: Tensor[in, out]}` (see `MINAR.ComputationGraph.calculate_scores`).
        '''
        device = self.EncodeProcessDecode.device
        clean_loader = SALSACLRSDataLoader(clean_data, batch_size=batch_size, shuffle=False, num_workers=1)
        corrupted_loader = SALSACLRSDataLoader(corrupted_data, batch_size=batch_size, shuffle=False, num_workers=1)
        clean = (prepare_salsa_clrs_batch(d, algorithm, device) for d in clean_loader)
        corrupted = (prepare_salsa_clrs_batch(d, algorithm, device) for d in corrupted_loader)
        score_kwargs = salsa_clrs_score_kwargs(self.EncodeProcessDecode, loss)
        del score_kwargs['modules']  # MINAR scores the graph's modules (`self.modules`)
        return super().calculate_scores(clean, corrupted, which=which, key=f'{which}_{algorithm}',
                                        abs_mode=abs_mode, model=self.EncodeProcessDecode,
                                        **{**score_kwargs, **kwargs})


class SALSACLRSCircuit(Circuit):
    '''
    MINAR `Circuit` of the processor computation graph `G`, evaluated with the full model: `forward` and
    `ablate_circuit` return `(outputs, hints, hidden)`. Arguments as in `MINAR.ComputationGraph.Circuit`
    (addition edges are connectors by default); `include_all_outputs` defaults to `False` here.
    '''
    def __init__(self,
                 model: torch.nn.Module,
                 G: Optional[ComputationGraph] = None,
                 K: int = 10,
                 threshold: Optional[float] = None,
                 key: str = 'EAP',
                 as_view: bool = True,
                 use_abs: bool = True,
                 include_all_outputs: bool = False,
                 circuit_algorithm: str = 'greedy',
                 prune: Optional[bool] = True,
                 connectors: bool = True,
                 order: Optional[list] = None,
                 edges: Optional[Iterable] = None,
                 roots: Optional[Iterable] = None) -> None:
        self.EncodeProcessDecode = model
        super().__init__(model.processor, G, K, threshold, key, as_view, use_abs, include_all_outputs,
                         circuit_algorithm, prune, connectors=connectors, order=order, edges=edges, roots=roots,
                         eval_module=model)

    @property
    def eval_module(self):
        '''
        The full model, put in `eval()` mode by `forward` / `ablate_circuit`: an alias of `self.EncodeProcessDecode`,
        so that detaching it before pickling a circuit (`circuit.EncodeProcessDecode = None`) and reattaching it
        after loading (`circuit.EncodeProcessDecode = model`), as the notebooks do, also detaches / reattaches this.
        '''
        return self.EncodeProcessDecode

    @eval_module.setter
    def eval_module(self, module):
        self.EncodeProcessDecode = module

    def _apply_full_model(self, processor, data, **kwargs):
        return _apply_salsa_clrs_model(self.EncodeProcessDecode, data, **kwargs)

    def forward(self, data, **kwargs):
        return super().forward(data, apply_fn=self._apply_full_model, **kwargs)

    def ablate_circuit(self, data: pyg.data.Data, **kwargs):
        return super().ablate_circuit(data, apply_fn=self._apply_full_model, **kwargs)
