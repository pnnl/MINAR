'''
MINAR adaptation for the Smith-Waterman DPGNN (copied from ../watermelon/model/DPGNN.py).

The DPGNN applies a single (weight-shared) DPLayer recurrently for
T = len(seq1) + len(seq2) + 1 steps and decodes once at the end:

    x_emb = cat[Emb(tok1), Emb(tok2)]                          (64)
    h_0   = 0                                                   (64)
    for t in 1..T:
        z   = cat[h_{t-1}, x_emb]                               (128)
        m   = message_mlp(cat[z_j, edge_attr])   lins.0: 131->32, ReLU, lins.1: 32->32
        a   = max_j m
        h_t = update_mlp(cat[z, a])              lins.0: 160->32, ReLU, lins.1: 32->64
    y = decoder(h_T)                                            (64->1)

The computation graph is the neuron-level graph of ONE recurrent step. Because
weights are shared across steps, masking an edge removes it at every step, and
attribution scores are summed over steps.

Edges into every module node are added in weight-column order so that
`MINAR.ComputationGraph.Circuit._apply_masks` (which maps predecessors to weight
columns by insertion order) builds correct masks.
'''
import os
import sys
from typing import Callable, Optional, override

import networkx as nx
import torch
import torch_geometric as pyg

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from MINAR.ComputationGraph import Circuit, ComputationGraph  # noqa: E402
from MINAR.utils import _place_hook  # noqa: E402

PROC = 'layers.0'
MSG0, MSG1 = f'{PROC}.message_mlp.lins.0', f'{PROC}.message_mlp.lins.1'
UPD0, UPD1 = f'{PROC}.update_mlp.lins.0', f'{PROC}.update_mlp.lins.1'
DEC = 'decoder'
MODULE_ORDER = [MSG0, MSG1, UPD0, UPD1, DEC]
# Linear modules whose output is followed by a ReLU (PyG MLP, plain_last=True)
RELU_AFTER = {MSG0, UPD0}


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def num_steps(data) -> int:
    seq1 = data.seq1[0] if isinstance(data.seq1, list) else data.seq1
    seq2 = data.seq2[0] if isinstance(data.seq2, list) else data.seq2
    return len(seq1) + len(seq2) + 1


def embed(model, data) -> torch.Tensor:
    x = data.x.long()
    return torch.cat([model.embedding(x[:, 0]), model.embedding(x[:, 1])], dim=-1)


def run_from_embedding(model, x_emb, data, edge_attr=None) -> torch.Tensor:
    '''Reproduces `DPGNN.forward` from a (possibly interpolated) embedding.'''
    edge_attr = data.edge_attr if edge_attr is None else edge_attr
    return model.processor(x_emb, data.edge_index, edge_attr=edge_attr,
                           recurrent_steps=num_steps(data))


def output_loss(out_corr: torch.Tensor, out_clean: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.mse_loss(out_clean, out_corr)


def _hooked_modules(model):
    return {name: m for name, m in model.processor.named_modules()
            if _place_hook(m) and name in MODULE_ORDER}


class _Recorder:
    '''Records per-call (input, output) of each linear module, and per-call
    (grad_input, grad_output) in the backward pass. One call per recurrent step.'''
    def __init__(self, modules, forward=True, backward=False):
        self.inputs = {n: [] for n in modules}
        self.outputs = {n: [] for n in modules}
        self.grad_in = {n: [] for n in modules}
        self.grad_out = {n: [] for n in modules}
        self.handles = []
        for name, m in modules.items():
            if forward:
                self.handles.append(m.register_forward_hook(self._fwd(name)))
            if backward:
                self.handles.append(m.register_full_backward_hook(self._bwd(name)))

    def _fwd(self, name):
        def hook(module, inp, out):
            self.inputs[name].append(inp[0].detach().clone())
            self.outputs[name].append(out.detach().clone())
        return hook

    def _bwd(self, name):
        def hook(module, grad_input, grad_output):
            # backward hooks fire in reverse step order; insert at front
            self.grad_in[name].insert(0, grad_input[0].detach().clone())
            self.grad_out[name].insert(0, grad_output[0].detach().clone())
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def _post(name, z):
    return torch.relu(z) if name in RELU_AFTER else z


# ---------------------------------------------------------------------------
# Scores: each returns {module_name: Tensor[in_features, out_features]}
# ---------------------------------------------------------------------------
def compute_weight_grad_scores(model, data, data_corr, loss=output_loss) -> dict:
    modules = _hooked_modules(model)
    model.zero_grad(set_to_none=True)
    L = loss(model(data_corr), model(data))
    L.backward()
    scores = {n: m.weight.grad.detach().clone().cpu().T for n, m in modules.items()}
    model.zero_grad(set_to_none=True)
    return scores


def compute_eap_scores(model, data, data_corr, loss=output_loss, variant='minar') -> dict:
    r'''
    variant='minar': MINAR's convention (MINAR/EAPScores.py), summed over recurrent steps:
        S[i,j] = sum_t sum_n (post(z'_out) - post(z_out))[n,j] * dL/d(in)[n,i]
    variant='std': standard edge attribution patching for the edge in_i -> out_j:
        S[i,j] = sum_t sum_n (z'_in - z_in)[n,i] * W[j,i] * dL/d(out)[n,j]
    '''
    modules = _hooked_modules(model)
    rec_corr = _Recorder(modules)
    with torch.no_grad():
        out_corr = model(data_corr)
    rec_corr.remove()

    rec = _Recorder(modules, forward=True, backward=True)
    x_emb = embed(model, data)
    out_clean = run_from_embedding(model, x_emb, data)
    L = loss(out_corr, out_clean)
    L.backward()
    rec.remove()

    scores = {}
    for name, m in modules.items():
        S = 0
        for t in range(len(rec.outputs[name])):
            if variant == 'minar':
                d = _post(name, rec_corr.outputs[name][t]) - _post(name, rec.outputs[name][t])
                S = S + (d.T @ rec.grad_in[name][t]).T
            elif variant == 'std':
                d = rec_corr.inputs[name][t] - rec.inputs[name][t]
                S = S + (d.T @ rec.grad_out[name][t]) * m.weight.detach().T
            else:
                raise ValueError(variant)
        scores[name] = S.detach().cpu()
    model.zero_grad(set_to_none=True)
    return scores


def compute_eap_ig_scores(model, data, data_corr, loss=output_loss, steps=20) -> dict:
    r'''
    MINAR-convention EAP-IG. Token ids cannot be interpolated, so we interpolate
    in embedding space (and edge_attr, which is identical for clean/corrupted here):
        S[i,j] = sum_t sum_n (post(z'_out) - post(z_out))[n,j] * (1/m) sum_k dL/d(in)[n,i] |_{x' + k/m (x - x')}
    '''
    modules = _hooked_modules(model)
    with torch.no_grad():
        rec_corr = _Recorder(modules)
        out_corr = model(data_corr)
        rec_corr.remove()
        rec_clean = _Recorder(modules)
        model(data)
        rec_clean.remove()
        emb_clean = embed(model, data)
        emb_corr = embed(model, data_corr)

    grad_sum = None
    for k in range(1, steps + 1):
        alpha = k / steps
        x_emb = (emb_corr + alpha * (emb_clean - emb_corr)).detach().requires_grad_()
        edge_attr = (data_corr.edge_attr + alpha * (data.edge_attr - data_corr.edge_attr)).detach().requires_grad_()
        rec = _Recorder(modules, forward=False, backward=True)
        L = loss(out_corr, run_from_embedding(model, x_emb, data, edge_attr))
        L.backward()
        rec.remove()
        if grad_sum is None:
            grad_sum = rec.grad_in
        else:
            for n in grad_sum:
                grad_sum[n] = [a + b for a, b in zip(grad_sum[n], rec.grad_in[n])]
        model.zero_grad(set_to_none=True)

    scores = {}
    for name in modules:
        S = 0
        for t in range(len(rec_clean.outputs[name])):
            d = _post(name, rec_corr.outputs[name][t]) - _post(name, rec_clean.outputs[name][t])
            S = S + (d.T @ (grad_sum[name][t] / steps)).T
        scores[name] = S.detach().cpu()
    return scores


SCORE_FUNCTIONS = {
    'weight_grad': compute_weight_grad_scores,
    'EAP': compute_eap_scores,
    'EAP-std': lambda *a, **kw: compute_eap_scores(*a, variant='std', **kw),
    'EAP-IG': compute_eap_ig_scores,
}


# ---------------------------------------------------------------------------
# Computation graph and circuit
# ---------------------------------------------------------------------------
class DPGNNComputationGraph(ComputationGraph):
    '''Neuron-level computation graph of one recurrent DPGNN step.'''
    def __init__(self, model) -> None:
        nx.DiGraph.__init__(self)
        self.model = model
        self.DPGNN = model
        proc = model.processor
        hid = proc.in_channels  # 64 (= hidden state size = embedding size)
        h = [f'h.{i}' for i in range(hid)]
        emb = [f'emb.{i}' for i in range(hid)]
        ea = [f'edge_attr.{i}' for i in range(proc.get_submodule(MSG0).weight.shape[1] - 2 * hid)]
        self.layers = [h + emb + ea]
        for v in self.layers[0]:
            self.add_node(v, layer=0)
        self.modules = {}

        def nodes_of(name):
            return [f'{name}.{j}' for j in range(proc.get_submodule(name).weight.shape[0])]

        inputs = {
            MSG0: h + emb + ea,
            MSG1: nodes_of(MSG0),
            UPD0: h + emb + nodes_of(MSG1),
            UPD1: nodes_of(UPD0),
            DEC: nodes_of(UPD1),
        }
        for l, name in enumerate(MODULE_ORDER, start=1):
            module = proc.get_submodule(name)
            W = module.weight.detach().cpu()
            assert W.shape[1] == len(inputs[name]), (name, W.shape, len(inputs[name]))
            outs = nodes_of(name)
            for j, v in enumerate(outs):
                self.add_node(v, layer=l)
                for i, u in enumerate(inputs[name]):  # column order!
                    self.add_edge(u, v, weight=float(W[j, i]))
            self.layers.append(outs)
            self.modules[name] = module

    @override
    def calculate_scores(self, clean_data, corrupted_data, loss: Callable = output_loss,
                         which: str = 'EAP', key: Optional[str] = None, **kwargs) -> None:
        key = which if key is None else key
        fn = SCORE_FUNCTIONS[which]
        total = None
        total_nodes = 0
        for data, data_corr in zip(clean_data, corrupted_data):
            s = fn(self.DPGNN, data, data_corr, loss, **kwargs)
            total = s if total is None else {n: total[n] + s[n] for n in total}
            total_nodes += data.num_nodes
        for name, S in total.items():
            S = S / total_nodes
            for j in range(S.shape[1]):
                v = f'{name}.{j}'
                for i, u in enumerate(self.predecessors(v)):
                    self[u][v][key] = float(S[i, j].abs())
        self.raw_scores = getattr(self, 'raw_scores', {})
        self.raw_scores[key] = {n: S / total_nodes for n, S in total.items()}


class DPGNNCircuit(Circuit):
    def __init__(self, model, G: DPGNNComputationGraph, K: int = 100, threshold=None,
                 key: str = 'EAP', circuit_algorithm: str = 'greedy', prune: bool = True,
                 as_view: bool = True, use_abs: bool = True) -> None:
        super().__init__(model, G, K, threshold, key, as_view, use_abs, False, circuit_algorithm, prune)

    @override
    def _build_circuit_greedy(self, K: int, sorted_edges) -> set:
        '''Heap-based equivalent of `Circuit._build_circuit_greedy` (O(E log E) instead
        of O(K E)): repeatedly add the highest-ranked edge whose head is in the circuit.'''
        import heapq
        rank = {e: r for r, (e, _) in enumerate(sorted_edges)}
        circuit_nodes = set(self.G.layers[-1])
        self.layers[-1] = list(circuit_nodes)
        heap = [(rank[(u, v)], (u, v)) for v in circuit_nodes for u in self.G.predecessors(v) if (u, v) in rank]
        heapq.heapify(heap)
        circuit_edges = set()
        while len(circuit_edges) < K and heap:
            _, (u, v) = heapq.heappop(heap)
            circuit_edges.add((u, v))
            if u not in circuit_nodes:
                circuit_nodes.add(u)
                for w in self.G.predecessors(u):
                    if (w, u) in rank:
                        heapq.heappush(heap, (rank[(w, u)], (w, u)))
                l = self.G.nodes[u]['layer']
                if u not in self.layers[l]:
                    self.layers[l].append(u)
        return circuit_edges

    @override
    def forward(self, data, **kwargs):
        self.model.eval()
        self._apply_masks(default_one=False, invert=False)
        try:
            out = self.model(data)
        finally:
            self._clear_masks()
        return out

    @override
    def ablate_circuit(self, data, **kwargs):
        self.model.eval()
        self._apply_masks(default_one=True, invert=True)
        try:
            out = self.model(data)
        finally:
            self._clear_masks()
        return out


def load_dpgnn(checkpoint_path, device='cpu'):
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from model.DPGNN import DPGNN
    model = DPGNN(5, 32, 32, 1, 3, 1).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model
