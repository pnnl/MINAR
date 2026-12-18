r'''
Edge attribution scores for neuron-level computation graphs.

A computation edge :math:`\psi_i \to \psi_j` of a linear module :math:`a = z W^\top + b` (input
:math:`z`, pre-activation output :math:`a`) carries the message :math:`w_{ji} z_i`. For clean data
:math:`x`, corrupted data :math:`x'` and a loss :math:`L` comparing the outputs on the two:

    weight_grad  :math:`\partial L / \partial w_{ji}` (both forward passes differentiated)
    EAP          :math:`\sum_t \sum_n (z'_{n,i} - z_{n,i})\, w_{ji}\, \partial L / \partial a_{n,j}`
                 (Syed et al., https://arxiv.org/abs/2310.10348)
    EAP-IG       EAP with :math:`\partial L / \partial a_{n,j}` averaged over the inputs
                 :math:`x' + \frac{k}{m}(x - x')`, :math:`k = 1..m`
                 (Hanna et al., https://arxiv.org/abs/2403.17806)

where :math:`n` ranges over the rows of the module input (nodes, edges, ...) and :math:`t` over the calls
of the module in one forward pass (e.g. the steps of a recurrent processor that shares its weights).
EAP is the first-order estimate of the change in loss from patching the message :math:`w_{ji} z_i` with
its corrupted value :math:`w_{ji} z'_i` at every call.

Every score function returns `{module name: Tensor[in_features, out_features]}` on the CPU (entry
`[i, j]` is the score of the edge from input `i` to output `j`, i.e. of `weight[j, i]`).

Pipeline contract (`apply_fn`, `loss_fn`, `interpolate_fn`)
------------------------------------------------------------
    apply_fn(model, obj) -> out
        Runs the model. `obj` is `data`, `data_corr` or whatever `interpolate_fn` returned.
        Default: `utils._apply_model` (PyG-style `model(x, edge_index, ...)`, else `model(data)`).
    loss_fn(out_corr, out, data) -> scalar Tensor
        Compares the corrupted output `out_corr` (constant for EAP / EAP-IG) with the output `out` of the
        run being differentiated. `data` is always the *clean* data (also for interpolated runs), so loss
        functions that need targets / masks / batch vectors can read them from it.
        Default: `loss(out_corr, out)` (`loss(out_corr, out.sigmoid())` with `sigmoid_target=True`).
    interpolate_fn(data, data_corr, alpha) -> obj
        Input of the EAP-IG run at `alpha` (`alpha = k/m`, `k = 1..m`; `alpha = 1` is the clean input).
        The returned object is only ever passed to `apply_fn`, so pipelines that cannot interpolate the
        raw inputs (e.g. token ids) can return any object their `apply_fn` understands, such as an
        interpolated embedding. Default: `interpolate_data` (the attributes named in `data.inputs`, if
        any, and x, edge_attr, edge_weight; raises if a differing attribute cannot be interpolated).
    graph_index_fn(data, n_rows) -> LongTensor[n_rows]
        For `per_sample=True`: the group (graph) id of every row of a module input (rows of every module
        input are flattened to `[-1, in_features]`). Default: `graph_index`. Any grouping works, e.g.
        `lambda data, n: torch.arange(n)` for one group per row (per node / per edge).

Scored modules must be linear, `out = F.linear(input, weight, bias)`, with a 2-D weight and a floating
point input whose last dimension is `in_features` (`weighted_modules` selects `torch.nn.Linear` and
`torch_geometric.nn.Linear` layers); other modules raise a `ValueError`.

Memory: with `per_sample=True` the per-group `[in, out]` terms are accumulated in chunks of groups of at
most `PER_SAMPLE_CHUNK_BYTES` (default 256 MiB), so one group per row is feasible on large inputs.
'''
from contextlib import contextmanager
from typing import Callable, Optional

import torch
from torch import Tensor
import torch_geometric as pyg

from .utils import _place_hook, _apply_model

INTERPOLATED_KEYS = ('x', 'edge_attr', 'edge_weight')
LINEAR_TYPES = (torch.nn.Linear, pyg.nn.Linear)
PER_SAMPLE_CHUNK_BYTES = 256 * 2 ** 20
# weight_grad with per_sample=True checks that the per-group terms sum to the batch gradient `wg` (they are the
# same sum in a different order): |sum_b S_b - wg| <= RTOL |wg| + ATOL max|wg| (the SALSA-CLRS fork's check),
# plus TERMS_ATOL max(sum_b |S_b|) for a custom `graph_index_fn` (fine groupings, e.g. one group per row,
# sum many cancelling terms, so the rounding error scales with their absolute sum).
WEIGHT_GRAD_SUM_RTOL = 1e-3
WEIGHT_GRAD_SUM_ATOL = 1e-4
WEIGHT_GRAD_SUM_TERMS_ATOL = 1e-5


def weighted_modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    '''
    Linear leaf modules of `model` (`torch.nn.Linear` / `torch_geometric.nn.Linear` with a 2-D weight that
    is not `None`), keyed by their name in `model`. Other weighted modules (embeddings, normalisation,
    convolutions, ...) are not edges of a linear computation graph and are left out.
    '''
    return {name: module for name, module in model.named_modules()
            if _place_hook(module) and isinstance(module, LINEAR_TYPES)
            and isinstance(getattr(module, 'weight', None), Tensor) and module.weight.dim() == 2}


def _check_modules(modules: dict) -> None:
    '''Every module to score has a 2-D weight (`F.linear` layout `[out_features, in_features]`).'''
    for name, module in modules.items():
        W = getattr(module, 'weight', None)
        if not isinstance(W, Tensor) or W.dim() != 2:
            shape = None if not isinstance(W, Tensor) else tuple(W.shape)
            raise ValueError(f'{name} ({type(module).__name__}): weight of shape {shape}; only linear modules '
                             'with a 2-D weight can be scored')


def _check_input(name: str, module, z: Tensor) -> None:
    '''A recorded module input is floating point with `in_features` columns.'''
    if not torch.is_floating_point(z):
        raise ValueError(f'{name} ({type(module).__name__}): input of dtype {z.dtype}; only linear modules with a '
                         'floating point input can be scored (embeddings of token ids cannot)')
    if z.shape[-1] != module.weight.shape[1]:
        raise ValueError(f'{name} ({type(module).__name__}): input with {z.shape[-1]} features for a weight of shape '
                         f'{tuple(module.weight.shape)}; the module is not `F.linear(input, weight, bias)`')


def interpolate_data(data: pyg.data.Data,
                     data_corr: pyg.data.Data,
                     alpha: float,
                     keys: Optional[tuple] = None) -> pyg.data.Data:
    r'''
    Default `interpolate_fn`: a clone of `data` in which every attribute of `keys` that differs between
    `data` and `data_corr` is replaced by :math:`x' + \alpha (x - x')`. Other attributes (graph structure,
    targets, ...) are the clean data's.

    Args:
        keys (tuple, optional): attributes to interpolate (default: the names in `data.inputs`, if `data`
            has that attribute (SALSA-CLRS), then `x`, `edge_attr`, `edge_weight`). Keys missing from both
            inputs are skipped.

    Raises:
        ValueError: if a key is present in only one of the inputs, if a key that differs is not a floating
            point tensor (e.g. token ids: interpolate an embedding with a custom `interpolate_fn`), or if no
            key differs while some other attribute does (the corruption is elsewhere, so the interpolated
            inputs would all be clean). A fully identical pair returns a clone of `data` (scores 0).
    '''
    if keys is None:
        keys = tuple(dict.fromkeys(tuple(getattr(data, 'inputs', None) or ()) + INTERPOLATED_KEYS))
    out = data.clone()
    differing = []
    for k in keys:
        clean, corr = getattr(data, k, None), getattr(data_corr, k, None)
        if clean is None and corr is None:
            continue
        if clean is None or corr is None:
            raise ValueError(f'interpolate_data: attribute {k!r} is missing from the '
                             f'{"clean" if clean is None else "corrupted"} data')
        if torch.is_tensor(clean) and torch.is_tensor(corr):
            same = clean.shape == corr.shape and torch.equal(clean, corr)
        else:
            same = clean == corr
        if same:
            continue
        if not (torch.is_tensor(clean) and torch.is_tensor(corr) and torch.is_floating_point(clean)
                and torch.is_floating_point(corr)):
            raise ValueError(f'interpolate_data: attribute {k!r} differs between the clean and the corrupted data but '
                             'is not a floating point tensor; give an `interpolate_fn` (e.g. interpolating an '
                             'embedding) instead')
        setattr(out, k, corr + alpha * (clean - corr))
        differing.append(k)
    if not differing:
        if _same_data(data, data_corr):  # nothing is corrupted: every interpolated input is the clean input
            return out
        raise ValueError(f'interpolate_data: none of {list(keys)} differs between the clean and the corrupted data; '
                         'pass the corrupted attributes as `keys` or give an `interpolate_fn`')
    return out


def _same_value(a, b) -> bool:
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001  (e.g. arrays without a single truth value)
        return False


def _same_data(a, b) -> bool:
    '''Whether two PyG data objects have the same attributes with equal values.'''
    try:
        ka, kb = set(a.keys()), set(b.keys())
    except (AttributeError, TypeError):
        return False
    return ka == kb and all(_same_value(a[k], b[k]) for k in ka)


def graph_index(data, n_rows: int) -> Tensor:
    '''
    Default `graph_index_fn`: graph id of each row of a module input whose rows are the nodes or the
    edges of `data`. Node rows get `data.batch`, edge rows `data.batch[data.edge_index[0]]`. Data without
    a `batch` vector, or with a single graph (`num_graphs`, else `batch.max() + 1`), is one group. Raises `ValueError` if the rows cannot be
    assigned (row count matches neither, or both, of the node and edge counts).
    '''
    batch = getattr(data, 'batch', None)
    if batch is None:
        return torch.zeros(n_rows, dtype=torch.long)
    num_graphs = getattr(data, 'num_graphs', None)  # a plain `Data` with a `batch` vector has no num_graphs
    num_graphs = (int(batch.max()) + 1 if batch.numel() else 1) if num_graphs is None else int(num_graphs)
    if num_graphs == 1:
        return torch.zeros(n_rows, dtype=torch.long)
    if n_rows == data.num_nodes and n_rows != data.num_edges:
        return batch
    if n_rows == data.num_edges and n_rows != data.num_nodes:
        return batch[data.edge_index[0]]
    raise ValueError(f'cannot assign {n_rows} rows to graphs ({data.num_nodes} nodes, {data.num_edges} edges)')


def _abs_group_sums(terms: list, weight: Optional[Tensor] = None,
                    chunk_bytes: Optional[int] = None) -> tuple[Tensor, Tensor]:
    r'''
    For row terms `[(x_t [R_t, in], g_t [R_t, out], index_t [R_t]), ...]` (one per module call `t`; `index_t`
    is the group of each row), the group terms :math:`S_b = \sum_t \sum_{n: \text{index}_t[n] = b}
    x_{t,n}^\top g_{t,n}` (times `weight.T` elementwise, if given). Returns `(sum_b |S_b|, sum_b S_b)`, both
    `[in, out]` on the device of the rows.

    `S_b` sums over all rows of group `b`, whichever call they come from, so the rows of all calls are
    concatenated and sorted by group once. Each chunk of groups is then laid out densely (`[groups, rows, in]`
    and `[groups, rows, out]`) and its `S_b` is a single batched matrix product. When every group of the chunk
    has the same number of rows (e.g. one group per node: one row per call), the sorted rows are reshaped
    without padding; otherwise they are zero-padded (`to_dense_batch`).

    Memory is bounded: a chunk's `[groups, in, out]` accumulator plus its dense rows take at most
    `chunk_bytes` (default `PER_SAMPLE_CHUNK_BYTES`; a single group is always processed, whatever its size).
    '''
    chunk_bytes = PER_SAMPLE_CHUNK_BYTES if chunk_bytes is None else chunk_bytes
    x0, g0 = terms[0][0], terms[0][1]
    device, dtype = x0.device, x0.dtype
    n_in, n_out = x0.shape[1], g0.shape[1]
    w = None if weight is None else weight.detach().T.to(device)
    total = torch.zeros(n_in, n_out, device=device, dtype=dtype)
    signed = torch.zeros(n_in, n_out, device=device, dtype=dtype)
    xs, gs, idxs = [], [], []
    for x, g, index in terms:
        index = index.to(device=device, dtype=torch.long)
        if index.shape[0] != x.shape[0]:
            raise ValueError(f'graph_index_fn returned {index.shape[0]} group ids for {x.shape[0]} rows')
        if x.shape[0]:
            xs.append(x), gs.append(g), idxs.append(index)
    if not xs:
        return total, signed
    index = torch.cat(idxs)
    if bool((index < 0).any()):
        raise ValueError('graph_index_fn returned a negative group id')
    order = torch.argsort(index, stable=True)
    x, g, index = torch.cat(xs)[order], torch.cat(gs)[order], index[order]
    del xs, gs, idxs, order
    counts = torch.bincount(index).cpu()
    num_groups = counts.shape[0]
    ptr = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)]).tolist()

    elt = x0.element_size()
    rows_bound = int(counts.max())
    step = max(1, chunk_bytes // (n_in * n_out * elt + rows_bound * (n_in + n_out) * elt))
    for b0 in range(0, num_groups, step):
        b1 = min(b0 + step, num_groups)
        s, e = ptr[b0], ptr[b1]
        if s == e:
            continue
        c = counts[b0:b1]
        rows = int(c.max())
        if bool((c == rows).all()):  # every group has `rows` rows: the sorted rows are already dense
            x_dense, g_dense = x[s:e].view(b1 - b0, rows, n_in), g[s:e].view(b1 - b0, rows, n_out)
        else:
            local = index[s:e] - b0
            x_dense = pyg.utils.to_dense_batch(x[s:e], local, batch_size=b1 - b0, max_num_nodes=rows)[0]
            g_dense = pyg.utils.to_dense_batch(g[s:e], local, batch_size=b1 - b0, max_num_nodes=rows)[0]
        acc = torch.bmm(x_dense.transpose(1, 2), g_dense)
        del x_dense, g_dense
        if w is not None:
            acc *= w
        total += acc.abs().sum(0)
        signed += acc.sum(0)
        del acc
    return total, signed


def _rows(t: Tensor) -> Tensor:
    '''Flatten all leading dimensions: `[..., features] -> [rows, features]`.'''
    return t.reshape(-1, t.shape[-1])


def _ensure_requires_grad(t):
    '''Set `requires_grad` on a floating point tensor (kept for code that imports it; unused here).'''
    if hasattr(t, 'requires_grad') and torch.is_floating_point(t):
        t.requires_grad_()


def _make_loss_fn(loss: Optional[Callable], loss_fn: Optional[Callable], sigmoid_target: bool) -> Callable:
    if loss_fn is not None:
        return loss_fn
    if loss is None:
        raise ValueError('either `loss` or `loss_fn` must be given')

    def _loss_fn(out_corr, out, data):
        return loss(out_corr, out.sigmoid() if sigmoid_target else out)
    return _loss_fn


@contextmanager
def _weights_require_grad(modules: dict):
    '''Temporarily make every module weight require grad, so that every module output does.'''
    frozen = [m.weight for m in modules.values() if not m.weight.requires_grad]
    try:
        for w in frozen:
            w.requires_grad_(True)
        yield
    finally:
        for w in frozen:
            w.requires_grad_(False)


def _record(modules: dict, inputs: Optional[dict] = None, outputs: Optional[dict] = None) -> list:
    '''
    Forward hooks appending each call's module input (detached copy) to `inputs[name]` and/or its output
    to `outputs[name]`. When recording outputs the hook passes a copy downstream, so in-place operations
    after the module (e.g. an in-place activation) cannot change the recorded output.
    '''
    def hook(name):
        def _h(module, inp, out):
            if inputs is not None:
                inputs.setdefault(name, []).append(inp[0].detach().clone())
            if outputs is not None:
                outputs.setdefault(name, []).append(out)
                return out.clone()
        return _h
    return [m.register_forward_hook(hook(n)) for n, m in modules.items()]


def _check_hooks(modules: dict) -> list:
    '''Forward hooks checking that every call's input is a valid linear-module input (`_check_input`).'''
    return [m.register_forward_hook(lambda mod, inp, out, n=n: _check_input(n, mod, inp[0]))
            for n, m in modules.items()]


def _remove(handles: list) -> None:
    for h in handles:
        h.remove()


def _output_grads(model, obj, data, modules, out_corr, loss_fn, apply_fn) -> dict:
    '''dL/d(module output) for every call of every module on `obj` (zeros for outputs L does not use).'''
    outs = {}
    handles = _record(modules, outputs=outs)
    try:
        with torch.enable_grad(), _weights_require_grad(modules):
            out = apply_fn(model, obj)
            _remove(handles)
            handles = []
            L = loss_fn(out_corr, out, data)
            flat = [(n, o) for n, lst in outs.items() for o in lst]
            diff = [o for _, o in flat if o.requires_grad]
            if flat and not diff:
                raise RuntimeError('no recorded module output requires grad (does apply_fn run under '
                                   'torch.no_grad() or detach the outputs?); EAP / EAP-IG would be all zeros')
            grads = iter(torch.autograd.grad(L, diff, allow_unused=True)) if diff else iter(())
    finally:
        _remove(handles)
    res = {}
    for n, o in flat:
        g = next(grads) if o.requires_grad else None
        res.setdefault(n, []).append(torch.zeros_like(o) if g is None else g.detach())
    return res


def attribution_scores(model: torch.nn.Module,
                       data,
                       data_corr,
                       loss_fn: Callable,
                       modules: dict[str, torch.nn.Module],
                       *,
                       steps: Optional[int] = None,
                       apply_fn: Callable = _apply_model,
                       interpolate_fn: Callable = interpolate_data,
                       per_sample: bool = False,
                       graph_index_fn: Callable = graph_index) -> dict[str, Tensor]:
    r'''
    Edge attribution patching (EAP, `steps=None`) or EAP with integrated gradients (EAP-IG, `steps=m`)
    for every edge of every module in `modules` (see the module docstring for the formulas and the
    `apply_fn` / `loss_fn` / `interpolate_fn` / `graph_index_fn` contract).

    1. The input of every call of every module is recorded on the corrupted and the clean run
       (`torch.no_grad()`); the corrupted output is the constant `out_corr`.
    2. :math:`\partial L / \partial a` for the output :math:`a` of every call is obtained with
       `torch.autograd.grad` at the clean input (EAP), or averaged over the runs on
       `interpolate_fn(data, data_corr, k/m)`, `k = 1..m` (EAP-IG; `steps=1` equals EAP).
    3. score = :math:`\sum_t (z'_t - z_t)^\top g_t \odot W^\top`, summed over the calls `t`.

    Every module must be called equally often in all runs (also in every EAP-IG step). If the clean and
    corrupted runs record identical inputs at every call, all scores are 0 and no gradient run is made. Modules must be linear
    (`out = F.linear(input, weight, bias)`, 2-D weight, floating point input; `ValueError` otherwise);
    rows of their inputs/outputs are flattened to `[-1, features]`. Arguments after `modules` are
    keyword-only.

    Args:
        model: model passed to `apply_fn`.
        data: clean input. data_corr: corrupted input.
        loss_fn: `loss_fn(out_corr, out, data)`.
        modules: `{name: module}` to score (e.g. `ComputationGraph.modules` or `weighted_modules(model)`).
        steps: `None` for EAP, `m >= 1` for EAP-IG.
        per_sample: if `True`, return :math:`\sum_b |\text{score}_b|`, the sum over the groups `b` of
            `graph_index_fn` (graphs by default) of the absolute group score (each group's rows summed
            over calls first; memory-bounded, see `PER_SAMPLE_CHUNK_BYTES`); otherwise the signed score.

    Returns:
        `{name: Tensor[in_features, out_features]}` on the CPU.
    '''
    if steps is not None and steps < 1:
        raise ValueError(f'steps must be None (EAP) or >= 1 (EAP-IG), got {steps}')
    _check_modules(modules)
    clean_in, corr_in = {}, {}
    with torch.no_grad():
        handles = _record(modules, inputs=corr_in)
        try:
            out_corr = apply_fn(model, data_corr)
        finally:
            _remove(handles)
        handles = _record(modules, inputs=clean_in)
        try:
            apply_fn(model, data)
        finally:
            _remove(handles)
    for store in (corr_in, clean_in):
        for name, zs in store.items():
            for z in zs:
                _check_input(name, modules[name], z)
    if all(len(clean_in.get(n, [])) == len(corr_in.get(n, [])) and
           all(z.shape == zc.shape and torch.equal(z, zc) for z, zc in zip(clean_in.get(n, []), corr_in.get(n, [])))
           for n in modules):  # z' = z at every call: every score is exactly 0 (no gradient runs needed)
        return {n: torch.zeros_like(m.weight.detach().T).cpu() for n, m in modules.items()}

    if steps is None:  # EAP: gradient at the clean input
        grads = _output_grads(model, data, data, modules, out_corr, loss_fn, apply_fn)
    else:              # EAP-IG: average over x' + k/m (x - x'), k = 1..m
        grads = None
        for k in range(1, steps + 1):
            obj = interpolate_fn(data, data_corr, k / steps)
            g = _output_grads(model, obj, data, modules, out_corr, loss_fn, apply_fn)
            if grads is not None:
                if set(g) != set(grads) or any(len(g[n]) != len(grads[n]) for n in g):
                    counts = {n: (len(grads.get(n, [])), len(g.get(n, []))) for n in set(g) | set(grads)}
                    raise ValueError(f'EAP-IG step {k}/{steps} calls the modules a different number of times '
                                     f'from step 1 ({{name: (step 1, step {k})}} = {counts}); the runs must call '
                                     'every module equally often')
                grads = {n: [u + v for u, v in zip(grads[n], g[n], strict=True)] for n in g}
            else:
                grads = g
            del obj, g
        grads = {n: [u / steps for u in lst] for n, lst in grads.items()}

    scores = {}
    for name, module in modules.items():
        W = module.weight.detach()
        zs, zcs, gs = clean_in.get(name, []), corr_in.get(name, []), grads.get(name, [])
        if not len(zs) == len(zcs) == len(gs):
            raise ValueError(f'{name}: called {len(zs)} (clean), {len(zcs)} (corrupted) and {len(gs)} (gradient run) '
                             'times; the runs must call every module equally often')
        if not zs:
            scores[name] = torch.zeros_like(W.T).cpu()
            continue
        if per_sample:
            terms = []
            for z, zc, g in zip(zs, zcs, gs):
                dz = _rows(zc - z)
                terms.append((dz, _rows(g), graph_index_fn(data, dz.shape[0])))
            scores[name] = _abs_group_sums(terms, W)[0].cpu()
            del terms
        else:
            S = 0
            for z, zc, g in zip(zs, zcs, gs):
                S = S + _rows(zc - z).T @ _rows(g)
            scores[name] = (S * W.T).detach().cpu()
    return scores


def _defaults(model, modules, apply_fn, graph_index_fn, interpolate_fn=None):
    return (weighted_modules(model) if modules is None else modules,
            _apply_model if apply_fn is None else apply_fn,
            graph_index if graph_index_fn is None else graph_index_fn,
            interpolate_data if interpolate_fn is None else interpolate_fn)


def compute_weight_grad_scores(model: torch.nn.Module,
                               data,
                               data_corr,
                               loss: Optional[Callable] = None,
                               *,
                               modules: Optional[dict] = None,
                               apply_fn: Optional[Callable] = None,
                               loss_fn: Optional[Callable] = None,
                               interpolate_fn: Optional[Callable] = None,
                               sigmoid_target: bool = False,
                               per_sample: bool = False,
                               graph_index_fn: Optional[Callable] = None) -> dict[str, Tensor]:
    r'''
    Score for a computation edge with weight :math:`w_{ji}`:
    :math:`\partial L / \partial w_{ji}` with :math:`L = ` `loss_fn(out_corr, out, data)`. Both forward
    passes are differentiated (the corrupted output is not detached).

    Args:
        model, data, data_corr, loss, apply_fn, loss_fn, sigmoid_target, graph_index_fn: as in
            `compute_eap_scores` (arguments after `loss` are keyword-only). `interpolate_fn` is unused
            (accepted so that every score function takes the same keyword arguments).
        modules: `{name: module}` to score (default `weighted_modules(model)`).
        per_sample: if `True`, split the gradient into per-group terms
            :math:`\sum_t \sum_{n \in b} z_n^\top g_n` over both forward passes (they sum to the batch
            gradient, so rows weigh as in the batch loss; checked) and return :math:`\sum_b |\cdot|`
            (memory-bounded, see `PER_SAMPLE_CHUNK_BYTES`). The check that the terms sum to the batch gradient
            uses `WEIGHT_GRAD_SUM_RTOL` / `WEIGHT_GRAD_SUM_ATOL` (and `WEIGHT_GRAD_SUM_TERMS_ATOL` for a custom
            `graph_index_fn`); a failure raises `AssertionError`.

    Returns:
        `{name: Tensor[in_features, out_features]}` (:math:`dL/dW^\top`) on the CPU.
    '''
    fine_groups = graph_index_fn is not None and graph_index_fn is not graph_index
    modules, apply_fn, graph_index_fn, _ = _defaults(model, modules, apply_fn, graph_index_fn)
    _check_modules(modules)
    loss_fn = _make_loss_fn(loss, loss_fn, sigmoid_target)
    names = list(modules)
    weights = [modules[n].weight for n in names]
    inputs, outputs = {}, {}
    handles = _record(modules, inputs=inputs, outputs=outputs) if per_sample else _check_hooks(modules)
    try:
        with torch.enable_grad(), _weights_require_grad(modules):
            out_corr = apply_fn(model, data_corr)
            out = apply_fn(model, data)
            _remove(handles)
            handles = []
            L = loss_fn(out_corr, out, data)
            flat = [(n, z, o) for n in outputs for z, o in zip(inputs[n], outputs[n])] if per_sample else []
            for n, z, _ in flat:
                _check_input(n, modules[n], z)
            flat = [(n, z, o) for n, z, o in flat if o.requires_grad]
            grads = torch.autograd.grad(L, weights + [o for _, _, o in flat], allow_unused=True)
    finally:
        _remove(handles)
    weight_grads = {n: (torch.zeros_like(w) if g is None else g.detach()).T for n, w, g in zip(names, weights, grads)}
    if not per_sample:
        return {n: g.clone().cpu() for n, g in weight_grads.items()}

    terms = {}
    for (n, z, _), g in zip(flat, grads[len(weights):]):
        if g is None:  # calls whose output L does not use contribute 0
            continue
        z, g = _rows(z), _rows(g)
        terms.setdefault(n, []).append((z, g, graph_index_fn(data, z.shape[0])))
    del flat, grads, inputs, outputs
    scores = {}
    for n in names:
        wg = weight_grads[n]
        if n not in terms:
            scores[n] = torch.zeros_like(wg).cpu()
            continue
        total, signed = _abs_group_sums(terms.pop(n))
        # the batch gradient sums the same row x call terms in a different order: the rounding error scales with
        # the largest gradient entry and, for many cancelling terms (custom groupings), with sum |terms|
        err = (signed - wg).abs()
        tol = WEIGHT_GRAD_SUM_RTOL * wg.abs() + WEIGHT_GRAD_SUM_ATOL * float(wg.abs().max())
        if fine_groups:
            tol = tol + WEIGHT_GRAD_SUM_TERMS_ATOL * float(total.max())
        if not bool((err <= tol).all()):
            raise AssertionError(f'{n}: per-group gradient terms do not sum to the batch gradient (max error '
                                 f'{float(err.max()):.3e}; is the module linear?)')
        scores[n] = total.cpu()
    return scores


def compute_eap_scores(model: torch.nn.Module,
                       data,
                       data_corr,
                       loss: Optional[Callable] = None,
                       *,
                       modules: Optional[dict] = None,
                       apply_fn: Optional[Callable] = None,
                       loss_fn: Optional[Callable] = None,
                       interpolate_fn: Optional[Callable] = None,
                       sigmoid_target: bool = False,
                       per_sample: bool = False,
                       graph_index_fn: Optional[Callable] = None) -> dict[str, Tensor]:
    r'''
    Edge attribution patching (EAP) score of every computation edge :math:`\psi_i \to \psi_j`:

    .. math::
        \operatorname{EAP}_{(i,j)}(x,x') = \sum_t \sum_n (z_{n,i}'^{(t)} - z_{n,i}^{(t)})\, w_{ji}\,
            \frac{\partial}{\partial a_{n,j}^{(t)}} L(\Psi(x'), \Psi(x))

    where :math:`z` is the input and :math:`a` the (pre-activation) output of the module containing
    :math:`\psi_j`, :math:`n` ranges over input rows and :math:`t` over the module's calls.

    Arguments after `loss` are keyword-only (the same for every score function).

    Args:
        model (torch.nn.Module): model to score.
        data: clean input. data_corr: corrupted input.
        loss (Callable, optional): `loss(out_corr, out)`; used to build the default `loss_fn`.
        modules (dict, optional): `{name: module}` to score (default `weighted_modules(model)`); linear
            modules only.
        apply_fn (Callable, optional): `apply_fn(model, obj)` (default `utils._apply_model`).
        loss_fn (Callable, optional): `loss_fn(out_corr, out, data)`; overrides `loss` / `sigmoid_target`.
        interpolate_fn (Callable, optional): unused for EAP (accepted so every score function takes the same
            keyword arguments).
        sigmoid_target (bool, optional): apply `.sigmoid()` to `out` in the default loss (for e.g.
            `BCEWithLogitsLoss`). (Default: `False`)
        per_sample (bool, optional): return :math:`\sum_b |\operatorname{EAP}^{(b)}|` over the groups of
            `graph_index_fn` (the graphs of a batch by default) instead of the signed score.
            (Default: `False`)
        graph_index_fn (Callable, optional): group id of each row (default `graph_index`).

    Returns:
        `{name: Tensor[in_features, out_features]}` on the CPU (signed unless `per_sample`).
    '''
    modules, apply_fn, graph_index_fn, interpolate_fn = _defaults(model, modules, apply_fn, graph_index_fn,
                                                                  interpolate_fn)
    return attribution_scores(model, data, data_corr, _make_loss_fn(loss, loss_fn, sigmoid_target), modules,
                              steps=None, apply_fn=apply_fn, interpolate_fn=interpolate_fn,
                              per_sample=per_sample, graph_index_fn=graph_index_fn)


def compute_eap_ig_scores(model: torch.nn.Module,
                          data,
                          data_corr,
                          loss: Optional[Callable] = None,
                          *,
                          steps: int = 20,
                          modules: Optional[dict] = None,
                          apply_fn: Optional[Callable] = None,
                          loss_fn: Optional[Callable] = None,
                          interpolate_fn: Optional[Callable] = None,
                          sigmoid_target: bool = False,
                          per_sample: bool = False,
                          graph_index_fn: Optional[Callable] = None) -> dict[str, Tensor]:
    r'''
    Edge attribution patching with integrated gradients (EAP-IG):

    .. math::
        \operatorname{EAP-IG}_{(i,j)}(x,x') = \sum_t \sum_n (z_{n,i}'^{(t)} - z_{n,i}^{(t)})\, w_{ji}\,
            \frac{1}{m}\sum_{k=1}^m \frac{\partial}{\partial a_{n,j}^{(t)}}
            L\left(\Psi(x'), \Psi\left(x' + \tfrac{k}{m}(x - x')\right)\right)

    with :math:`m` = `steps` (`steps=1` equals EAP). The interpolated inputs are
    `interpolate_fn(data, data_corr, k/m)` (default `interpolate_data`: `data.inputs` if present, x,
    edge_attr, edge_weight); the activations :math:`z, z'` are those of the clean and corrupted runs.
    Arguments after `loss` are keyword-only; the others are as in `compute_eap_scores`.

    Returns:
        `{name: Tensor[in_features, out_features]}` on the CPU (signed unless `per_sample`).
    '''
    modules, apply_fn, graph_index_fn, interpolate_fn = _defaults(model, modules, apply_fn, graph_index_fn,
                                                                  interpolate_fn)
    return attribution_scores(model, data, data_corr, _make_loss_fn(loss, loss_fn, sigmoid_target), modules,
                              steps=steps, apply_fn=apply_fn, interpolate_fn=interpolate_fn,
                              per_sample=per_sample, graph_index_fn=graph_index_fn)


SCORE_FUNCTIONS = {'weight_grad': compute_weight_grad_scores,
                   'EAP': compute_eap_scores,
                   'EAP-IG': compute_eap_ig_scores}
