'''
Corrupted-activation patching of computation edges (alternative to zero-weight ablation).

For every module m in `G.modules` with weight W, circuit mask M (1 = circuit edge; the layout of
`Circuit.edge_masks` / `incremental.EdgeIndex`) and call t of the module in one forward pass, the module
output is replaced by

    mode='circuit':  x_t (W*M)^T     + x'_t (W*(1-M))^T + b
    mode='ablate':   x_t (W*(1-M))^T + x'_t (W*M)^T     + b

where x_t is the module input in the current (patched) run and x'_t is the module input recorded at the
same call on the matching corrupted input in the unmodified model (`record_corrupted_inputs`). Edges kept
from the current run are computed from the patched activations; the others carry their corrupted-run
message w_ji * x'_i. This is the intervention that EAP / EAP-IG estimate to first order. With x' = 0 it
reduces to zero ablation (`Circuit.forward` / `Circuit.ablate_circuit` / `incremental.masked`).

Only the modules of `G.modules` are patched: parts of the model outside the graph (e.g. an encoder or
decoder) still see the current run's values.
'''
from contextlib import contextmanager
from typing import Callable, Iterable, Optional

import torch
import torch.nn.functional as F

from .utils import _apply_model


@torch.no_grad()
def record_corrupted_inputs(model: torch.nn.Module,
                            G,
                            batches_corr: Iterable,
                            apply_fn: Optional[Callable] = None,
                            expected_calls: Optional[Callable] = None) -> list[dict[str, list[torch.Tensor]]]:
    '''
    Per corrupted input, `{module name: [input at call 0, call 1, ...]}` of every module of `G.modules`
    in the unmodified model.

    Args:
        model (torch.nn.Module): model to run (it must contain the modules of `G.modules`)
        G: computation graph
        batches_corr (Iterable): corrupted inputs (graphs or batches)
        apply_fn (Callable, optional): `apply_fn(model, data)` (default: `utils._apply_model`, which
            calls `model(data)` for non-PyG-style models)
        expected_calls (Callable, optional): `expected_calls(data) -> int`, the number of calls every module
            of `G.modules` must make on `data` (e.g. SALSA-CLRS: `lambda d: int(d.length.max())` processor
            steps); a different count raises `AssertionError`. (Default: no check)
    '''
    apply_fn = _apply_model if apply_fn is None else apply_fn
    recorded = []
    for data in batches_corr:
        store = {name: [] for name in G.modules}
        handles = [module.register_forward_hook(
            lambda mod, inp, out, name=name: store[name].append(inp[0].detach().clone()))
            for name, module in G.modules.items()]
        try:
            apply_fn(model, data)
        finally:
            for h in handles:
                h.remove()
        if expected_calls is not None:
            n = int(expected_calls(data))
            for name, xs in store.items():
                assert len(xs) == n, f'{name}: {len(xs)} calls recorded, {n} expected'
        recorded.append(store)
    return recorded


@contextmanager
def patched(G, masks: dict, mode: str, corr_inputs: dict, device=None, check_calls: bool = True):
    '''
    Temporarily patch every module of `G.modules` that has a mask (see the module docstring) for one input.
    Each module's hook counts its calls; a call beyond the recorded ones raises `AssertionError`. With
    `check_calls=True` (default), leaving the context normally also asserts that every patched module that
    was called at all used every recorded call (fewer calls mean the patched and the corrupted runs differ,
    e.g. a clean / corrupted batch pair with different numbers of steps).

    Args:
        G: computation graph (its `modules` are patched)
        masks (dict): `{module name: [out, in] mask}`, 1 = circuit edge
        mode (str): 'circuit' (keep circuit edges, patch the rest) or 'ablate' (patch circuit edges)
        corr_inputs (dict): `{module name: [x'_0, x'_1, ...]}` for this input (from `record_corrupted_inputs`)
        device (optional): device of the masks (default: each weight's device)
        check_calls (bool, optional): check on exit that no recorded call was left unused (default: `True`)
    '''
    assert mode in ('circuit', 'ablate')
    handles, counters = [], {}
    try:
        for name, mask in masks.items():
            module = G.modules[name]
            m = mask.to(device=device if device is not None else module.weight.device, dtype=module.weight.dtype)
            keep = m if mode == 'circuit' else 1 - m
            W = module.weight.detach()
            W_keep, W_patch = W * keep, W * (1 - keep)
            xs = corr_inputs[name]
            step = [0]
            counters[name] = (step, len(xs))

            def hook(mod, inp, out, W_keep=W_keep, W_patch=W_patch, xs=xs, step=step, name=name):
                t = step[0]
                assert t < len(xs), f'{name}: more calls than recorded corrupted calls'
                step[0] += 1
                new = F.linear(inp[0], W_keep) + F.linear(xs[t], W_patch)
                if mod.bias is not None:
                    new = new + mod.bias
                return new
            handles.append(module.register_forward_hook(hook))
        yield
        if check_calls:
            for name, (step, n) in counters.items():
                assert step[0] in (0, n), f'{name}: {step[0]} calls used of {n} recorded corrupted calls'
    finally:
        for h in handles:
            h.remove()


def circuit_masks(C) -> dict[str, torch.Tensor]:
    '''
    `{module name: mask}` of a `Circuit` (1 = circuit edge): exactly the mask `Circuit.forward` multiplies
    the weights by; `Circuit.ablate_circuit` multiplies them by `1 - mask`. So
    `patched(C.G, circuit_masks(C), 'circuit', zeros)` equals `C.forward` and `'ablate'` equals
    `C.ablate_circuit`.
    '''
    return C.edge_masks()
