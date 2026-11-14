'''
Corrupted-activation patching of computation edges (alternative to zero-weight ablation).

For every module m in `G.modules` with weight W, circuit mask M (1 = circuit edge; same layout as
`incremental_circuits.masked`) and processor step t, the module output is replaced by

    mode='circuit':  x_t (W*M)^T     + x'_t (W*(1-M))^T + b
    mode='ablate':   x_t (W*(1-M))^T + x'_t (W*M)^T     + b

where x_t is the module input in the current (patched) run and x'_t is the module input recorded on
the matching corrupted batch in the unmodified model. Edges kept from the current run are computed
from the patched activations; the others carry their corrupted-run message w_ji * x'_i. This is the
intervention that EAP / EAP-IG estimate to first order. With x' = 0 it reduces to `masked`.

Only the processor is patched: with every edge patched the processor reproduces the corrupted run's
hidden state exactly, but the outputs are not the corrupted model's, because the decoder (never
masked, as with zero ablation) also reads the clean encoder embedding. verify_patching.py checks this.
'''
from contextlib import contextmanager

import torch
import torch.nn.functional as F


@torch.no_grad()
def record_corrupted_inputs(model, G, batches_corr):
    '''
    Per corrupted batch, {module name: [input at step 0, step 1, ...]} from the unmodified model.
    Every module of `G.modules` must be called exactly once per processor step.
    '''
    recorded = []
    for data in batches_corr:
        store = {name: [] for name in G.modules}
        handles = [module.register_forward_hook(
            lambda mod, inp, out, name=name: store[name].append(inp[0].detach().clone()))
            for name, module in G.modules.items()]
        try:
            model(data)
        finally:
            for h in handles:
                h.remove()
        steps = int(data.length.max().item())
        for name, xs in store.items():
            assert len(xs) == steps, f'{name}: {len(xs)} calls for {steps} processor steps'
        recorded.append(store)
    return recorded


@contextmanager
def patched(G, masks, mode, corr_inputs, device):
    '''
    Temporarily patch every module of `G.modules` (see module docstring) for one batch.

    Args:
        G: computation graph (its `modules` are patched)
        masks: {module name: [out, in] mask}, 1 = circuit edge
        mode: 'circuit' (keep circuit edges, patch the rest) or 'ablate' (patch circuit edges)
        corr_inputs: {module name: [x'_0, x'_1, ...]} for this batch (from `record_corrupted_inputs`)
    '''
    assert mode in ('circuit', 'ablate')
    handles = []
    try:
        for name, module in G.modules.items():
            m = masks[name].to(device=device, dtype=module.weight.dtype)
            keep = m if mode == 'circuit' else 1 - m
            W = module.weight.detach()
            W_keep, W_patch = W * keep, W * (1 - keep)
            xs = corr_inputs[name]
            step = [0]

            def hook(mod, inp, out, W_keep=W_keep, W_patch=W_patch, xs=xs, step=step, name=name):
                t = step[0]
                assert t < len(xs), f'{name}: more calls than recorded corrupted steps'
                step[0] += 1
                new = F.linear(inp[0], W_keep) + F.linear(xs[t], W_patch)
                if mod.bias is not None:
                    new = new + mod.bias
                return new
            handles.append(module.register_forward_hook(hook))
        yield
    finally:
        for h in handles:
            h.remove()
