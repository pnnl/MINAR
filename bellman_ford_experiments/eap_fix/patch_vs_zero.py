'''
Zero-weight ablation vs corrupted-activation patching of the final Bellman-Ford circuit (seeds 0-4).

Zero ablation (MINAR Circuit.forward / ablate_circuit) multiplies each module's weight by the circuit mask M
(circuit mode) or by 1 - M (ablate mode); biases are kept. Patching (MINAR.patching) instead lets the removed edges
carry their message from a corrupted run of the unmodified model:

    module output = x (W*keep)^T + x' (W*(1-keep))^T + b,   keep = M (circuit) or 1 - M (ablate),

where x is the module input in the current (patched) run and x' the module input recorded on the corrupted batch.
This is the intervention EAP / EAP-IG estimate to first order; with x' = 0 it is zero ablation. The corrupted
batch is the one the scores are computed with: x = 0 and edge weights = 0 (the notebooks' corruption).

The circuit is the final model's K = 10 greedy EAP-IG circuit (run_bf_checks.py part 1; EAP gives the same
circuit on every seed). Loss = multiplicative test loss / reachable nodes. Before evaluating, each seed checks that
  - patching with x' = 0 equals Circuit.forward and Circuit.ablate_circuit,
  - keeping every edge gives the clean model, and patching every edge gives the corrupted model.

    python patch_vs_zero.py [--seeds 0 1 2 3 4]
Writes results/final_circuit_patch_vs_zero.{json,md}. Uses the scores cached in scored/ by run_bf_checks.py.
'''
import argparse
import json
import os

import torch
import torch_geometric as pyg

from run_bf_checks import BF, Setup, ordered_circuit, p, scored_graph
from MINAR import circuit_masks, greedy_order, patched, record_corrupted_inputs

K, METHOD = 10, 'EAP-IG'


class PatchSetup(Setup):
    def __init__(self, device):
        super().__init__(device)
        self.corr_batch = next(iter(pyg.loader.DataLoader(self.corr, batch_size=len(self.corr)))).to(device)

    @torch.no_grad()
    def run(self, model, batch=None):
        b = self.batch if batch is None else batch
        return model(b.x, b.edge_index, edge_attr=b.edge_attr)

    def loss(self, out):
        return self.losses(out, self.n_reach)[0]

    def patched_loss(self, model, G, masks, mode, corr_inputs):
        with patched(G, masks, mode, corr_inputs):
            return self.loss(self.run(model))


def verify(S, model, G, C, masks, corr, zeros):
    '''Patching identities for one model; raises on failure.'''
    def maxdiff(a, b):
        return float((a - b).abs().max())
    with torch.no_grad():
        ref = {'circuit': C.forward(S.batch), 'ablate': C.ablate_circuit(S.batch)}
    for mode, what in [('circuit', 'Circuit.forward'), ('ablate', 'Circuit.ablate_circuit')]:
        with patched(G, masks, mode, zeros):
            d = maxdiff(S.run(model), ref[mode])
        assert d < 1e-4, f"patching with x' = 0 != {what} (max diff {d:.2e})"
    clean_out, corr_out = S.run(model), S.run(model, S.corr_batch)
    with patched(G, {n: torch.ones_like(m) for n, m in masks.items()}, 'circuit', corr):
        d = maxdiff(S.run(model), clean_out)
    assert d < 1e-4, f'keeping every edge != clean model (max diff {d:.2e})'
    with patched(G, {n: torch.zeros_like(m) for n, m in masks.items()}, 'circuit', corr):
        d = maxdiff(S.run(model), corr_out)
    assert d < 1e-3 * max(1., float(corr_out.abs().max())), f'patching every edge != corrupted model (max diff {d:.2e})'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    torch.set_num_threads(4)
    S = PatchSetup(torch.device(args.device))
    rows = []
    for seed in args.seeds:
        model = S.model(torch.load(os.path.join(BF, 'model_progress', 'bellman_ford', f'seed_{seed}', 'model_final.pt'),
                                   map_location=S.device))
        G = scored_graph(S, model, f'final_seed{seed}', [METHOD])
        C = ordered_circuit(model, G, K, greedy_order(G, METHOD))
        masks = circuit_masks(C)
        # x' of every module on the corrupted batch (each module is called once per forward pass)
        corr = record_corrupted_inputs(model, G, [S.corr_batch], expected_calls=lambda d: 1)[0]
        zeros = {n: [torch.zeros_like(x) for x in xs] for n, xs in corr.items()}
        verify(S, model, G, C, masks, corr, zeros)
        r = {'seed': seed, 'edges': C.number_of_edges(), 'model_loss': S.loss(S.run(model)),
             'corrupted_model_loss': S.loss(S.run(model, S.corr_batch))}
        for name, xc in [('zero_ablation', zeros), ('patching', corr)]:
            for mode, kind in [('circuit', 'circuit'), ('ablate', 'ablated')]:
                r[f'{kind}_loss_{name}'] = S.patched_loss(model, G, masks, mode, xc)
        (c, _), (a, _) = S.circuit_losses(C, S.n_reach)
        assert abs(c - r['circuit_loss_zero_ablation']) < 1e-6 and abs(a - r['ablated_loss_zero_ablation']) < 1e-6 * a
        rows.append(r)
        print(f"seed {seed}: identities ok; {r['edges']} edges, model {r['model_loss']:.4f}; circuit "
              f"{r['circuit_loss_zero_ablation']:.4f} / {r['circuit_loss_patching']:.4f}; ablated "
              f"{r['ablated_loss_zero_ablation']:.4f} / {r['ablated_loss_patching']:.4f} (zero ablation / patching); "
              f"corrupted model {r['corrupted_model_loss']:.4f}", flush=True)
    os.makedirs(p('results'), exist_ok=True)
    json.dump(rows, open(p('results', 'final_circuit_patch_vs_zero.json'), 'w'), indent=1)
    L = ['| Seed | Model loss | Circuit loss (zero ablation) | Circuit loss (patching) | Ablated loss (zero ablation) | Ablated loss (patching) |',
         '|---|---|---|---|---|---|']
    L += [f"| {r['seed']} | {r['model_loss']:.4f} | {r['circuit_loss_zero_ablation']:.4f} | {r['circuit_loss_patching']:.4f} | "
          f"{r['ablated_loss_zero_ablation']:.4f} | {r['ablated_loss_patching']:.4f} |" for r in rows]
    open(p('results', 'final_circuit_patch_vs_zero.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
