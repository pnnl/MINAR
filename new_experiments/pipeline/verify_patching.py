'''
Checks for corrupted-activation patching (MINAR.patching, run_circuits.py --ablation patch).

    python verify_patching.py [--device cpu] [--seed 0]
'''
import argparse

import torch

from common import CORRUPTION_DIRS, build_graph, build_model, eval_batches, fast_metrics, output_types
from MINAR.incremental import EdgeIndex, masked
from MINAR.patching import patched, record_corrupted_inputs
from run_circuits import PatchTaskEvaluator

TASKS = ['bfs', 'articulation_points', 'bridges']  # pointer, mask, edge_mask outputs


def outputs(model, data):
    out, _, hidden = model(data)
    return {**{k: v.detach().clone() for k, v in out.items()}, 'hidden': hidden.detach().clone()}


def max_diff(a, b):
    '''Max abs difference relative to the largest |value| of b (outputs reach ~1e2; float32 noise ~1e-7).'''
    return max((a[k] - b[k]).abs().max().item() / max(b[k].abs().max().item(), 1.0) for k in a)


def check(name, diff, tol=1e-5):
    status = 'ok' if diff < tol else 'FAIL'
    print(f'  {status:4s} {name}: max rel diff {diff:.2e}')
    if diff >= tol:
        raise SystemExit(f'{name} failed')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    device = torch.device(args.device)
    model = build_model(args.seed, device)
    G = build_graph(model)
    edge_index = EdgeIndex(G)
    ones = {k: torch.ones_like(v) for k, v in edge_index.empty_masks().items()}
    zeros = edge_index.empty_masks()
    gen = torch.Generator().manual_seed(0)
    rand = {k: (torch.rand(v.shape, generator=gen) < 0.5).float() for k, v in zeros.items()}

    for task in TASKS:
        for corruption in ['zero', 'random']:
            print(f'{task} / {corruption}')
            data = eval_batches(task, device)[0]
            data_corr = eval_batches(task, device, directory=CORRUPTION_DIRS[corruption])[0]
            corr = record_corrupted_inputs(model, G, [data_corr], expected_calls=lambda d: int(d.length.max()))[0]
            clean_out, corr_out = outputs(model, data), outputs(model, data_corr)
            print(f'    (clean vs corrupted model differ by {max_diff(clean_out, corr_out):.2e})')

            # Fully patched, the processor reproduces the corrupted run's hidden state; the outputs still differ
            # because the decoder (never masked) also reads the clean encoder embedding x_in.
            corr_hidden = {'hidden': corr_out['hidden']}
            for masks, mode, target, label in [(ones, 'circuit', clean_out, 'all-ones circuit = clean model'),
                                               (ones, 'ablate', corr_hidden, 'all-ones ablate = corrupted hidden'),
                                               (zeros, 'circuit', corr_hidden, 'empty circuit = corrupted hidden'),
                                               (zeros, 'ablate', clean_out, 'empty ablate = clean model')]:
                with patched(G, masks, mode, corr, device):
                    got = outputs(model, data)
                check(label, max_diff({k: got[k] for k in target}, target))

            corr_zero = {k: [torch.zeros_like(x) for x in xs] for k, xs in corr.items()}
            for mode in ['circuit', 'ablate']:
                with patched(G, rand, mode, corr_zero, device):
                    a = outputs(model, data)
                with masked(G, rand, mode, device):
                    b = outputs(model, data)
                check(f"x'=0 patching = zero ablation ({mode}, random mask)", max_diff(a, b), tol=1e-4)

            # a second forward under the same context must fail (step counter exhausted), proving one call/step
            try:
                with patched(G, rand, 'circuit', corr, device):
                    model(data)
                    model(data)
                raise SystemExit('step counter did not catch a second forward pass')
            except AssertionError:
                print('  ok   hook calls = processor steps (second pass rejected)')

    print('PatchTaskEvaluator (bfs, zero)')
    ev = PatchTaskEvaluator(model, G, 'bfs', device, 'zero')
    _, agree_full = ev.evaluate(ones, 'circuit')
    check('full circuit agreement = 1', abs(1 - agree_full))
    by_hand = 0.0
    for d, cmp, corr in zip(ev.batches, ev.compares, ev.corr_inputs):
        with patched(G, zeros, 'circuit', corr, device):
            by_hand += fast_metrics(d.outputs[0], model(d)[0], cmp, output_types['bfs'])
    by_hand /= len(ev.batches)
    _, agree_empty = ev.evaluate(zeros, 'circuit')
    check(f'empty circuit agreement matches per-batch computation ({by_hand:.3f})', abs(agree_empty - by_hand))
    print('all patching checks passed')


if __name__ == '__main__':
    main()
