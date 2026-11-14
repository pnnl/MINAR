'''
Best-checkpoint selection for train_separate.py runs, on the TRAINING data only.

Candidates: the checkpoints saved every 100 epochs (model_checkpoints.pt; entry i holds the weights after the
optimizer step of epoch 100 i) and model_final.pt. Each is evaluated on the full training batch with the training
objective of train_separate.py (--loss-norm mean): MSE(SP, masked by reachable_sp) + beta BCE(BFS, pos_weight)
+ eta L1. Among the candidates with training BFS accuracy 1, the one with the lowest objective is kept; if none
reaches 1 (the run never learned BFS) the highest accuracy, then lowest objective, is kept and flagged.

Late-run loss spikes (seed 3 of eta 2e-4, seed 4 of eta 1e-3) leave model_final.pt denser and worse than the
pre-spike state; this picks the pre-spike state without looking at the test set.

    python select_checkpoints.py --run parallel_separate_mean_eta1e-3_wd1.0_lr3e-4 --eta 1e-3 [--beta 25]
Writes model_progress/<run>/seed_<s>/model_best.pt and best.json (choice, training and test metrics).
'''
import argparse
import json
import os
import sys

import torch
import torch_geometric as pyg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'eap_fix'))
from parallel_graph import BF, ParallelSetup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--eta', type=float, required=True)
    ap.add_argument('--beta', type=float, default=25.0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    cpu = torch.device('cpu')
    train = torch.load(os.path.join(BF, 'data', 'separate_training_data.pt'), weights_only=False)
    for d in train:
        d.x = torch.cat([d.x, d.x_bfs], 1)
    b = next(iter(pyg.loader.DataLoader(train, batch_size=len(train))))
    n_bfs = b.reachable_bfs.sum()
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=((b.num_nodes - n_bfs) / n_bfs).float())
    mse = torch.nn.MSELoss()
    S_test = ParallelSetup(cpu, os.path.join(BF, 'data', 'separate_test_data.pt'))

    def evaluate(sd):
        m = ParallelSetup.model(sd, cpu)
        with torch.no_grad():
            out = m(b.x, b.edge_index, edge_attr=b.edge_attr)
            l_mse = float(mse(out[:, 0][b.reachable_sp], b.y[b.reachable_sp]))
            l_bce = float(bce(out[:, 1], b.reachable_bfs.float()))
            l1 = float(sum(p.abs().sum() for p in m.parameters()))
            acc = float(((out[:, 1] > 0) == b.reachable_bfs).float().mean())
        l0 = sum(int((p.abs() > 1e-3).sum()) for p in m.parameters())
        return {'train_mse': l_mse, 'train_bce': l_bce, 'L1': l1, 'L0': l0, 'train_acc': acc,
                'objective': l_mse + args.beta * l_bce + args.eta * l1}, m

    for s in args.seeds:
        d = os.path.join(BF, 'model_progress', args.run, f'seed_{s}')
        cands = [(100 * i, sd) for i, sd in enumerate(torch.load(os.path.join(d, 'model_checkpoints.pt'), map_location=cpu))]
        cands.append(('final', torch.load(os.path.join(d, 'model_final.pt'), map_location=cpu)))
        rows = []
        for ep, sd in cands:
            r, _ = evaluate(sd)
            rows.append({'epoch': ep, **r})
        full = [r for r in rows if r['train_acc'] == 1.0]
        best = min(full, key=lambda r: r['objective']) if full else min(rows, key=lambda r: (-r['train_acc'], r['objective']))
        sd = dict(cands)[best['epoch']]
        model = ParallelSetup.model(sd, cpu)
        with torch.no_grad():
            o = model(S_test.batch.x, S_test.batch.edge_index, edge_attr=S_test.batch.edge_attr)
        sp, acc = S_test.metrics(o)
        fin = rows[-1]
        info = {'run': args.run, 'seed': s, 'eta': args.eta, 'beta': args.beta, 'epoch': best['epoch'],
                'learned_bfs': bool(full), 'n_candidates': len(rows), 'n_full_train_acc': len(full), 'train': best,
                'final_train': fin, 'test_sp': sp, 'test_acc': acc, 'test_acc_disagree': S_test.disagree_acc(o)}
        torch.save(sd, os.path.join(d, 'model_best.pt'))
        json.dump(info, open(os.path.join(d, 'best.json'), 'w'), indent=1)
        print(f"seed {s}: best epoch {best['epoch']}{'' if full else ' (NEVER reached train BFS acc 1)'} | train obj "
              f"{best['objective']:.4f} (final {fin['objective']:.4f}), acc {best['train_acc']:.4f}, L0 {best['L0']} "
              f"(final {fin['L0']}) | test SP {sp:.4f}, BFS acc {acc:.4f}, where masks differ {info['test_acc_disagree']:.4f}",
              flush=True)


if __name__ == '__main__':
    main()
