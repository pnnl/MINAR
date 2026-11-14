'''
train_gnn_parallel.ipynb as a script, on the separate-source data from make_data.py.

Same model, initialization (torch.manual_seed(seed) before the model), optimizer and hyperparameters as the
notebook, except: the SP MSE is masked by `reachable_sp`, the BFS target and pos_weight use `reachable_bfs` (the
notebook used `reachable` for both), and the L1 weight eta defaults to 3e-4 instead of 1e-3 (see --eta).

    python train_separate.py --seed 0 [--data separate] [--epochs 20000]
Saves ../../model_progress/parallel_{data}/seed_{seed}/ with the notebook's file names.
'''
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch_geometric as pyg

HERE = os.path.dirname(os.path.abspath(__file__))
BF = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, BF)
from model.CustomLosses import MultiplicativeLoss  # noqa: E402
from model.MinAggGNN import MinAggGNN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--data', default='separate')
    ap.add_argument('--epochs', type=int, default=20000)
    # The notebook's eta = 1e-3 pruned the BFS output away on this 3x larger training set (both task losses are
    # divided by node counts, so they shrink relative to the L1 term); 3e-4 restores roughly the original balance.
    ap.add_argument('--eta', type=float, default=3e-4)
    ap.add_argument('--run', default=None, help='model_progress subfolder (default parallel_{data})')
    # The notebook divides the (already mean-reduced) MSE by the number of SP-reachable training nodes and the
    # (already mean-reduced) BCE by the number of training nodes, so both shrink with the dataset while L1 does not.
    # 'mean' drops that second division: plain per-node means.
    ap.add_argument('--loss-norm', choices=['notebook', 'mean'], default='notebook')
    ap.add_argument('--wd', type=float, default=0.01, help='AdamW weight decay (notebook: the AdamW default 0.01)')
    ap.add_argument('--lr', type=float, default=1e-3, help='AdamW learning rate (notebook: 1e-3)')
    ap.add_argument('--beta', type=float, default=25.0, help='weight of the BFS BCE in the joint loss (notebook: 25)')
    ap.add_argument('--resume', action='store_true', help='continue from <run>/seed_<seed>/resume.pt (saved every 1000 epochs)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    seed, epochs, device = args.seed, args.epochs, torch.device(args.device)
    out_dir = os.path.join(BF, 'model_progress', args.run or f'parallel_{args.data}', f'seed_{seed}')
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(seed)
    np.random.default_rng(seed)
    model = MinAggGNN(2, 8, 2, 2, edge_dim=1).to(device)

    train = torch.load(os.path.join(BF, 'data', f'{args.data}_training_data.pt'), weights_only=False)
    test = torch.load(os.path.join(BF, 'data', f'{args.data}_test_data.pt'), weights_only=False)
    for d in train + test:
        d.x = torch.cat([d.x, d.x_bfs], 1)
    batch = next(iter(pyg.loader.DataLoader(train, batch_size=len(train)))).to(device)
    tbatch = next(iter(pyg.loader.DataLoader(test, batch_size=len(test)))).to(device)
    n_sp = batch.reachable_sp.sum()
    n_bfs = batch.reachable_bfs.sum()
    n_sp_test = tbatch.reachable_sp.sum()
    pos_weight = ((batch.num_nodes - n_bfs) / n_bfs).float()
    dis_test = tbatch.reachable_sp != tbatch.reachable_bfs
    print(f'train: {len(train)} graphs, BFS-reachable {float(n_bfs / batch.num_nodes):.4f}, pos_weight {float(pos_weight):.4f}; '
          f'test: BFS-reachable {float(tbatch.reachable_bfs.float().mean()):.4f}, {int(dis_test.sum())} nodes where SP and BFS '
          f'reachability differ', flush=True)

    dst_criterion = torch.nn.MSELoss()
    bfs_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    test_criterion = MultiplicativeLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    eta, alpha, beta, eps = args.eta, 1.0, args.beta, 0.001
    sp_norm, bfs_norm = (n_sp, batch.num_nodes) if args.loss_norm == 'notebook' else (1, 1)
    print(f'eta = {eta}, beta = {beta}, weight decay = {args.wd}, lr = {args.lr}, loss norm = {args.loss_norm}', flush=True)

    hist = {k: torch.zeros(epochs) for k in ['mse_losses', 'train_accs', 'l1_regs', 'test_losses', 'test_accs',
                                              'test_accs_disagree']}
    checkpoints = []
    start = 0
    resume = os.path.join(out_dir, 'resume.pt')
    if args.resume and os.path.exists(resume):
        r = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(r['model'])
        optimizer.load_state_dict(r['optimizer'])
        checkpoints, start = r['checkpoints'], r['epoch'] + 1
        for k, v in r['hist'].items():  # keep the saved history; --epochs may differ from the interrupted run
            hist[k][:min(len(v), epochs)] = v[:epochs]
        print(f'resuming from epoch {start}', flush=True)
    t0 = time.time()
    for epoch in range(start, epochs):
        optimizer.zero_grad()
        model.train()
        out = model(batch.x, batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch)
        mse_loss = dst_criterion(out[:, 0].flatten()[batch.reachable_sp], batch.y[batch.reachable_sp]) / sp_norm
        bce_loss = bfs_criterion(out[:, 1].flatten(), batch.reachable_bfs.float()) / bfs_norm
        l1 = sum(prm.abs().sum() for prm in model.parameters())
        total = alpha * mse_loss + beta * bce_loss + eta * l1
        total.backward()
        optimizer.step()
        train_acc = ((out[:, 1].flatten() > 0) == batch.reachable_bfs).float().mean()

        model.eval()
        with torch.no_grad():
            to = model(tbatch.x, tbatch.edge_index, edge_attr=tbatch.edge_attr, batch=tbatch.batch)
            test_loss = test_criterion(to[:, 0].flatten()[tbatch.reachable_sp], tbatch.y[tbatch.reachable_sp]) / n_sp_test
            correct = (to[:, 1].flatten() > 0) == tbatch.reachable_bfs
        for k, v in [('mse_losses', mse_loss), ('train_accs', train_acc), ('l1_regs', l1), ('test_losses', test_loss),
                     ('test_accs', correct.float().mean()), ('test_accs_disagree', correct[dis_test].float().mean())]:
            hist[k][epoch] = float(v)
        if epoch % 100 == 0:
            checkpoints.append({k: v.cpu() for k, v in model.state_dict().items()})
        if epoch % 1000 == 0 or epoch == epochs - 1:
            l0 = sum(int((prm.abs() > eps).sum()) for prm in model.parameters())
            print(f'seed {seed} epoch {epoch}: train MSE {float(mse_loss):.4f}, BCE {float(beta * bce_loss):.4f} '
                  f'(unweighted {float(bce_loss):.4f}), '
                  f'acc {float(train_acc):.4f}, L1 {float(l1):.2f}, L0 {l0}; test loss {float(test_loss):.4f}, '
                  f'acc {float(hist["test_accs"][epoch]):.4f}, acc where SP/BFS differ {float(hist["test_accs_disagree"][epoch]):.4f} '
                  f'[{time.time() - t0:.0f}s]', flush=True)
            # resume point (full batch, no sampling: resuming from here reproduces the uninterrupted run)
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'hist': hist, 'checkpoints': checkpoints}, os.path.join(out_dir, 'resume.pt'))

    torch.save(model.state_dict(), os.path.join(out_dir, 'model_final.pt'))
    torch.save(checkpoints, os.path.join(out_dir, 'model_checkpoints.pt'))
    for k, v in hist.items():
        torch.save(v, os.path.join(out_dir, f'{k}.pt'))


if __name__ == '__main__':
    main()
