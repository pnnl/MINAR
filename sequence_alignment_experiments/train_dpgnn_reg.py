'''
Train a DPGNN with an elastic-net (L1 + L2) weight penalty.

Port of ../watermelon/train_models.py (_run_training_loop / _train_dpgnn) with:
  loss = MSE_per_node(out, H_task) + reg * [ l1_ratio * sum|W| + (1 - l1_ratio) * sum W^2 ]
where the penalty covers all weight matrices (processor Linear layers + embedding), not biases.
AdamW decoupled weight decay is 0 unless --weight_decay is given (the watermelon recipe uses 0.01).
Fixes watermelon's shallow-copy checkpoint bug: best_model.pt is the lowest-val-loss epoch.

Example:
    python train_dpgnn_reg.py --task lcs --seed 0 --reg 1e-4 --l1_ratio 1.0
'''
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
from model.DPGNN import DPGNN  # noqa: E402

SCORE_IDX = {'sw': 'argmax', 'nw': -1, 'lcs': -1}


def score_index(H, task):
    return int(H.argmax()) if SCORE_IDX[task] == 'argmax' else H.numel() - 1


def weight_params(model):
    return [p for n, p in model.named_parameters() if n.endswith('weight')]


def penalty(model, l1_ratio):
    ws = weight_params(model)
    l1 = sum(w.abs().sum() for w in ws)
    l2 = sum((w ** 2).sum() for w in ws)
    return l1_ratio * l1 + (1 - l1_ratio) * l2


def sparsity(model, tol):
    ws = [p.detach() for n, p in model.processor.named_parameters() if n.endswith('weight')]
    return float(sum((w.abs() < tol).sum() for w in ws) / sum(w.numel() for w in ws))


@torch.no_grad()
def evaluate(model, dataset, task):
    model.eval()
    se, n, correct, score_err = 0.0, 0, 0, []
    for d in dataset:
        H = d[f'H_{task}']
        y = model(d).flatten()
        se += float(((y - H) ** 2).sum())
        n += H.numel()
        correct += int(((y - H).abs() < 0.5).sum())
        i = score_index(H, task)
        score_err.append(float((y[i] - H[i]).abs()))
    return {'mse': se / n, 'cell_acc': correct / n, 'score_err': float(np.mean(score_err))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['sw', 'nw', 'lcs'], default='lcs')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--reg', type=float, default=0.0)
    parser.add_argument('--l1_ratio', type=float, default=0.5)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = args.out or os.path.join(HERE, f'checkpoints/{args.task}_reg/lam{args.reg:g}_a{args.l1_ratio:g}/seed_{args.seed}')
    os.makedirs(out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train = torch.load(os.path.join(HERE, 'data/train_alignments.pt'), weights_only=False)
    val = torch.load(os.path.join(HERE, 'data/val_alignments.pt'), weights_only=False)
    model = DPGNN(5, 32, 32, 1, 3, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.MSELoss(reduction='sum')

    history = {'args': vars(args), 'train_mse': [], 'train_penalty': [], 'val': [], 'l1_norm': [],
               'sparsity_1e-3': [], 'sparsity_1e-2': [], 'epoch_time': []}
    best_loss, best_state, best_epoch = float('inf'), None, -1
    for epoch in range(args.epochs):
        t = time.time()
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        se, n, pen_sum = 0.0, 0, 0.0
        for i in order:
            d = train[i]
            H = d[f'H_{args.task}']
            optimizer.zero_grad()
            out_ = model(d).flatten()
            mse = criterion(out_, H) / d.num_nodes
            loss = mse
            if args.reg > 0:
                pen = penalty(model, args.l1_ratio)
                loss = loss + args.reg * pen
                pen_sum += float(pen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            se += float(mse) * d.num_nodes
            n += d.num_nodes
        v = evaluate(model, val, args.task)
        history['train_mse'].append(se / n)
        history['train_penalty'].append(pen_sum / len(order))
        history['val'].append(v)
        history['l1_norm'].append(float(sum(w.detach().abs().sum() for w in weight_params(model))))
        history['sparsity_1e-3'].append(sparsity(model, 1e-3))
        history['sparsity_1e-2'].append(sparsity(model, 1e-2))
        history['epoch_time'].append(time.time() - t)
        if v['mse'] < best_loss:
            best_loss, best_state, best_epoch = v['mse'], copy.deepcopy(model.state_dict()), epoch
        print(f"epoch {epoch} {time.time() - t:.1f}s train_mse={se / n:.4g} val_mse={v['mse']:.4g} "
              f"val_acc={v['cell_acc']:.4f} score_err={v['score_err']:.3f} L1={history['l1_norm'][-1]:.1f} "
              f"sp1e-2={history['sparsity_1e-2'][-1]:.3f}", flush=True)
        torch.save(best_state, os.path.join(out, 'best_model.pt'))
        torch.save(model.state_dict(), os.path.join(out, 'final_model.pt'))
        history['best_epoch'] = best_epoch
        with open(os.path.join(out, 'history.json'), 'w') as f:
            json.dump(history, f, indent=1)
    print(f'done; best epoch {best_epoch} val_mse={best_loss:.4g} -> {out}')


if __name__ == '__main__':
    main()
