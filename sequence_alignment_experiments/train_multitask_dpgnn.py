'''
Train one MultiTaskDPGNN on LCS, Smith-Waterman and Needleman-Wunsch jointly, with an optional
elastic-net (L1 + L2) weight penalty. Adapted from train_dpgnn_reg.py.

Each optimizer step uses one training pair and all three tasks:
    loss = mean_task MSE_per_node(model(d, task), H_task) + reg * [l1_ratio * sum|W| + (1 - l1_ratio) * sum W^2]
By default the penalty covers all weight matrices (encoders, shared processor, decoders), not biases;
--reg_bias extends it to every parameter (biases too). Configs trained with --reg_bias get a '_wb' suffix.
best_model.pt = epoch with the lowest mean (over tasks) validation MSE (deep copy). Runs from scratch also save every
epoch's model and optimizer state to epochs/ (--epoch_ckpts).

    python train_multitask_dpgnn.py --seed 0 --reg 1e-4 --l1_ratio 0.5
    python train_multitask_dpgnn.py --seed 0 --reg 1e-4 --l1_ratio 0.5 --reg_bias --weight_decay 1e-3
    python train_multitask_dpgnn.py ... --epochs 110 --decay_epochs 10 --decay_lr 3e-5   # step decay at the end
    python train_multitask_dpgnn.py ... --init_from <final_model.pt> --lr 3e-5 --epochs 10 --log_test  # continue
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
from model.MultiTaskDPGNN import TASKS, MultiTaskDPGNN  # noqa: E402


def score_index(H, task):
    return int(H.argmax()) if task == 'sw' else H.numel() - 1


def weight_params(model):
    return [p for n, p in model.named_parameters() if n.endswith('weight')]


def penalty(model, l1_ratio, reg_bias=False):
    ws = list(model.parameters()) if reg_bias else weight_params(model)
    return l1_ratio * sum(w.abs().sum() for w in ws) + (1 - l1_ratio) * sum((w ** 2).sum() for w in ws)


def sparsity(model, tol):
    ws = [p.detach() for n, p in model.processor.named_parameters() if n.endswith('weight')]
    return float(sum((w.abs() < tol).sum() for w in ws) / sum(w.numel() for w in ws))


def bias_sparsity(model, tol):
    bs = [p.detach() for n, p in model.processor.named_parameters() if n.endswith('bias')]
    return float(sum((b.abs() < tol).sum() for b in bs) / sum(b.numel() for b in bs))


@torch.no_grad()
def evaluate(model, dataset, tasks=TASKS):
    model.eval()
    out = {}
    for task in tasks:
        se, n, correct, score_err = 0.0, 0, 0, []
        for d in dataset:
            H = d[f'H_{task}']
            y = model(d, task).flatten()
            se += float(((y - H) ** 2).sum())
            n += H.numel()
            correct += int(((y - H).abs() < 0.5).sum())
            i = score_index(H, task)
            score_err.append(float((y[i] - H[i]).abs()))
        out[task] = {'mse': se / n, 'cell_acc': correct / n, 'score_err': float(np.mean(score_err))}
    return out


def config_name(reg, l1_ratio, weight_decay, reg_bias=False):
    '''Checkpoint directory name. lambda = 0 has no penalty, so reg_bias does not change it (AdamW weight
    decay covers every parameter either way).'''
    if reg == 0:
        return f'lam0_wd{weight_decay:g}'
    if not reg_bias:
        return f'lam{reg:g}_a{l1_ratio:g}'
    return f'lam{reg:g}_a{l1_ratio:g}' + (f'_wd{weight_decay:g}' if weight_decay > 0 else '') + '_wb'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--reg', type=float, default=0.0)
    parser.add_argument('--l1_ratio', type=float, default=0.5)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--reg_bias', action='store_true', help='apply the elastic-net penalty to biases too')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--n_train', type=int, default=None, help='subset of training pairs (smoke tests)')
    parser.add_argument('--out', default=None)
    parser.add_argument('--init_from', default=None, help='start from this state dict (e.g. a final_model.pt)')
    parser.add_argument('--log_test', action='store_true', help='also evaluate the first 100 test pairs every epoch')
    parser.add_argument('--decay_epochs', type=int, default=0,
                        help='step decay: train the last N epochs at --decay_lr (default 0: constant lr)')
    parser.add_argument('--decay_lr', type=float, default=3e-5)
    parser.add_argument('--epoch_ckpts', choices=['auto', 'on', 'off'], default='auto',
                        help='save the model (epochs/epoch_XXX.pt) and optimizer (epochs/epoch_XXX_optim.pt) after every '
                             'epoch; auto = on for runs from scratch, off with --init_from')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = args.out or os.path.join(HERE, 'checkpoints', 'multitask',
                                   config_name(args.reg, args.l1_ratio, args.weight_decay, args.reg_bias),
                                   f'seed_{args.seed}')
    os.makedirs(out, exist_ok=True)
    save_epochs = args.epoch_ckpts == 'on' or (args.epoch_ckpts == 'auto' and not args.init_from)
    if save_epochs:
        os.makedirs(os.path.join(out, 'epochs'), exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train = torch.load(os.path.join(HERE, 'data/train_alignments.pt'), weights_only=False)[:args.n_train]
    val = torch.load(os.path.join(HERE, 'data/val_alignments.pt'), weights_only=False)
    model = MultiTaskDPGNN()
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location='cpu'))
    test = torch.load(os.path.join(HERE, 'data/test_alignments.pt'), weights_only=False)[:100] if args.log_test else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.MSELoss(reduction='sum')

    history = {'args': vars(args), 'train_mse': [], 'train_penalty': [], 'val': [], 'l1_norm': [],
               'sparsity_1e-3': [], 'sparsity_1e-2': [], 'bias_sparsity_1e-2': [], 'epoch_time': []}
    best_loss, best_state, best_epoch = float('inf'), None, -1
    for epoch in range(args.epochs):
        t = time.time()
        if args.decay_epochs and epoch == args.epochs - args.decay_epochs:
            for g in optimizer.param_groups:
                g['lr'] = args.decay_lr
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        se = {task: 0.0 for task in TASKS}
        n, pen_sum = 0, 0.0
        for i in order:
            d = train[i]
            optimizer.zero_grad()
            mses = {task: criterion(model(d, task).flatten(), d[f'H_{task}']) / d.num_nodes for task in TASKS}
            loss = sum(mses.values()) / len(TASKS)
            if args.reg > 0:
                pen = penalty(model, args.l1_ratio, args.reg_bias)
                loss = loss + args.reg * pen
                pen_sum += float(pen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            for task in TASKS:
                se[task] += float(mses[task]) * d.num_nodes
            n += d.num_nodes
        v = evaluate(model, val)
        val_loss = float(np.mean([v[task]['mse'] for task in TASKS]))
        history['train_mse'].append({task: se[task] / n for task in TASKS})
        history['train_penalty'].append(pen_sum / len(order))
        history['val'].append(v)
        if test is not None:
            history.setdefault('test', []).append(evaluate(model, test))
        history['l1_norm'].append(float(sum(w.detach().abs().sum() for w in weight_params(model))))
        history['sparsity_1e-3'].append(sparsity(model, 1e-3))
        history['sparsity_1e-2'].append(sparsity(model, 1e-2))
        history['bias_sparsity_1e-2'].append(bias_sparsity(model, 1e-2))
        history['epoch_time'].append(time.time() - t)
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        print(f"epoch {epoch} {time.time() - t:.1f}s " +
              ' '.join(f"{task}: mse={v[task]['mse']:.3g} acc={v[task]['cell_acc']:.4f}" for task in TASKS) +
              f" L1={history['l1_norm'][-1]:.1f} sp1e-2={history['sparsity_1e-2'][-1]:.3f}", flush=True)
        if save_epochs:
            torch.save(model.state_dict(), os.path.join(out, 'epochs', f'epoch_{epoch:03d}.pt'))
            torch.save(optimizer.state_dict(), os.path.join(out, 'epochs', f'epoch_{epoch:03d}_optim.pt'))
        torch.save(best_state, os.path.join(out, 'best_model.pt'))
        torch.save(model.state_dict(), os.path.join(out, 'final_model.pt'))
        history['best_epoch'] = best_epoch
        with open(os.path.join(out, 'history.json'), 'w') as f:
            json.dump(history, f, indent=1)
    print(f'done; best epoch {best_epoch} mean val mse={best_loss:.4g} -> {out}')


if __name__ == '__main__':
    main()
