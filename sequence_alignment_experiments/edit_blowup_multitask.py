'''
Constrained fine-tune of located weights to fix the OOD blow-ups (user, 2026-11-11: "Try the constrained fine-tune";
model-editing setting: one trained checkpoint misbehaves out of distribution and should be fixed in place).
Cases and blown pairs as in blowup_circuits_multitask.py (bound = largest |H| of the task on test 0-99).

Per case (config, blown task) and weight set, only the set's processor weights are trained (gradient mask; everything
else frozen). Objective, Adam, --steps steps:
    fit   Huber(pred - H) on the blown scoring pairs (test 0-99), the blown task only
    keep  --keep x sum over tasks of MSE(pred, original model's output) on anchor inputs: 128 training pairs and the
          test 0-99 pairs not blown for that task (minibatches of --n_train / --n_test per step)
The step kept is chosen on the fit side only: fewest blown scoring pairs among steps whose agreement with the original
model on all anchors stays >= 0.99 (all tasks), then the highest anchor agreement. It is then evaluated on data the
fine-tune never saw: val (agreement with the original model, all tasks), the held-out blown pairs (test 100-199) and the
unblown test 100-199 pairs (agreement with the original model and accuracy vs H, all tasks).

Weight sets (edges of the processor computation graph):
    walk      the edges kept by the Weight Grad single-edge walk (blown-pair scores), if any
    wg32      top 32 edges by Weight Grad score on the blown pairs
    eapig32   top 32 edges by EAP-IG score on the blown pairs
    rand32    32 random edges (control)
    upd1      every weight of update_mlp.lins.1 (2048)
    all       every processor weight (12384)
Baselines evaluated the same way: the original model, and zero ablation of the walk edges.

    python edit_blowup_multitask.py --config lam0.0001_a0.5_wb [--sets walk wg32 ...] [--threads 2]
    python edit_blowup_multitask.py --report
'''
import argparse
import json
import math
import os
import random
import time

import torch
from torch_geometric.data import Batch

from blowup_circuits_multitask import CONFIGS, SEED, TASK_NAME, VAL_OK, dec, graph, load_info, paths, short
from diagnose_blowup_multitask import batches, outputs, pair_errors
from MultiTaskComputationGraph import KEEP, split_metrics
from incremental_circuits import EdgeIndex, masked
from run_multitask_circuits import TASKS, p, read_rows

SETS = ['walk', 'wg32', 'eapig32', 'rand32', 'upd1', 'all']
UPD1 = 'layers.0.update_mlp.lins.1'


def out_path(config):
    return p('results', f'multitask_blowup_edit_{dec(config)}_seed{SEED}.jsonl')


def strip(d):
    return d.__class__(**{k: d[k] for k in KEEP})


def edge_sets(config, task, G, E):
    sets = {}
    single = p('results', f'multitask_blowup_single_{dec(config)}_seed{SEED}.jsonl')
    walk = next((r for r in read_rows(single) if r['type'] == 'set' and r['task'] == task and r['ranking'] == 'blown'
                 and r['method'] == 'weight_grad'), None)
    if walk and walk['edges']:
        sets['walk'] = [tuple(e) for e in walk['edges']]
    scored = torch.load(paths(config)['scored'], weights_only=False)
    for name, m in (('wg32', 'weight_grad'), ('eapig32', 'EAP-IG')):
        key = f'{m}_blown_{task}'
        sets[name] = sorted(E.entries, key=lambda e: -scored[e][key])[:32]
    sets['rand32'] = random.Random(0).sample(sorted(E.entries), 32)
    sets['upd1'] = [e for e, (name, _, _) in E.entries.items() if name == UPD1]
    sets['all'] = list(E.entries)
    return sets


def masks_of(E, edges):
    m = E.empty_masks()
    for e in edges:
        name, i, j = E.entries[e]
        m[name][i, j] = 1.0
    return m


class Data:
    '''Fit / anchor / evaluation pairs of one case, with the original model's outputs on the anchors.'''
    def __init__(self, config, task, info, orig):
        test = torch.load(p('data', 'test_alignments.pt'), weights_only=False)[:200]
        val = torch.load(p('data', 'val_alignments.pt'), weights_only=False)[:200]
        train = torch.load(p('data', 'train_alignments.pt'), weights_only=False)
        self.task, self.info, self.test = task, info, test
        self.bound = info['tasks'][task]['bound']
        self.fit = batches(test, info['tasks'][task]['scoring'])
        self.blown_eval = {s: batches(test, info['tasks'][task][s]) for s in ('scoring', 'heldout')}
        blown_any = {t: set(info['tasks'][t]['scoring']) | set(info['tasks'][t]['heldout']) for t in TASKS}
        self.train_anchor = [strip(train[i]) for i in random.Random(0).sample(range(len(train)), 128)]
        self.test_anchor = {t: [strip(test[i]) for i in range(100) if i not in blown_any[t]] for t in TASKS}
        with torch.no_grad():
            self.y0_train = {t: [orig(d, t).flatten() for d in self.train_anchor] for t in TASKS}
            self.y0_test = {t: [orig(d, t).flatten() for d in self.test_anchor[t]] for t in TASKS}
        self.bs_val = batches(val)
        self.bs_unblown = {(t, h): batches(test, [i for i in (range(100) if h == 'fit' else range(100, 200))
                                                  if i not in blown_any[t]]) for t in TASKS for h in ('fit', 'heldout')}
        self.bs_train_anchor = batches(self.train_anchor)
        with torch.no_grad():
            self.ref_val = {t: outputs(orig, self.bs_val, t) for t in TASKS}
            self.ref_unblown = {k: outputs(orig, bs, k[0]) for k, bs in self.bs_unblown.items()}
            self.ref_train = {t: outputs(orig, self.bs_train_anchor, t) for t in TASKS}

    def minibatch(self, rng, n_train, n_test):
        out = {}
        for t in TASKS:
            it = rng.sample(range(len(self.train_anchor)), n_train)
            ix = rng.sample(range(len(self.test_anchor[t])), min(n_test, len(self.test_anchor[t])))
            ds = [self.train_anchor[i] for i in it] + [self.test_anchor[t][i] for i in ix]
            y0 = torch.cat([self.y0_train[t][i] for i in it] + [self.y0_test[t][i] for i in ix])
            out[t] = (Batch.from_data_list(ds), y0)
        return out


def agreement(model, bs, ref, t):
    return split_metrics(outputs(model, bs, t), [b for b, _ in bs], t, ref)


@torch.no_grad()
def fit_side(model, D):
    '''Selection metrics (fit-side data only): blown scoring pairs left, min agreement on the anchors.'''
    e = pair_errors(model, D.fit, D.task)
    agr = [agreement(model, D.bs_train_anchor, D.ref_train[t], t)['agreement'] for t in TASKS]
    agr += [agreement(model, D.bs_unblown[(t, 'fit')], D.ref_unblown[(t, 'fit')], t)['agreement'] for t in TASKS]
    return {'n_blown': sum(v[0] > D.bound for v in e.values()), 'worst': max(v[0] for v in e.values()),
            'anchor_agreement': min(agr)}


@torch.no_grad()
def evaluate(model, D):
    row = {}
    for s, bs in D.blown_eval.items():
        if not bs:
            row[s] = {'n': 0, 'n_blown': 0, 'worst': None}
            continue
        e = pair_errors(model, bs, D.task)
        row[s] = {'n': len(e), 'n_blown': sum(v[0] > D.bound for v in e.values()), 'worst': max(v[0] for v in e.values())}
    row['val'] = {t: agreement(model, D.bs_val, D.ref_val[t], t) for t in TASKS}
    row['min_val_agreement'] = min(row['val'][t]['agreement'] for t in TASKS)
    row['unblown'] = {h: {t: agreement(model, D.bs_unblown[(t, h)], D.ref_unblown[(t, h)], t) for t in TASKS}
                      for h in ('fit', 'heldout')}
    row['fixed'] = (row['scoring']['n_blown'] == 0 and row['heldout']['n_blown'] == 0
                    and row['min_val_agreement'] >= VAL_OK)
    return row


def finetune(config, task, edges, D, E, args):
    model, G = graph(config)
    for prm in model.parameters():
        prm.requires_grad_(False)
    masks = masks_of(E, edges)
    params = []
    for name, module in G.modules.items():
        if masks[name].any():
            module.weight.requires_grad_(True)
            module.weight.register_hook(lambda g, m=masks[name]: g * m)
            params.append(module.weight)
    w0 = {name: module.weight.detach().clone() for name, module in G.modules.items()}
    opt = torch.optim.Adam(params, lr=args.lr)
    rng = random.Random(1)
    huber = torch.nn.SmoothL1Loss(beta=1.0)
    best, best_key, trace = None, None, []
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            fs = fit_side(model, D)
            trace.append({'step': step, **fs})
            key = (fs['anchor_agreement'] >= VAL_OK, -fs['n_blown'], fs['anchor_agreement'])
            if best_key is None or key > best_key:
                best_key, best = key, {'step': step, **fs,
                                       'state': {n: m.weight.detach().clone() for n, m in G.modules.items()}}
            if fs['n_blown'] == 0 and fs['anchor_agreement'] >= VAL_OK and args.stop_when_fixed:
                break
        if step == args.steps:
            break
        opt.zero_grad(set_to_none=True)
        if args.fit_loss == 'huber':
            fit = sum(huber(model(b, task).flatten(), b[f'H_{task}']) * b.num_nodes for b, _ in D.fit) / \
                sum(b.num_nodes for b, _ in D.fit)
        else:  # mean over blown pairs of log(1 + MSE of the pair): scale-free under geometric growth
            terms = []
            for b, _ in D.fit:
                se = (model(b, task).flatten() - b[f'H_{task}']) ** 2
                for g in range(b.num_graphs):
                    terms.append(torch.log1p(se[b.ptr[g]:b.ptr[g + 1]].mean()))
            fit = torch.stack(terms).mean()
        keep = sum(torch.nn.functional.mse_loss(model(b, t).flatten(), y0) for t, (b, y0) in
                   D.minibatch(rng, args.n_train, args.n_test).items())
        loss = fit + args.keep * keep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    with torch.no_grad():
        for n, m in G.modules.items():
            m.weight.copy_(best['state'][n])
    delta = {n: (G.modules[n].weight.detach() - w0[n]) for n in w0}
    info = {'selected_step': best['step'], 'fit_side': {k: best[k] for k in ('n_blown', 'worst', 'anchor_agreement')},
            'n_params': len(edges), 'delta_l2': float(sum((d ** 2).sum() for d in delta.values()) ** 0.5),
            'delta_max': float(max(d.abs().max() for d in delta.values())),
            'n_changed': int(sum((d.abs() > 1e-6).sum() for d in delta.values())), 'trace': trace}
    return model, info


def run(config, args):
    info = load_info(config)
    done = {(r['task'], r['set']) for r in read_rows(out_path(config))}
    with open(out_path(config), 'a') as out:
        for task in info['cases']:
            t0 = time.time()
            orig, G0 = graph(config)
            E = EdgeIndex(G0)
            D = Data(config, task, info, orig)
            sets = edge_sets(config, task, G0, E)
            base = {'config': config, 'checkpoint': dec(config), 'seed': SEED, 'task': task}
            if (task, 'original') not in done:
                out.write(json.dumps({**base, 'set': 'original', **evaluate(orig, D)}) + '\n')
            if 'walk' in sets and (task, 'ablate_walk') not in done:
                with masked(G0, masks_of(E, sets['walk']), 'ablate', 'cpu'):
                    r = evaluate(orig, D)
                out.write(json.dumps({**base, 'set': 'ablate_walk', 'edges': [list(e) for e in sets['walk']], **r}) + '\n')
            out.flush()
            print(f'[edit] {config} {task}: data ready ({time.time() - t0:.0f}s)', flush=True)
            for name in args.sets:
                if name not in sets or (task, name) in done:
                    continue
                t1 = time.time()
                model, fi = finetune(config, task, sets[name], D, E, args)
                r = {**base, 'set': name, 'steps': args.steps, 'lr': args.lr, 'keep': args.keep, **fi, **evaluate(model, D)}
                if name in ('walk', 'wg32', 'eapig32', 'rand32'):
                    r['edges'] = [list(e) for e in sets[name]]
                out.write(json.dumps(r) + '\n')
                out.flush()
                ub = r['unblown']['heldout']
                print(f"[edit] {config} {task} {name} ({len(sets[name])} weights, step {fi['selected_step']}, "
                      f"{time.time() - t1:.0f}s): blown {r['scoring']['n_blown']}/{r['scoring']['n']} + "
                      f"{r['heldout']['n_blown']}/{r['heldout']['n']}, min val agr {r['min_val_agreement']:.4f}, "
                      f"held-out unblown agr {' / '.join(format(ub[t]['agreement'], '.3f') for t in TASKS)}"
                      + (' FIXED' if r['fixed'] else ''), flush=True)


def report():
    rows = []
    for config in CONFIGS:
        rows += read_rows(out_path(config))
    if not rows:
        return
    order = ['original', 'ablate_walk'] + SETS
    lines = ['# Fixing the OOD blow-ups by a constrained fine-tune of located weights', '',
             'Seed 0. Only the set\'s processor weights are trained: Huber loss to H on the blown scoring pairs (test '
             '0-99) + keep x MSE to the original outputs on anchors (128 training pairs, unblown test 0-99, all tasks). '
             'The step is chosen on the fit side only. *Fixed* = no blown pair left (scoring and held out) and val '
             f'agreement with the original model >= {VAL_OK} on all tasks. Held-out unblown = test 100-199 pairs not '
             'blown for that task: agreement with the original model (LCS / SW / NW) and accuracy vs H on the blown '
             'task (original model in brackets). ablate_walk = zero ablation of the walk edges (the earlier fix).', '',
             '| config | task | set | weights | blown left (scoring + held out) | min val agr. | held-out unblown agr. '
             '| held-out unblown acc, blown task | fixed |', '|---|---|---|---|---|---|---|---|---|']
    for (config, task) in dict.fromkeys((r['config'], r['task']) for r in rows):
        rs = {r['set']: r for r in rows if r['config'] == config and r['task'] == task}
        acc0 = rs['original']['unblown']['heldout'][task]['acc'] if 'original' in rs else None
        for name in order:
            r = rs.get(name)
            if r is None:
                continue
            ub = r['unblown']['heldout']
            n = r.get('n_params', len(r.get('edges', [])) if name == 'ablate_walk' else 0)
            lines.append(f"| `{config}` | {TASK_NAME[task]} | {name} | {n} | {r['scoring']['n_blown']}/{r['scoring']['n']} + "
                         f"{r['heldout']['n_blown']}/{r['heldout']['n']} | {r['min_val_agreement']:.4f} | "
                         f"{' / '.join(format(ub[t]['agreement'], '.3f') for t in TASKS)} | {ub[task]['acc']:.3f}"
                         f"{'' if acc0 is None else f' ({acc0:.3f})'} | {'**yes**' if r['fixed'] else 'no'} |")
    with open(p('results', 'multitask_blowup_edit.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote results/multitask_blowup_edit.md')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', choices=CONFIGS)
    ap.add_argument('--sets', nargs='+', default=SETS)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--keep', type=float, default=100.0)
    ap.add_argument('--fit_loss', choices=['log', 'huber'], default='log',
                    help='log: mean over blown pairs of log(1 + pair MSE); huber: Huber(pred - H) per cell (unstable)')
    ap.add_argument('--n_train', type=int, default=16)
    ap.add_argument('--n_test', type=int, default=4)
    ap.add_argument('--eval_every', type=int, default=25)
    ap.add_argument('--stop_when_fixed', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.report:
        report()
    elif args.config:
        run(args.config, args)
    else:
        ap.error('--config or --report')


if __name__ == '__main__':
    main()
