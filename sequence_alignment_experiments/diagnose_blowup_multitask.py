'''
What the circuits say about the out-of-distribution blow-up of some multi-task configs (README, "Configs and
choices" -> "Ruled-out configs"). Seed 0, the lr-3e-5 decay checkpoints copied by run_ruled_out_circuits.sh, zero
corruption (the greedy orders of run_multitask_circuits.py, so nothing is rescored).

A test pair is *blown* for a task when its largest cell error max|pred - H| exceeds the largest |H| of that task on
the 100 test pairs. A (config, task) is a *blow-up case* when its worst test pair has max|pred - H| > 10 x that
bound (a runaway, not a large error). Stages (each cached in metrics/multitask_blowup_seed0.json; --redo to rerun):

  characterize  per test pair: max error, MSE, steps; blown pairs; the recomputed test MSE must reproduce the
                checkpoint's history.json. Step-by-step trace of the hidden state h_t for the worst pair, against
                the largest |h| seen on any val pair at any step (onset = first step above it).
  gains         weights only, all 19 decayed seed-0 configs: growth factor of the processor step at large |h|,
                where biases and inputs are negligible and the step is positively homogeneous (max-aggregation
                acts as a ReLU). 'self': h -> update -> h of the same cell; 'hop': a large neighbour through the
                message MLP; 'front': both; 'uniform': every cell large in the same direction.
  circuits      per blow-up case and method: the circuit at every main-grid K, evaluated on the case's blown pairs
                (largest error). Then a
                bisection of the greedy order between the last grid K whose circuit does not run away and the
                first one from which every larger circuit does: the edges whose addition starts the runaway.
  ablate        per blow-up case: edges ranked by w * d/dw log(squared error on the blown pairs) (the first-order
                drop in that loss from removing the edge); ablate the top 1, 2, 4, ... in the full model until no
                pair is blown, then put back every edge not needed. The smallest set found is evaluated on val and
                test (all tasks), with its edges' ranks in each method's order, the activity of the units they
                touch on val vs the blown pairs, and the weight-only gains with and without the set. The
                bisection edges are ablated too.
  safe          the same, constrained: only edges whose removal alone keeps val agreement >= 0.99 on all three
                tasks, added greedily while it stays >= 0.99 (can the blow-up be removed without changing the
                in-distribution function?).
  k99           (needs the finished main runs) each method's smallest main-grid circuit with val agreement
                >= 0.99: its error on the blown pairs, and whether it contains the ablation edges.
  testgap       the open item on the chosen model (lam0.0001_a1_wb_decay, LCS, seeds 0 and 1): the gradient
                methods' circuits reach full val agreement but stay at test agreement 0.68-0.85 up to K = 10000.
                Bisection of each method's order between K = 10000 and the full graph for the first prefix with
                test agreement >= 0.99, and the effect of ablating those edges from the full model.
  gate          for those edges (edge_attr.j -> message unit): the unit's activity on direction-j messages with
                and without the edge, and how many active instances carry a nonzero gradient.
  report        results/multitask_blowup.md, figures/multitask_blowup_traces.{png,pdf},
                figures/multitask_blowup_circuits.{png,pdf}

    python diagnose_blowup_multitask.py [--stages characterize gains circuits ablate testgap report] [--threads 2]
'''
import argparse
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.data import Batch

from MultiTaskComputationGraph import KEEP, MultiTaskDPGNNComputationGraph, split_metrics
from incremental_circuits import EdgeIndex, IncrementalCircuit, masked
from model.MultiTaskDPGNN import MultiTaskDPGNN, num_steps
from run_multitask_circuits import KS, TASKS, load_model, load_orders, p, read_rows, score_key

METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG']
CHOSEN = 'lam0.0001_a1_wb_decay'
CONFIGS = ['lam0_wd0_decay', 'lam0.0001_a0_wb_decay', 'lam3e-05_a0.25_wb_decay', 'lam3e-05_a0.5_wb_decay',
           'lam3e-05_a1_wb_decay', 'lam0.0001_a0.5_wb_decay', 'lam0.0001_a0.75_wb_decay', 'lam0.0003_a1_wb_decay',
           CHOSEN]
RUNAWAY = 10  # blow-up case: worst error > RUNAWAY x max|H|
SEED, CORRUPTION = 0, 'zero'
OUT = p('metrics', 'multitask_blowup_seed0.json')
DEVICE = torch.device('cpu')


# ----------------------------------------------------------------------------------------------- data / helpers
def load_split(name):
    n = {'val': 200, 'test': 100}[name]
    return torch.load(p('data', f'{name}_alignments.pt'), weights_only=False)[:n]


def batches(dataset, idxs=None):
    '''As batches_by_steps, keeping the dataset index of every graph: [(Batch, [idx, ...]), ...].'''
    groups = defaultdict(list)
    for i in (range(len(dataset)) if idxs is None else idxs):
        d = dataset[i]
        groups[num_steps(d)].append(i)
    out = []
    for T in sorted(groups):
        ds = [dataset[i].__class__(**{k: dataset[i][k] for k in KEEP}) for i in groups[T]]
        out.append((Batch.from_data_list(ds).to(DEVICE), groups[T]))
    return out


def max_abs_H(dataset, task):
    return float(max(d[f'H_{task}'].abs().max() for d in dataset))


@torch.no_grad()
def pair_errors(model, bs, task):
    '''{idx: (max |pred - H|, sum of squared errors, cells)}'''
    res = {}
    for b, idxs in bs:
        y = model(b, task).flatten()
        e = y - b[f'H_{task}']
        for g, i in enumerate(idxs):
            lo, hi = int(b.ptr[g]), int(b.ptr[g + 1])
            res[i] = (float(e[lo:hi].abs().max()), float((e[lo:hi] ** 2).sum()), hi - lo)
    return res


@torch.no_grad()
def outputs(model, bs, task):
    return [model(b, task).flatten() for b, _ in bs]


def metrics(model, bs, task, reference=None):
    return split_metrics(outputs(model, bs, task), [b for b, _ in bs], task, reference)


@torch.no_grad()
def trace(model, b, task):
    '''Replays SharedDPProcessor.forward; per step: max |h| over nodes and per-unit max |h| (64).'''
    proc = model.processor
    x_emb = model.embed(b, task)
    h = torch.zeros_like(x_emb)
    steps = []
    for _ in range(num_steps(b)):
        h = torch.cat([h, x_emb], dim=-1)
        for layer in proc.layers:
            h = layer(h, b.edge_index, edge_attr=b.edge_attr)
        a = h.abs()
        steps.append({'max': float(a.max()), 'cell': int(a.max(1).values.argmax()), 'unit_max': a.max(0).values})
    y = model.decoders[task](h).flatten()
    assert torch.allclose(y, model(b, task).flatten(), rtol=1e-4, atol=1e-3), 'trace does not reproduce the model'
    return steps


def gains(model, n_start=256, iters=300):
    '''Large-|h| growth factors of the processor step (see the module docstring); weights only.'''
    torch.manual_seed(0)
    relu = torch.relu
    L = model.processor.layers[0]
    Wm0, Wm1 = L.message_mlp.lins[0].weight.detach(), L.message_mlp.lins[1].weight.detach()
    Wu0, Wu1 = L.update_mlp.lins[0].weight.detach(), L.update_mlp.lins[1].weight.detach()
    hid = model.processor.in_channels
    Wm0h, Wu0h, Wu0m = Wm0[:, :hid], Wu0[:, :hid], Wu0[:, 2 * hid:]

    def msg(V):
        return Wm1 @ relu(Wm0h @ V)
    maps = {'self': lambda V: Wu1 @ relu(Wu0h @ V),
            'hop': lambda V: Wu1 @ relu(Wu0m @ relu(msg(V))),
            'front': lambda V: Wu1 @ relu(Wu0h @ V + Wu0m @ relu(msg(V))),
            'uniform': lambda V: Wu1 @ relu(Wu0h @ V + Wu0m @ msg(V))}
    out = {}
    for k, g in maps.items():
        V = torch.randn(hid, n_start)
        V = V / V.norm(dim=0)
        logs = torch.zeros(n_start)
        for it in range(iters):
            W = g(V)
            nrm = W.norm(dim=0).clamp_min(1e-30)
            if it >= iters // 2:
                logs += nrm.log()
            V = W / nrm
        lam = (logs / (iters - iters // 2)).exp()
        i = int(lam.argmax())
        out[k] = {'gain': float(lam[i]), 'top_units': torch.topk(V[:, i].abs(), 4).indices.tolist()}
    return out


def history_test_mse(config):
    h = json.load(open(p('checkpoints', 'multitask', config, f'seed_{SEED}', 'history.json')))
    e = h['best_epoch']
    return {t: h['test'][e][t]['mse'] for t in TASKS}, h['sparsity_1e-2'][e]


class Setup:
    '''Model, computation graph, edge index and the cached zero-corruption greedy orders of one config.'''
    def __init__(self, config, seed=SEED):
        self.config, self.seed = config, seed
        self.model = load_model(config, seed, DEVICE)
        self.G = MultiTaskDPGNNComputationGraph(self.model)
        self.E = EdgeIndex(self.G)
        self._orders = None

    @property
    def orders(self):
        if self._orders is None:
            path = p('orders', f'multitask_{self.config}_seed{self.seed}_{CORRUPTION}.pt')
            keys = sorted({score_key(m, t) for t in TASKS for m in METHODS})
            cached = torch.load(path, weights_only=False)
            missing = [k for k in keys if k not in cached]
            if missing:
                raise SystemExit(f'greedy orders missing from {path}: {missing} (run run_ruled_out_circuits.sh)')
            self._orders = load_orders(self.G, path, keys)
        return self._orders

    def circuit(self, task, method, k):
        return IncrementalCircuit(self.G, self.orders[score_key(method, task)], self.E).advance(k)

    def edge_masks(self, edges):
        m = self.E.empty_masks()
        for e in edges:
            name, i, j = self.E.entries[e]
            m[name][i, j] = 1.0
        return m

    def rank(self, task, method):
        return {e: r for r, e in enumerate(self.orders[score_key(method, task)])}


def main_rows(config, seed=SEED):
    return [r for r in read_rows(p('results', f'multitask_{config}_seed{seed}_{CORRUPTION}.jsonl'))
            if r['type'] == 'metric']


def k99(rows, task, method, split='val', level=0.99):
    rs = sorted([r for r in rows if r['task'] == task and r['method'] == method], key=lambda r: r['K'])
    return next((r['K'] for r in rs if r[split]['circuit']['agreement'] >= level), None)


def short(node):
    return node.replace('layers.0.', '').replace('message_mlp.lins.', 'msg').replace('update_mlp.lins.', 'upd')


def first_true(pred, lo, hi):
    '''Smallest k in (lo, hi] with pred(k), given pred(lo) false and pred(hi) true (assumes one crossing).'''
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


# ------------------------------------------------------------------------------------------------------- stages
def stage_characterize(res, args):
    test, val = load_split('test'), load_split('val')
    bs_test, bs_val = batches(test), batches(val)
    out = {}
    for config in CONFIGS:
        model = load_model(config, SEED, DEVICE)
        hist_mse, sparsity = history_test_mse(config)
        out[config] = {'sparsity': sparsity, 'test_mse_history': hist_mse, 'tasks': {}}
        for task in TASKS:
            t0 = time.time()
            bound = max_abs_H(test, task)
            errs = pair_errors(model, bs_test, task)
            mse = sum(v[1] for v in errs.values()) / sum(v[2] for v in errs.values())
            rel = abs(mse - hist_mse[task]) / max(hist_mse[task], 1e-12)
            assert rel < 1e-3, (config, task, mse, hist_mse[task])
            blown = sorted(i for i, v in errs.items() if v[0] > bound)
            worst = max(errs, key=lambda i: errs[i][0])
            # val reference: largest |h| on any val pair at any step, overall and per unit
            val_max, val_unit = 0.0, torch.zeros(64)
            for b, _ in bs_val:
                for s in trace(model, b, task):
                    val_max = max(val_max, s['max'])
                    val_unit = torch.maximum(val_unit, s['unit_max'])
            tr = trace(model, batches(test, [worst])[0][0], task)
            onset = next((t + 1 for t, s in enumerate(tr) if s['max'] > val_max), None)
            peak = int(np.argmax([s['max'] for s in tr]))
            growth = None
            if onset is not None and peak + 1 > onset:
                growth = (tr[peak]['max'] / tr[onset - 1]['max']) ** (1 / (peak + 1 - onset))
            final = tr[-1]['unit_max']
            ratio = final / val_unit.clamp_min(1e-6)
            n2 = len(test[worst].seq2) + 1
            out[config]['tasks'][task] = {
                'bound': bound, 'test_mse': mse, 'n_blown': len(blown), 'blown': blown,
                'blown_steps': sorted(num_steps(test[i]) for i in blown),
                'min_steps_test': min(num_steps(d) for d in test), 'max_steps_val': max(num_steps(d) for d in val),
                'worst': worst, 'worst_err': errs[worst][0], 'worst_steps': num_steps(test[worst]),
                'case': errs[worst][0] > RUNAWAY * bound,
                'val_max_h': val_max, 'trace_max': [s['max'] for s in tr],
                'trace_cell': [[s['cell'] // n2, s['cell'] % n2] for s in tr],
                'onset_step': onset, 'peak_step': peak + 1, 'growth_per_step': growth,
                'growing_units': [int(u) for u in torch.nonzero(ratio > 10).flatten()
                                  [torch.argsort(-final[ratio > 10])].tolist()],
                'top_final_units': torch.topk(final, 4).indices.tolist()}
            print(f'[characterize] {config} {task}: test MSE {mse:.3g} (history {hist_mse[task]:.3g}); blown '
                  f'{len(blown)}; worst err {errs[worst][0]:.3g} at {num_steps(test[worst])} steps; val max|h| '
                  f'{val_max:.3g}, onset {onset}, growth {growth} ({time.time() - t0:.0f}s)', flush=True)
    res['characterize'] = out


def stage_gains(res, args):
    out = {}
    root = p('checkpoints', 'multitask', '_decay')
    for c in sorted(os.listdir(root)):
        f = os.path.join(root, c, 'seed_0', 'best_model.pt')
        if not os.path.exists(f):
            continue
        model = MultiTaskDPGNN()
        model.load_state_dict(torch.load(f, map_location='cpu'))
        h = json.load(open(os.path.join(root, c, 'seed_0', 'history.json')))
        e = h['best_epoch']
        out[c] = {'gains': gains(model), 'sparsity': h['sparsity_1e-2'][e],
                  'test_mse': {t: h['test'][e][t]['mse'] for t in TASKS}}
        g = out[c]['gains']
        print(f"[gains] {c:28s} " + ' '.join(f"{k} {v['gain']:.3f}" for k, v in g.items()), flush=True)
    model = load_model(CHOSEN, 0, DEVICE)  # the chosen config's own seed-0 decay (= _decay/lam0.0001_a1_wb)
    res['gains'] = out
    res['gains_chosen_seed0'] = gains(model)


def cases(res):
    return [(c, t) for c in CONFIGS for t in TASKS if res['characterize'][c]['tasks'][t]['case']]


def stage_circuits(res, args):
    test = load_split('test')
    out = {}
    for config, task in cases(res):
        S = Setup(config)
        info = res['characterize'][config]['tasks'][task]
        bound, blown = info['bound'], info['blown']
        bs = batches(test, blown)
        thr = RUNAWAY * bound

        def worst_err(masks, mode='circuit'):
            with masked(S.G, masks, mode, 'cpu'):
                return max(v[0] for v in pair_errors(S.model, bs, task).values())
        case = {}
        for m in METHODS:
            t0 = time.time()
            order = S.orders[score_key(m, task)]
            grid = [k for k in KS if k <= len(order)]
            curve = {k: worst_err(S.circuit(task, m, k).masks) for k in grid}
            run_away = {k: v > thr for k, v in curve.items()}
            # onset of the persistent runaway: smallest grid K from which every larger grid circuit runs away
            k_hi = None
            for k in reversed(grid):
                if not run_away[k]:
                    break
                k_hi = k
            entry = {'curve': curve, 'threshold': thr,
                     'nonmonotone': any(run_away[k] for k in grid if k_hi is None or k < k_hi)}
            if k_hi is not None:
                k_lo = grid[grid.index(k_hi) - 1] if grid.index(k_hi) > 0 else 0
                cache = {}

                def pred(k):
                    if k not in cache:
                        cache[k] = worst_err(S.circuit(task, m, k).masks) > thr
                    return cache[k]
                if pred(k_lo):
                    entry['bisect'] = {'note': f'circuit at K={k_lo} already runs away'}
                else:
                    k = first_true(pred, k_lo, k_hi)
                    before, after = S.circuit(task, m, k - 1), S.circuit(task, m, k)
                    delta = sorted(after.active - before.active)
                    entry['bisect'] = {
                        'k_lo': k_lo, 'k_hi': k_hi, 'k': k, 'err_before': worst_err(before.masks),
                        'err_after': worst_err(after.masks), 'order_edge': list(order[k - 1]),
                        'delta': [{'edge': [u, v], 'weight': S.G.edges[(u, v)]['weight']} for u, v in delta]}
            out.setdefault(f'{config}|{task}', {})[m] = entry
            b = entry.get('bisect', {})
            print(f"[circuits] {config} {task} {m}: runaway from grid K "
                  f"{k_hi}; bisect k={b.get('k')} delta {[(short(d['edge'][0]), short(d['edge'][1])) for d in b.get('delta', [])]} "
                  f'({time.time() - t0:.0f}s)', flush=True)
    res['circuits'] = out


def unit_activity(S, bs, task):
    '''Fraction of (cell or message, step) instances with a positive pre-activation, per hidden ReLU unit.'''
    L = S.model.processor.layers[0]
    acc = {}
    hooks = []
    for name, lin in [('msg0', L.message_mlp.lins[0]), ('upd0', L.update_mlp.lins[0])]:
        acc[name] = [torch.zeros(lin.weight.shape[0]), 0]

        def hook(mod, inp, out, name=name):
            acc[name][0] += (out > 0).float().sum(0)
            acc[name][1] += out.shape[0]
        hooks.append(lin.register_forward_hook(hook))
    with torch.no_grad():
        for b, _ in bs:
            S.model(b, task)
    for h in hooks:
        h.remove()
    return {k: (v[0] / max(v[1], 1)).tolist() for k, v in acc.items()}


def node_unit(node):
    '''('msg0' | 'upd0' | 'h' | ..., index) for activity lookup.'''
    s = short(node)
    if s.startswith('msg0.'):
        return 'msg0', int(s.split('.')[-1])
    if s.startswith('upd0.'):
        return 'upd0', int(s.split('.')[-1])
    return None


def blowup_attribution(S, bs, task):
    '''Per edge w * d/dw log(squared error on the blown pairs): the first-order drop in that loss from removing it.'''
    S.model.zero_grad(set_to_none=True)
    loss = sum(((S.model(b, task).flatten() - b[f'H_{task}']) ** 2).sum() for b, _ in bs)
    torch.log(loss).backward()
    attr = {}
    for e, (name, i, j) in S.E.entries.items():
        W = S.G.modules[name].weight
        attr[e] = float(W.data[i, j] * W.grad[i, j])
    S.model.zero_grad(set_to_none=True)
    return attr


def stage_safe(res, args):
    '''Val-constrained version of `ablate`: can the blow-up be removed without changing the in-distribution
    function? Candidates are the --n_cand edges with the largest attribution; each is ablated alone, and those that
    keep val agreement >= 0.99 on all three tasks (the processor is shared) are added greedily (attribution order)
    while the worst blown-pair error falls and every task's val agreement stays >= 0.99, until no pair is blown.'''
    test, val = load_split('test'), load_split('val')
    bs_val, bs_test = batches(val), batches(test)
    out = {}
    for config, task in cases(res):
        t0 = time.time()
        S = Setup(config)
        info = res['characterize'][config]['tasks'][task]
        bound, blown = info['bound'], info['blown']
        bs = batches(test, blown)
        ref = {t: outputs(S.model, bs_val, t) for t in TASKS}

        def evaluate(edges):
            '''worst error on the blown pairs; the lowest val agreement over the three tasks (shared processor)'''
            with masked(S.G, S.edge_masks(edges), 'ablate', 'cpu'):
                err = max(v[0] for v in pair_errors(S.model, bs, task).values())
                agree = min(split_metrics(outputs(S.model, bs_val, t), [b for b, _ in bs_val], t, ref[t])['agreement']
                            for t in TASKS)
            return err, agree
        attr = blowup_attribution(S, bs, task)
        cands = [e for e in sorted(attr, key=lambda e: -attr[e])[:args.n_cand] if attr[e] > 0]
        singles = {e: evaluate([e]) for e in cands}
        safe = [e for e in cands if singles[e][1] >= 0.99]
        chosen, cur = [], (info['worst_err'], 1.0)
        for e in safe:
            trial = chosen + [e]
            r = evaluate(trial)
            if r[1] >= 0.99 and r[0] < cur[0]:
                chosen, cur = trial, r
                if cur[0] <= bound:
                    break
        entry = {'n_cand': len(cands), 'n_safe': len(safe), 'removed': cur[0] <= bound, 'worst_err_after': cur[0],
                 'val_agreement_after': cur[1], 'worst_err_before': info['worst_err'],
                 'singles': [{'edge': list(e), 'attr': attr[e], 'worst_err': singles[e][0], 'val_agreement': singles[e][1]}
                             for e in cands],
                 'best_single_safe': min(([singles[e][0], list(e)] for e in safe), default=None)}
        if chosen:
            entry['set'] = evaluate_set(S, chosen, task, bs_val, bs_test, bs, test, res, config, attr)
        out[f'{config}|{task}'] = entry
        print(f"[safe] {config} {task}: {len(safe)}/{len(cands)} candidates keep val >= 0.99 alone; greedy set "
              f"{[(short(a), short(b)) for a, b in chosen]} -> worst error {info['worst_err']:.3g} -> {cur[0]:.3g} "
              f"(bound {bound:.0f}), val agreement {cur[1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    res['safe'] = out


def stage_ablate(res, args):
    test, val = load_split('test'), load_split('val')
    bs_val, bs_test = batches(val), batches(test)
    out = {}
    for config, task in cases(res):
        t0 = time.time()
        S = Setup(config)
        info = res['characterize'][config]['tasks'][task]
        bound, blown = info['bound'], info['blown']
        bs = batches(test, blown)

        def max_err(masks):
            with masked(S.G, masks, 'ablate', 'cpu'):
                return max(v[0] for v in pair_errors(S.model, bs, task).values())
        attr = blowup_attribution(S, bs, task)
        ranked = sorted(attr, key=lambda e: -attr[e])
        chosen, n = None, 1
        while n <= 1024:
            if max_err(S.edge_masks(ranked[:n])) <= bound:
                chosen = list(ranked[:n])
                break
            n *= 2
        entry = {'n_tried': n, 'attr_top': [{'edge': list(e), 'attr': attr[e], 'weight': S.G.edges[e]['weight']}
                                            for e in ranked[:10]]}
        if chosen is None:
            entry['note'] = 'no attribution prefix up to 1024 edges removes the blow-up'
        else:
            for e in reversed(list(chosen)):  # put back every edge that is not needed
                trial = [x for x in chosen if x != e]
                if trial and max_err(S.edge_masks(trial)) <= bound:
                    chosen = trial
            entry['set'] = evaluate_set(S, chosen, task, bs_val, bs_test, bs, test, res, config, attr)
        # the bisection edges, all methods together
        circ = res.get('circuits', {}).get(f'{config}|{task}', {})
        bis = sorted({tuple(d['edge']) for m in METHODS for d in circ.get(m, {}).get('bisect', {}).get('delta', [])})
        if bis:
            entry['bisection_set'] = evaluate_set(S, bis, task, bs_val, bs_test, bs, test, res, config, attr)
        out[f'{config}|{task}'] = entry
        s = entry.get('set', {})
        print(f"[ablate] {config} {task}: {len(s.get('edges', []))} edges remove the blow-up "
              f"({[(short(d['edge'][0]), short(d['edge'][1])) for d in s.get('edges', [])]}); val agreement after "
              f"{s.get('val', {}).get(task, {}).get('agreement')}; bisection set {len(bis)} edges -> blown "
              f"{entry.get('bisection_set', {}).get('n_blown_after')} ({time.time() - t0:.0f}s)", flush=True)
    res['ablate'] = out


def evaluate_set(S, edges, task, bs_val, bs_test, bs_blown, test, res, config, attr):
    masks = S.edge_masks(edges)
    ref_val = {t: outputs(S.model, bs_val, t) for t in TASKS}
    ref_test = {t: outputs(S.model, bs_test, t) for t in TASKS}
    with masked(S.G, masks, 'ablate', 'cpu'):
        val_m = {t: split_metrics(outputs(S.model, bs_val, t), [b for b, _ in bs_val], t, ref_val[t]) for t in TASKS}
        test_m = {t: split_metrics(outputs(S.model, bs_test, t), [b for b, _ in bs_test], t, ref_test[t])
                  for t in TASKS}
        blown_after = {t: sum(v[0] > res['characterize'][config]['tasks'][t]['bound']
                              for v in pair_errors(S.model, bs_test, t).values()) for t in TASKS}
        g_after = gains(S.model)
    act_val = unit_activity(S, bs_val, task)
    act_blown = unit_activity(S, bs_blown, task)
    ranks = {m: S.rank(task, m) for m in METHODS}
    edges_info = []
    for e in edges:
        d = {'edge': list(e), 'weight': S.G.edges[e]['weight'], 'attr': attr.get(e),
             'rank': {m: ranks[m].get(e) for m in METHODS}}
        for end, node in [('source', e[0]), ('target', e[1])]:
            nu = node_unit(node)
            if nu:
                d[f'{end}_active_val'] = act_val[nu[0]][nu[1]]
                d[f'{end}_active_blown'] = act_blown[nu[0]][nu[1]]
        edges_info.append(d)
    return {'edges': edges_info, 'val': val_m, 'test': test_m, 'n_blown_after': blown_after[task],
            'blown_after_all_tasks': blown_after, 'gains_before': gains(S.model), 'gains_after': g_after}


def main_complete(config):
    rows = read_rows(p('results', f'multitask_{config}_seed{SEED}_{CORRUPTION}.jsonl'))
    return all(any(r['type'] == 'stop' and r['task'] == t for r in rows) or
               any(r['type'] == 'metric' and r['task'] == t and r['K'] == KS[-1] for r in rows) for t in TASKS)


def stage_k99(res, args):
    '''Needs the finished main runs: each method's smallest main-grid circuit with val agreement >= 0.99, its error on
    the blown pairs (from the circuits stage), and whether it contains the edges of the ablation sets.'''
    out = {}
    for config, task in cases(res):
        if not main_complete(config):
            raise SystemExit(f'the main run of {config} is not finished (run_ruled_out_circuits.sh)')
        S, rows = Setup(config), main_rows(config)
        key = f'{config}|{task}'
        circ, abl = res['circuits'][key], res.get('ablate', {}).get(key, {})
        sets = {s: [tuple(d['edge']) for d in abl.get(s, {}).get('edges', [])] for s in ['set', 'bisection_set']}
        sets['safe'] = [tuple(d['edge']) for d in res.get('safe', {}).get(key, {}).get('set', {}).get('edges', [])]
        out[key] = {}
        for m in METHODS:
            kv = k99(rows, task, m)
            err = circ[m]['curve'].get(str(kv)) if kv else None
            active = S.circuit(task, m, kv).active if kv else set()
            out[key][m] = {'k99_val': kv, 'k99_err': err, 'n_edges': len(active),
                           'k99_runs_away': err is not None and err > circ[m]['threshold'],
                           **{f'{s}_in_circuit': [e in active for e in edges] for s, edges in sets.items()}}
            print(f"[k99] {config} {task} {m}: K {kv} ({len(active)} edges), worst error on the blown pairs {err}; "
                  f"ablation edges in it {out[key][m]['set_in_circuit']}", flush=True)
    res['k99'] = out


def stage_testgap(res, args):
    test, val = load_split('test'), load_split('val')
    bs_test, bs_val = batches(test), batches(val)
    task, out = 'lcs', {}
    for seed in [0, 1]:
        S = Setup(CHOSEN, seed)
        ref = outputs(S.model, bs_test, task)
        ref_val = outputs(S.model, bs_val, task)

        def agree(masks, mode='circuit', bs=bs_test, r=ref):
            with masked(S.G, masks, mode, 'cpu'):
                return split_metrics(outputs(S.model, bs, task), [b for b, _ in bs], task, r)['agreement']
        for m in ['weight_grad', 'EAP', 'EAP-IG']:
            t0 = time.time()
            order = S.orders[score_key(m, task)]
            lo, hi = 10000, len(order)
            cache = {}

            def pred(k):
                if k not in cache:
                    cache[k] = agree(S.circuit(task, m, k).masks)
                return cache[k] >= 0.99
            profile = {k: None for k in np.linspace(lo, hi, 9).astype(int).tolist()}
            for k in profile:
                pred(k)
                profile[k] = cache[k]
            entry = {'profile': profile}
            if pred(lo) or not pred(hi):
                entry['note'] = f'no crossing: agreement {cache[lo]:.3f} at {lo}, {cache[hi]:.3f} at {hi}'
            else:
                k = first_true(pred, lo, hi)
                before, after = S.circuit(task, m, k - 1), S.circuit(task, m, k)
                delta = sorted(after.active - before.active)
                full_ablate = S.edge_masks(delta)
                if k - 1 not in cache:
                    cache[k - 1] = agree(before.masks)
                entry.update({'k': k, 'agree_before': cache[k - 1], 'agree_after': cache[k],
                              'delta': [{'edge': list(e), 'weight': S.G.edges[e]['weight'],
                                         'rank_weight': S.rank(task, 'weight').get(e)} for e in delta],
                              'full_model_without_delta': {'test_agreement': agree(full_ablate, 'ablate'),
                                                           'val_agreement': agree(full_ablate, 'ablate', bs_val,
                                                                                  ref_val)}})
            out[f'seed{seed}|{m}'] = entry
            print(f"[testgap] seed {seed} {m}: profile {[round(v, 3) for v in profile.values()]}; k={entry.get('k')} "
                  f"delta {[(short(d['edge'][0]), short(d['edge'][1])) for d in entry.get('delta', [])]} "
                  f"{entry.get('full_model_without_delta')} ({time.time() - t0:.0f}s)", flush=True)
    res['testgap'] = out


def stage_gate(res, args):
    '''For the test-gap edges found by `testgap` (edge_attr.j -> message unit u): how often the unit is active on
    direction-j messages (edge_attr.j = 1) and on the others, with the edge and without it, and how many of the
    direction-j instances have a nonzero gradient of the LCS loss at the unit (why the gradient scores vanish).'''
    task, out = 'lcs', {}
    for key, e in res['testgap'].items():
        seed = int(key.split('|')[0][len('seed'):])
        for d in e.get('delta', []):
            (src, tgt) = d['edge']
            if not (src.startswith('edge_attr.') and short(tgt).startswith('msg0.')):
                continue
            k = f'seed{seed}|{src}->{short(tgt)}'
            if k in out:
                continue
            model = load_model(CHOSEN, seed, DEVICE)
            lin = model.processor.layers[0].message_mlp.lins[0]
            j, u = int(src.split('.')[-1]), int(tgt.split('.')[-1])
            col = lin.weight.shape[1] - 3 + j
            w = float(lin.weight.data[u, col])
            row = {'weight': w}
            for split in ['val', 'test']:
                data = load_split(split)
                for gate in [True, False]:
                    lin.weight.data[u, col] = w if gate else 0.0
                    n = {'dir': 0, 'dir_active': 0, 'dir_active_grad': 0, 'other': 0, 'other_active': 0}
                    for dd in data:
                        outs = []

                        def hook(mod, inp, o):
                            o.retain_grad()
                            outs.append((o, inp[0][:, -3 + j].detach() == 1))
                        h = lin.register_forward_hook(hook)
                        y = model(dd, task).flatten()
                        h.remove()
                        ((y - dd[f'H_{task}']) ** 2).sum().backward()
                        for o, dirj in outs:
                            act = o[:, u].detach() > 0
                            n['dir'] += int(dirj.sum())
                            n['dir_active'] += int((dirj & act).sum())
                            n['dir_active_grad'] += int((dirj & act & (o.grad[:, u] != 0)).sum())
                            n['other'] += int((~dirj).sum())
                            n['other_active'] += int((~dirj & act).sum())
                        model.zero_grad(set_to_none=True)
                    row[f"{split}_{'with' if gate else 'without'}_edge"] = n
                lin.weight.data[u, col] = w
            out[k] = row
            print(f'[gate] {k}: {row}', flush=True)
    res['gate'] = out


# ------------------------------------------------------------------------------------------------------- report
def stage_report(res, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_multitask_circuits import LABEL, STYLE
    TITLES = {'lcs': 'LCS', 'sw': 'SW', 'nw': 'NW'}
    ch = res['characterize']
    L = ['# OOD blow-up: what the circuits show (seed 0, decayed checkpoints, zero corruption)', '',
         'Generated by `diagnose_blowup_multitask.py`; numbers in `metrics/multitask_blowup_seed0.json`. A test pair '
         'is *blown* when max|pred - H| exceeds the largest |H| of the task on the 100 test pairs (the bound); a '
         f'*blow-up case* is a (config, task) whose worst pair exceeds {RUNAWAY} x the bound.', '',
         '## Blown test pairs', '',
         '| config | sparsity | task | test MSE | blown pairs | their steps (min-max) | worst error | val max |h| | '
         'onset step | growth / step | growing units |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for c in CONFIGS:
        for t in TASKS:
            x = ch[c]['tasks'][t]
            if x['n_blown'] == 0 and t != 'lcs':
                continue
            st = f"{min(x['blown_steps'])}-{max(x['blown_steps'])}" if x['blown_steps'] else '-'
            g = f"{x['growth_per_step']:.2f}" if x['growth_per_step'] else '-'
            L.append(f"| {c} | {ch[c]['sparsity']:.3f} | {TITLES[t]} | {x['test_mse']:.3g} | {x['n_blown']} | {st} | "
                     f"{x['worst_err']:.3g}{' **(case)**' if x['case'] else ''} | {x['val_max_h']:.3g} | "
                     f"{x['onset_step'] or '-'} | {g} | {x['growing_units'][:6]} |")
    x0 = ch[CONFIGS[0]]['tasks']['lcs']
    L += ['', f"Test pairs take {x0['min_steps_test']}-{max(num_steps(d) for d in load_split('test'))} recurrent "
          f"steps; val pairs at most {x0['max_steps_val']}. Rows with no blown pair are listed for LCS only.", '']
    if 'gains' in res:
        L += ['## Large-|h| growth factor of the processor step (weights only, all decayed seed-0 configs)', '',
              '| config | sparsity | self | hop | front | uniform | max | test MSE LCS / SW / NW |', '|---|---|---|---|---|---|---|---|']
        for c, x in sorted(res['gains'].items(), key=lambda kv: -max(v['gain'] for v in kv[1]['gains'].values())):
            g = x['gains']
            L.append(f"| {c} | {x['sparsity']:.3f} | " + ' | '.join(f"{g[k]['gain']:.3f}" for k in g) +
                     f" | **{max(v['gain'] for v in g.values()):.3f}** | " +
                     ' / '.join(f"{x['test_mse'][t]:.3g}" for t in TASKS) + ' |')
        L.append('')
    if 'circuits' in res:
        L += ['## Circuits on the blown pairs', '',
              'Largest error on the case\'s blown pairs for the circuit at the smallest K with val agreement >= 0.99, '
              'and the bisection of the greedy order: the edges whose addition starts the runaway '
              f'(error > {RUNAWAY} x bound from that prefix on the grid).', '',
              '| case | method | K (val >= 0.99) | its worst error | runaway from grid K | bisection k | edges added at k |',
              '|---|---|---|---|---|---|---|']
        for key, ms in res['circuits'].items():
            for m, e in ms.items():
                b = e.get('bisect', {})
                edges = ', '.join(f"{short(d['edge'][0])}->{short(d['edge'][1])} ({d['weight']:.3f})"
                                  for d in b.get('delta', [])) or b.get('note', '-')
                q = res.get('k99', {}).get(key, {}).get(m, {})
                err = f"{q['k99_err']:.3g}" if q.get('k99_err') is not None else '-'
                L.append(f"| {key.replace('|', ' ')} | {LABEL[m]} | {q.get('k99_val', '?')} | {err}"
                         f"{' (runaway)' if q.get('k99_runs_away') else ''} | {b.get('k_hi', '-')} | {b.get('k', '-')} | {edges} |")
        L.append('')
    if 'ablate' in res:
        L += ['## Ablating the runaway edges from the full model', '']
        for key, e in res['ablate'].items():
            L.append(f"### {key.replace('|', ', ')}")
            s = e.get('set')
            if not s:
                L += [e.get('note', '-'), '']
                continue
            c, t = key.split('|')
            L += [f"{len(s['edges'])} edge(s) found by attribution of log(squared error on the blown pairs) and "
                  f"pruned; blown pairs after ablation: {s['n_blown_after']} (all tasks: {s['blown_after_all_tasks']}).", '',
                  '| edge | weight | rank W / WG / EAP / EAP-IG | in val-0.99 circuit (W / WG / EAP / EAP-IG) | '
                  'target active: val / blown pairs |', '|---|---|---|---|---|']
            q = res.get('k99', {}).get(key, {})
            for n_e, d in enumerate(s['edges']):
                act = (f"{d['target_active_val']:.3f} / {d['target_active_blown']:.3f}"
                       if 'target_active_val' in d else '-')
                inc = ' / '.join(('y' if q[m]['set_in_circuit'][n_e] else 'n') if m in q else '?' for m in METHODS)
                L.append(f"| {short(d['edge'][0])} -> {short(d['edge'][1])} | {d['weight']:.3f} | " +
                         ' / '.join(str(d['rank'][m]) for m in METHODS) + f' | {inc} | {act} |')
            L += ['', '| split | ' + ' | '.join(TITLES[x] for x in TASKS) + ' |', '|---|---|---|---|']
            for split in ['val', 'test']:
                L.append(f'| {split} agreement with the unablated model | ' +
                         ' | '.join(f"{s[split][x]['agreement']:.4f}" for x in TASKS) + ' |')
                L.append(f'| {split} MSE vs H after ablation | ' + ' | '.join(f"{s[split][x]['mse']:.3g}" for x in TASKS) + ' |')
            gb, ga = s['gains_before'], s['gains_after']
            L += ['', 'Growth factors before -> after: ' + ', '.join(
                f"{k} {gb[k]['gain']:.3f} -> {ga[k]['gain']:.3f}" for k in gb) + '.', '']
            bs = e.get('bisection_set')
            if bs:
                L += [f"Bisection edges of all methods together ({len(bs['edges'])}): blown pairs after ablating them "
                      f"{bs['n_blown_after']}; val agreement " +
                      ' / '.join(f"{bs['val'][x]['agreement']:.4f}" for x in TASKS) + '.', '']
    if 'safe' in res:
        L += ['## Can the blow-up be removed without changing val? (val-constrained search)', '',
              'Candidates: the top edges by attribution; only those whose removal alone keeps val agreement >= 0.99 on '
              'all three tasks are used, added greedily while it stays >= 0.99. Ranks are W / WG / EAP / EAP-IG '
              'positions in the task\'s greedy order (0 = first).', '',
              '| case | candidates kept val alone | edges removed | worst error before -> after (bound) | '
              'lowest val agreement after (3 tasks) | blown pairs after |', '|---|---|---|---|---|---|']
        for key, e in res['safe'].items():
            c, t = key.split('|')
            s = e.get('set', {})
            q = res.get('k99', {}).get(key, {})
            edges = ', '.join(
                f"{short(d['edge'][0])}->{short(d['edge'][1])} (w {d['weight']:.3f}; rank " +
                ' / '.join(str(d['rank'][m]) for m in METHODS) + '; in val-0.99 circuit ' +
                ' / '.join(('y' if q[m]['safe_in_circuit'][n] else 'n') if m in q else '?' for m in METHODS) + ')'
                for n, d in enumerate(s.get('edges', []))) or '-'
            L.append(f"| {key.replace('|', ' ')} | {e['n_safe']} / {e['n_cand']} | {edges} | {e['worst_err_before']:.3g} -> "
                     f"{e['worst_err_after']:.3g} ({ch[c]['tasks'][t]['bound']:.0f}) | {e['val_agreement_after']:.4f} | "
                     f"{s.get('n_blown_after', ch[c]['tasks'][t]['n_blown'])} |")
        L.append('')
    if 'testgap' in res:
        L += ['## The chosen model\'s LCS test gap (seeds 0, 1)', '',
              'Test agreement of the circuit along each order from K = 10000 to the full graph, the first prefix '
              'reaching 0.99, the edges added there, and the full model with those edges removed.', '',
              '| seed / method | test agreement, K = 10000 ... full | k | edges added | full model without them: test / val agreement |',
              '|---|---|---|---|---|']
        for key, e in res['testgap'].items():
            edges = ', '.join(f"{short(d['edge'][0])}->{short(d['edge'][1])} ({d['weight']:.3f}, W rank {d['rank_weight']})"
                              for d in e.get('delta', [])) or e.get('note', '-')
            fm = e.get('full_model_without_delta')
            fm_txt = f"{fm['test_agreement']:.3f} / {fm['val_agreement']:.4f}" if fm else '-'
            prof = ' '.join(f'{v:.2f}' for v in e['profile'].values())
            L.append(f"| {key.replace('|', ' ')} | {prof} | {e.get('k', '-')} | {edges} | {fm_txt} |")
        L.append('')
    if 'gate' in res:
        L += ['The edges are gates from a DP-direction feature onto a message unit. Activity of that unit on LCS messages '
              'of that direction (edge_attr.j = 1), with and without the gate, and how many active instances have a '
              'nonzero gradient of the LCS loss at the unit:', '',
              '| gate | weight | split | direction-j messages | active with gate (nonzero grad) | active without gate | '
              'other messages active (with gate) |', '|---|---|---|---|---|---|---|']
        for k, g in res['gate'].items():
            for split in ['val', 'test']:
                a, b = g[f'{split}_with_edge'], g[f'{split}_without_edge']
                L.append(f"| {k.replace('|', ' ')} | {g['weight']:.3f} | {split} | {a['dir']} | {a['dir_active']} "
                         f"({a['dir_active_grad']}) | {b['dir_active']} ({b['dir_active'] / max(b['dir'], 1):.1%}) | "
                         f"{a['other_active'] / max(a['other'], 1):.1%} |")
        L.append('')
    md = p('results', 'multitask_blowup.md')
    open(md, 'w').write('\n'.join(L))
    print('\n'.join(L))

    plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})
    cs = cases(res)
    if cs:  # traces
        fig, axes = plt.subplots(1, len(cs), figsize=(3.6 * len(cs), 3.2), squeeze=False, constrained_layout=True)
        for ax, (c, t) in zip(axes[0], cs):
            x = ch[c]['tasks'][t]
            ax.semilogy(range(1, len(x['trace_max']) + 1), x['trace_max'], color='C3', lw=1.8, label=c.replace('_decay', ''))
            y = ch[CHOSEN]['tasks'][t]
            ax.semilogy(range(1, len(y['trace_max']) + 1), y['trace_max'], color='0.4', lw=1.2, ls='--',
                        label=f'{CHOSEN.replace("_decay", "")} (its worst pair)')
            ax.axhline(x['val_max_h'], color='C3', lw=0.8, ls=':')
            ax.axvline(x['max_steps_val'], color='0.6', lw=0.8, ls=':')
            ax.set_title(f"{c.replace('_decay', '')}\n{TITLES[t]}, test pair {x['worst']}", fontsize=10)
            ax.set_xlabel('recurrent step')
            ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel('max |h| over cells')
        axes[0, 0].legend(fontsize=8, frameon=False)
        for ext in ['png', 'pdf']:
            fig.savefig(p('figures', f'multitask_blowup_traces.{ext}'), dpi=200, bbox_inches='tight')
    if 'circuits' in res and cs:
        fig, axes = plt.subplots(1, len(cs), figsize=(3.6 * len(cs), 3.2), squeeze=False, sharey=True,
                                 constrained_layout=True)
        for ax, (c, t) in zip(axes[0], cs):
            ms = res['circuits'][f'{c}|{t}']
            bound = ch[c]['tasks'][t]['bound']
            for m in METHODS:
                color, ls, marker = STYLE[m]
                ks = sorted(int(k) for k in ms[m]['curve'])
                ax.loglog(ks, [ms[m]['curve'][str(k)] if str(k) in ms[m]['curve'] else ms[m]['curve'][k] for k in ks],
                          color=color, ls=ls, marker=marker, ms=3, lw=1.3, label=LABEL[m])
                kv = res.get('k99', {}).get(f'{c}|{t}', {}).get(m, {}).get('k99_val')
                if kv:
                    ax.axvline(kv, color=color, lw=0.8, ls=':')
            ax.axhline(bound, color='0.5', lw=0.8, ls='--')
            ax.axhline(RUNAWAY * bound, color='0.3', lw=0.8, ls='-.')
            ax.set_title(f"{c.replace('_decay', '')}\n{TITLES[t]}", fontsize=10)
            ax.set_xlabel('K')
            ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel('worst error on the blown pairs')
        axes[0, -1].legend(fontsize=8, frameon=False)
        for ext in ['png', 'pdf']:
            fig.savefig(p('figures', f'multitask_blowup_circuits.{ext}'), dpi=200, bbox_inches='tight')
    print(f'wrote {md} and figures/multitask_blowup_{{traces,circuits}}.{{png,pdf}}')


STAGES = {'characterize': stage_characterize, 'gains': stage_gains, 'circuits': stage_circuits,
          'ablate': stage_ablate, 'safe': stage_safe, 'k99': stage_k99, 'testgap': stage_testgap,
          'gate': stage_gate, 'report': stage_report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', nargs='+', default=list(STAGES), choices=list(STAGES))
    ap.add_argument('--redo', action='store_true', help='rerun stages that are already in the results file')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--n_cand', type=int, default=60, help='safe: candidate edges (top attribution)')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for s in args.stages:
        if s != 'report' and s in res and not args.redo:
            print(f'{s}: cached in {OUT}')
            continue
        STAGES[s](res, args)
        if s != 'report':
            json.dump(res, open(OUT, 'w'), indent=1, default=float)
            res = json.load(open(OUT))  # same types as a later cached run (string keys)
    print('done')


if __name__ == '__main__':
    main()
