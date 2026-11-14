'''
Does EAP-IG beat Weight at diagnosing the out-of-distribution blow-ups? (user, 2026-11-11; README "Configs and
choices" -> "Diagnosing the blow-ups with circuits on the blown pairs").

Configs: the decayed seed-0 checkpoints of the configs that pass "val MSE <= 5x baseline + mean test acc" but fail the
10x test-MSE cap (metrics/multitask_decay_selection_seed0.json). A test pair is *blown* for a task when its largest cell
error max|pred - H| exceeds the largest |H| of that task on test pairs 0-99 (as in diagnose_blowup_multitask.py).

Circuits are found ON THE BLOWN PAIRS and then ABLATED from the full model. A circuit *diagnoses* a case (config, task)
when, with its edges zeroed, no blown pair is left (scoring and held-out pairs) and val agreement with the full model
stays >= 0.99 on all three tasks (the processor is shared).

Stages (per --config; caches and rows in new files, nothing existing is overwritten):
  characterize  blown pairs among test 0-99 (scoring set) and test 100-199 (held out, never used before); the
                recomputed test MSE on 0-99 must match the checkpoint's history.json
  score         weight_grad / EAP / EAP-IG (20 steps) on the scoring blown pairs against zero-corrupted copies (x and
                edge_attr zeroed, as generate_corrupted_data.zero_from_clean), same loss and |.| after summing as the
                in-distribution circuits -> scored/multitask_blowup_<cfg>_seed0_zero.pt; heap-greedy orders (plus
                plain |w|, which does not depend on data) -> orders/multitask_blowup_<cfg>_seed0_zero.pt
  evaluate      per case, method and K: the pruned greedy circuit is ablated (weights zeroed, masked(..., 'ablate'));
                blown pairs left (scoring / held out), val agreement / acc / MSE on all tasks, test agreement / acc on
                the test 0-199 pairs not blown for that task -> results/multitask_blowup_circuits_<cfg>_seed0.jsonl
  contrast      fallback (user: "Start with blown pairs only. If it doesn't work, move to blown+contrastive"): only
                for cases where no method diagnoses with the blown-pair scores. Score s_blown/sum - s_ID/sum (signed
                order, edges that matter more for the blow-up than in distribution first); ID scores from the
                in-distribution scoring (128 training pairs, zero corruption). Weight has no contrastive form.
  report        (--report, all configs) results/multitask_blowup_circuits.md, figures/multitask_blowup_circuits_ablation

    python blowup_circuits_multitask.py --config lam0.0001_a0.5_wb [--stages characterize score evaluate contrast]
    python blowup_circuits_multitask.py --report
'''
import argparse
import json
import math
import os
import time

import torch

from diagnose_blowup_multitask import batches, max_abs_H, outputs, pair_errors, short
from MultiTaskComputationGraph import KEEP, MultiTaskDPGNNComputationGraph, score_index, split_metrics
from incremental_circuits import EdgeIndex, IncrementalCircuit, greedy_order, masked
from model.MultiTaskDPGNN import num_steps
from run_multitask_circuits import TASKS, load_model, p, read_rows

SEED = 0
CONFIGS = ['lam3e-05_a0.25_wb', 'lam3e-05_a0.5_wb', 'lam0.0001_a0.5_wb', 'lam0.0001_a0.75_wb', 'lam0.0001_a0.25_wb',
           'lam0.0001_a0.75_wd0.001_wb', 'lam3e-05_a0.75_wb',
           # dense (lambda = 0) weight-decay model with an NW blow-up (user, 2026-11-11: "Try the blow-up diagnosis on
           # this model"); not decayed: the staged checkpoint of the weight-decay sweep is used as is
           'lam0_wd0.003_sel',
           # the original single-task Smith-Waterman DPGNN, full DP-table supervision, seed 2: the one of the five seeds
           # with a test blow-up (user, 2026-11-11: "Can the gradient-based methods fix the blowup there?")
           'sw_full_seed2',
           # the original single-task Needleman-Wunsch DPGNNs (watermelon checkpoints/dpgnn/nw, copied to
           # checkpoints/full_nw/), the two seeds of five with a test blow-up (user, 2026-11-11: "Can you also try the NW
           # model blow up? In case there is something specific to SW vs. NW")
           'nw_full_seed4', 'nw_full_seed1']
SINGLE = {'sw_full_seed2': {'checkpoint': 'checkpoints/full/seed_2/best_model.pt', 'tasks': ['sw'],
                            'reference': 'metrics/full_seed2_gap.json'},
          'nw_full_seed4': {'checkpoint': 'checkpoints/full_nw/seed_4/best_model.pt', 'tasks': ['nw'], 'reference': None},
          'nw_full_seed1': {'checkpoint': 'checkpoints/full_nw/seed_1/best_model.pt', 'tasks': ['nw'], 'reference': None}}
ALL_TASKS = list(TASKS)
METHODS = ['weight', 'weight_grad', 'EAP', 'EAP-IG']
SCORED = ['weight_grad', 'EAP', 'EAP-IG']
KS = [2, 3, 4, 6, 8, 12, 16, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000]
VAL_OK = 0.99
TASK_NAME = {'lcs': 'LCS', 'sw': 'SW', 'nw': 'NW'}
DEVICE = 'cpu'


def dec(config):
    '''Checkpoint folder: the decayed copy, or a staged weight-decay-sweep checkpoint (<cfg>_sel) as is.'''
    return config if config.endswith('_sel') or config in SINGLE else f'{config}_decay'


def reference_test(config):
    '''Test metrics of the checkpoint as recorded at training / staging time (test pairs 0-99).'''
    if config in SINGLE:  # the pilot's metrics of the checkpoint (first 100 test pairs); none recorded for NW
        ref = SINGLE[config]['reference']
        return {'sw': json.load(open(p(ref)))['model']['test']} if ref else None
    d = p('checkpoints', 'multitask', dec(config), f'seed_{SEED}')
    if config.endswith('_sel'):
        return json.load(open(os.path.join(d, 'selection.json')))['test']
    h = json.load(open(os.path.join(d, 'history.json')))
    return h['test'][h['best_epoch']]


def paths(config):
    tag = f'{dec(config)}_seed{SEED}'
    return {'info': p('metrics', 'multitask_blowup_circuits', f'{config}.json'),
            'scored': p('scored', f'multitask_blowup_{tag}_zero.pt'),
            'orders': p('orders', f'multitask_blowup_{tag}_zero.pt'),
            'rows': p('results', f'multitask_blowup_circuits_{tag}.jsonl'),
            'id_scored': p('scored', f'multitask_{tag}_zero.pt')}


def strip(d):
    return d.__class__(**{k: d[k] for k in KEEP})


def zeroed(d):
    z = strip(d)
    z.x = torch.zeros_like(d.x)
    z.edge_attr = torch.zeros_like(d.edge_attr)
    return z


def load_data():
    test = torch.load(p('data', 'test_alignments.pt'), weights_only=False)[:200]
    val = torch.load(p('data', 'val_alignments.pt'), weights_only=False)[:200]
    assert len(test) == 200 and len(val) == 200
    return test, val


def load_info(config):
    return json.load(open(paths(config)['info']))


def save_info(config, info):
    path = paths(config)['info']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        json.dump(info, f, indent=1)
    os.replace(path + '.tmp', path)


# ------------------------------------------------------------------------------------------------------- stages
def stage_characterize(config, test):
    model, _ = graph(config)
    hist = reference_test(config)
    bs = batches(test)
    info = {'config': config, 'checkpoint': dec(config), 'tasks': {}}
    for task in TASKS:
        bound = max_abs_H(test[:100], task)
        errs = pair_errors(model, bs, task)
        mse = sum(errs[i][1] for i in range(100)) / sum(errs[i][2] for i in range(100))
        if hist is not None:
            assert math.isclose(mse, hist[task]['mse'], rel_tol=1e-3, abs_tol=1e-6), (config, task, mse, hist[task]['mse'])
        blown = [i for i in range(200) if errs[i][0] > bound]
        info['tasks'][task] = {'bound': bound, 'test_mse_0_99': mse,
                               'scoring': [i for i in blown if i < 100], 'heldout': [i for i in blown if i >= 100],
                               'worst_scoring': max(errs[i][0] for i in range(100)),
                               'worst_heldout': max(errs[i][0] for i in range(100, 200))}
        t = info['tasks'][task]
        print(f"[characterize] {config} {task}: test MSE {mse:.3g} (history {hist[task]['mse'] if hist else float('nan'):.3g}); blown "
              f"{len(t['scoring'])} + {len(t['heldout'])} held out; worst {t['worst_scoring']:.3g} / "
              f"{t['worst_heldout']:.3g} (bound {bound:.0f})", flush=True)
    info['cases'] = [t for t in TASKS if info['tasks'][t]['scoring']]
    # the cases of diagnose_blowup_multitask.py must reproduce
    old = p('metrics', 'multitask_blowup_seed0.json')
    if os.path.exists(old):
        ch = json.load(open(old))['characterize'].get(dec(config), {}).get('tasks', {})
        for task, v in ch.items():
            assert v['blown'] == info['tasks'][task]['scoring'], (config, task, v['blown'])
    save_info(config, info)
    return info


class SingleTaskDPGNN(torch.nn.Module):
    '''A single-task (Smith-Waterman or Needleman-Wunsch) DPGNN (model/DPGNN.py) behind the MultiTaskDPGNN interface, so the same graph,
    scores, masks and stages apply. Its processor is the same DPLayer (layers.0.*); its decoder sits inside the
    processor but is not a graph module, so it stays unmasked, as the per-task decoders of the multi-task model.'''
    def __init__(self, path):
        super().__init__()
        from model.DPGNN import DPGNN
        self.m = DPGNN(5, 32, 32, 1, 3, 1)
        self.m.load_state_dict(torch.load(path, map_location=DEVICE))
        self.m.eval()
        self.processor = self.m.processor

    def embed(self, data, task):
        x = data.x.long()
        return torch.cat([self.m.embedding(x[:, 0]), self.m.embedding(x[:, 1])], dim=-1)

    def forward_from_embedding(self, x_emb, data, task, edge_attr=None):
        edge_attr = data.edge_attr if edge_attr is None else edge_attr
        return self.processor(x_emb, data.edge_index, edge_attr=edge_attr, recurrent_steps=num_steps(data))

    def forward(self, data, task):
        return self.forward_from_embedding(self.embed(data, task), data, task)


def graph(config):
    if config in SINGLE:
        model = SingleTaskDPGNN(p(SINGLE[config]['checkpoint']))
    else:
        model = load_model(dec(config), SEED, DEVICE)
    G = MultiTaskDPGNNComputationGraph(model)
    return model, G


def load_scores(G, path):
    saved = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    for (u, v), attrs in saved.items():
        G.edges[(u, v)].update(attrs)
    return saved


def save_scores(G, path, saved, key):
    for u, v, d in G.edges(data=True):
        saved.setdefault((u, v), {})[key] = d[key]
    bad = [e for e, a in saved.items() if not math.isfinite(a[key])]
    assert not bad, f'non-finite {key} scores on {len(bad)} edges'
    torch.save(saved, path + '.tmp')
    os.replace(path + '.tmp', path)


def stage_score(config, test, info, ig_steps=20):
    model, G = graph(config)
    P = paths(config)
    saved = load_scores(G, P['scored'])
    present = set(next(iter(saved.values())).keys()) if saved else set()
    for task in info['cases']:
        clean = [strip(test[i]) for i in info['tasks'][task]['scoring']]
        corrupted = [zeroed(test[i]) for i in info['tasks'][task]['scoring']]
        for m in SCORED:
            key = f'{m}_blown_{task}'
            if key in present:
                continue
            t0 = time.time()
            G.calculate_scores(task, clean, corrupted, which=m, key=key, abs_mode='after',
                               **({'steps': ig_steps} if m == 'EAP-IG' else {}))
            save_scores(G, P['scored'], saved, key)
            present.add(key)
            print(f'[score] {config} {key} on {len(clean)} blown pairs in {time.time() - t0:.0f}s', flush=True)
    keys = ['weight'] + [f'{m}_blown_{t}' for t in info['cases'] for m in SCORED]
    orders(G, P['orders'], keys)


def orders(G, path, keys, signed=()):
    '''Greedy orders (edge lists) for `keys`, cached as edge indices; keys in `signed` rank by the signed score.'''
    edges = list(G.edges)
    cached = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    missing = [k for k in keys if k not in cached]
    if missing:
        edge_id = {e: i for i, e in enumerate(edges)}
        for k in missing:
            cached[k] = torch.tensor([edge_id[e] for e in greedy_order(G, k, use_abs=k not in signed)],
                                     dtype=torch.int32)
        torch.save(cached, path + '.tmp')
        os.replace(path + '.tmp', path)
    return {k: [edges[i] for i in cached[k].tolist()] for k in keys}


def score_acc(outs, bs, task):
    '''Fraction of pairs whose score cell (NW: last cell; SW: argmax of H; LCS: last cell) is within 0.5 of H, i.e.
    whose alignment score rounds to the exact value (the targets are integers).'''
    ok, n = 0, 0
    for y, (batch, _) in zip(outs, bs):
        H = batch[f'H_{task}']
        for g in range(batch.num_graphs):
            lo, hi = int(batch.ptr[g]), int(batch.ptr[g + 1])
            i = score_index(H[lo:hi], task)
            ok += float((y[lo:hi][i] - H[lo:hi][i]).abs()) < 0.5
            n += 1
    return ok / n


class Evaluator:
    '''Ablated-model metrics for one config: blown pairs of each case, val (all tasks), unblown test (all tasks).'''
    def __init__(self, model, G, test, val, info):
        self.model, self.G, self.info = model, G, info
        self.bs_val = batches(val)
        self.blown = {t: {s: batches(test, info['tasks'][t][s]) for s in ('scoring', 'heldout')}
                      for t in info['cases']}
        self.bs_unblown = {}
        for t in TASKS:
            out = set(info['tasks'][t]['scoring']) | set(info['tasks'][t]['heldout'])
            self.bs_unblown[t] = batches(test, [i for i in range(200) if i not in out])
        self.ref_val = {t: outputs(model, self.bs_val, t) for t in TASKS}
        self.ref_test = {t: outputs(model, self.bs_unblown[t], t) for t in TASKS}
        # the full model's own val MSE vs ground truth: the reference of the MSE ceiling (user, 2026-11-11)
        self.base_val_mse = {t: split_metrics(self.ref_val[t], [b for b, _ in self.bs_val], t)['mse'] for t in TASKS}
        # and its val cell accuracy: the reference of the accuracy floor (user, 2026-11-11: "Try the stricter rule")
        self.base_val_acc = {t: split_metrics(self.ref_val[t], [b for b, _ in self.bs_val], t)['acc'] for t in TASKS}
        # and its val score-cell accuracy: the reference of the strict rule (user, 2026-11-11: "Confirm the strict test")
        self.base_val_score_acc = {t: score_acc(self.ref_val[t], self.bs_val, t) for t in TASKS}

    @torch.no_grad()
    def __call__(self, masks, task):
        row = {}
        with masked(self.G, masks, 'ablate', DEVICE):
            bound = self.info['tasks'][task]['bound']
            for s, bs in self.blown[task].items():
                if not bs:
                    row[s] = {'n': 0, 'n_blown': 0, 'worst': None}
                    continue
                e = pair_errors(self.model, bs, task)
                row[s] = {'n': len(e), 'n_blown': sum(v[0] > bound for v in e.values()),
                          'worst': max(v[0] for v in e.values())}
            row['val'], row['test_unblown'] = {}, {}
            for t in TASKS:
                yv = outputs(self.model, self.bs_val, t)
                row['val'][t] = {**split_metrics(yv, [b for b, _ in self.bs_val], t, self.ref_val[t]),
                                 'score_acc': score_acc(yv, self.bs_val, t)}
                yt = outputs(self.model, self.bs_unblown[t], t)
                row['test_unblown'][t] = {**split_metrics(yt, [b for b, _ in self.bs_unblown[t]], t, self.ref_test[t]),
                                          'score_acc': score_acc(yt, self.bs_unblown[t], t)}
        row['min_val_agreement'] = min(row['val'][t]['agreement'] for t in TASKS)
        row['max_val_mse_ratio'] = max(row['val'][t]['mse'] / self.base_val_mse[t] for t in TASKS)
        row['min_val_acc_gain'] = min(row['val'][t]['acc'] - self.base_val_acc[t] for t in TASKS)
        row['min_val_score_acc_gain'] = min(row['val'][t]['score_acc'] - self.base_val_score_acc[t] for t in TASKS)
        return row


def intact(row, ceiling=None, acc=False, strict=False):
    '''The val constraint: agreement >= VAL_OK on all tasks; with `ceiling`, val MSE <= ceiling x the full model's
    val MSE on all tasks; with `acc`, val cell accuracy >= the full model's on all tasks; with `strict`, val
    score-cell accuracy >= the full model's and val MSE <= the full model's, on all tasks.'''
    if strict:
        return row['min_val_score_acc_gain'] >= 0 and row['max_val_mse_ratio'] <= 1
    if acc:
        return row['min_val_acc_gain'] >= 0
    return row['max_val_mse_ratio'] <= ceiling if ceiling else row['min_val_agreement'] >= VAL_OK


def diagnoses(row, ceiling=None, acc=False, strict=False):
    '''No blown pair left, and the val constraint holds.'''
    return row['scoring']['n_blown'] == 0 and row['heldout']['n_blown'] == 0 and intact(row, ceiling, acc, strict)


def evaluate(config, test, val, info, ranking, methods_orders, cases):
    '''Ablate each method's greedy circuit at every K of the grid; resumable rows.'''
    P = paths(config)
    model, G = graph(config)
    E = EdgeIndex(G)
    ev = Evaluator(model, G, test, val, info)
    rows = read_rows(P['rows'])
    done = {(r['task'], r['method'], r['ranking'], r['K']) for r in rows}
    base = {'config': config, 'checkpoint': dec(config), 'seed': SEED, 'corruption': 'zero', 'ranking': ranking}
    with open(P['rows'], 'a') as out:
        for task in cases:
            if (task, 'none', ranking, 0) not in done:  # nothing ablated: must reproduce the full model
                r = {**base, 'task': task, 'method': 'none', 'K': 0, 'n_edges': 0, **ev(E.empty_masks(), task)}
                assert r['min_val_agreement'] == 1.0 and r['scoring']['n_blown'] == len(info['tasks'][task]['scoring'])
                assert r['heldout']['n_blown'] == len(info['tasks'][task]['heldout'])
                out.write(json.dumps(r) + '\n')
                out.flush()
            for m, order in methods_orders(task):
                c = IncrementalCircuit(G, order, E)
                low = 0
                for K in KS:
                    c.advance(K)
                    if (task, m, ranking, K) in done:
                        continue
                    t0 = time.time()
                    r = {**base, 'task': task, 'method': m, 'K': K, 'n_edges': c.n_edges, **ev(c.masks, task)}
                    out.write(json.dumps(r) + '\n')
                    out.flush()
                    print(f"[evaluate {ranking}] {config} {task} {m} K={K} ({c.n_edges} edges, {time.time() - t0:.0f}s): "
                          f"blown {r['scoring']['n_blown']}/{r['scoring']['n']} + {r['heldout']['n_blown']}/"
                          f"{r['heldout']['n']}, min val agreement {r['min_val_agreement']:.4f}"
                          + (' DIAGNOSES' if diagnoses(r) else ''), flush=True)
                    # stop once the ablated model is far from the full model on val at two consecutive Ks
                    low = low + 1 if r['min_val_agreement'] < 0.5 else 0
                    if low >= 2:
                        break
    # the weights are restored after every evaluation
    with torch.no_grad():
        assert all(torch.equal(a, b) for t in TASKS for a, b in zip(outputs(model, ev.bs_val, t), ev.ref_val[t]))


def stage_evaluate(config, test, val, info):
    model, G = graph(config)
    O = orders(G, paths(config)['orders'], ['weight'] + [f'{m}_blown_{t}' for t in info['cases'] for m in SCORED])
    evaluate(config, test, val, info, 'blown',
             lambda task: [(m, O['weight' if m == 'weight' else f'{m}_blown_{task}']) for m in METHODS], info['cases'])


def diagnosed_cases(config, ranking):
    rows = [r for r in read_rows(paths(config)['rows']) if r['ranking'] == ranking]
    return {r['task'] for r in rows if r['method'] != 'none' and diagnoses(r)}


def stage_contrast(config, test, val, info, ig_steps=20):
    done = diagnosed_cases(config, 'blown')
    cases = [t for t in info['cases'] if t not in done]
    info['contrast_cases'] = cases
    save_info(config, info)
    if not cases:
        print(f'[contrast] {config}: every case is diagnosed with the blown-pair scores; nothing to do', flush=True)
        return
    model, G = graph(config)
    P = paths(config)
    saved = load_scores(G, P['scored'])
    id_saved = torch.load(P['id_scored'], weights_only=False) if os.path.exists(P['id_scored']) else {}
    clean = corrupted = None
    keys = []
    for task in cases:
        for m in SCORED:
            id_key = f'{m}_{task}'
            if id_saved and id_key in next(iter(id_saved.values())):
                for (u, v), a in id_saved.items():  # read only
                    G.edges[(u, v)][f'{m}_id_{task}'] = a[id_key]
                src = os.path.relpath(P['id_scored'], p())
            elif f'{m}_id_{task}' not in G.edges[next(iter(G.edges))]:
                if clean is None:
                    clean = torch.load(p('data_clean', 'multitask_clean.pt'), weights_only=False)
                    corrupted = torch.load(p('data_corrupted', 'multitask_zero.pt'), weights_only=False)
                t0 = time.time()
                G.calculate_scores(task, clean, corrupted, which=m, key=f'{m}_id_{task}', abs_mode='after',
                                   **({'steps': ig_steps} if m == 'EAP-IG' else {}))
                save_scores(G, P['scored'], saved, f'{m}_id_{task}')
                src = 'computed'
                print(f'[contrast] {config} scored {m}_id_{task} in {time.time() - t0:.0f}s', flush=True)
            else:
                src = 'cached'
            b = {e: G.edges[e][f'{m}_blown_{task}'] for e in G.edges}
            i = {e: G.edges[e][f'{m}_id_{task}'] for e in G.edges}
            sb, si = sum(b.values()), sum(i.values())
            for e in G.edges:
                G.edges[e][f'{m}_contrast_{task}'] = b[e] / sb - i[e] / si
            keys.append(f'{m}_contrast_{task}')
            info.setdefault('id_scores', {})[f'{m}_{task}'] = src
    save_info(config, info)
    O = orders(G, P['orders'], keys, signed=set(keys))
    evaluate(config, test, val, info, 'contrast',
             lambda task: [(m, O[f'{m}_contrast_{task}']) for m in SCORED], cases)


# ------------------------------------------------------------------------------------------------ single edges
def identified_circuit(rows):
    '''The circuit a (case, ranking, method) identified: the first one that leaves no blown pair (scoring and held
    out), else the largest one evaluated.'''
    rs = sorted(rows, key=lambda r: r['K'])
    return next((r for r in rs if r['scoring']['n_blown'] == 0 and r['heldout']['n_blown'] == 0), rs[-1])


class FastEvaluator:
    '''Blown pairs (scoring, held out) of one case and val agreement on all tasks, for an ablated edge set.'''
    def __init__(self, ev, task):
        self.ev, self.task = ev, task
        self.bound = ev.info['tasks'][task]['bound']

    @torch.no_grad()
    def __call__(self, masks):
        ev = self.ev
        out = {}
        with masked(ev.G, masks, 'ablate', DEVICE):
            for s, bs in ev.blown[self.task].items():
                if not bs:
                    out[s] = {'n_blown': 0, 'log_err': 0.0, 'worst': None}
                    continue
                e = pair_errors(ev.model, bs, self.task)
                out[s] = {'n_blown': sum(v[0] > self.bound for v in e.values()),
                          'log_err': sum(math.log(max(v[0], 1e-12)) for v in e.values()),
                          'worst': max(v[0] for v in e.values())}
            ys = {t: outputs(ev.model, ev.bs_val, t) for t in TASKS}
            vm = {t: split_metrics(ys[t], [b for b, _ in ev.bs_val], t, ev.ref_val[t]) for t in TASKS}
            sa = {t: score_acc(ys[t], ev.bs_val, t) for t in TASKS}
        out['val'] = {t: vm[t]['agreement'] for t in TASKS}
        out['val_mse'] = {t: vm[t]['mse'] for t in TASKS}
        out['min_val_agreement'] = min(out['val'].values())
        out['max_val_mse_ratio'] = max(vm[t]['mse'] / ev.base_val_mse[t] for t in TASKS)
        out['val_acc'] = {t: vm[t]['acc'] for t in TASKS}
        out['min_val_acc_gain'] = min(vm[t]['acc'] - ev.base_val_acc[t] for t in TASKS)
        out['val_score_acc'] = sa
        out['min_val_score_acc_gain'] = min(sa[t] - ev.base_val_score_acc[t] for t in TASKS)
        return out


def single_path(config, ceiling=None, acc=False, strict=False):
    tag = 'strict_' if strict else 'accge_' if acc else f'mse{ceiling:g}x_' if ceiling else ''
    return p('results', f'multitask_blowup_single_{tag}{dec(config)}_seed{SEED}.jsonl')


def stage_single(config, test, val, info, ceiling=None, acc=False, strict=False):
    '''Single-edge ablation restricted to the identified circuits (user, 2026-11-11: "Try the single-edge ablation,
    but only pick edges from the identified circuits"; "Wouldn't ablating in the method's order find the edge
    faster?").

    Per case, ranking (blown / contrast) and method: walk the edges of its identified circuit in the method's own
    order, ablating each on top of the edges kept so far. An edge is kept when val agreement stays >= 0.99 on all
    tasks and the blow-up on the scoring pairs shrinks (fewer blown pairs, else a smaller sum of log worst errors);
    stop as soon as no scoring pair is blown. n_tried = edges tried until then (the cost of the ranking). The held-out
    blown pairs are not used for the selection. Every step is logged; the final set gets the full evaluation.

    With `ceiling` (user, 2026-11-11: "Try an MSE ceiling"): an edge is kept when val MSE vs ground truth stays
    <= ceiling x the full model's val MSE on all tasks, instead of val agreement >= VAL_OK; the set diagnoses under the
    same ceiling. Rows go to results/multitask_blowup_single_mse<c>x_<cfg>_seed0.jsonl.
    With `acc` (user, 2026-11-11: "Try the stricter rule"): val cell accuracy vs ground truth >= the full model's on
    all tasks instead. Rows go to results/multitask_blowup_single_accge_<cfg>_seed0.jsonl.
    With `strict` (user, 2026-11-11: "Confirm the strict test"): val score-cell accuracy >= the full model's and val
    MSE <= the full model's, on all tasks. Rows go to results/multitask_blowup_single_strict_<cfg>_seed0.jsonl.'''
    P = paths(config)
    out_path = single_path(config, ceiling, acc, strict)
    rows = [r for r in read_rows(P['rows']) if r['method'] != 'none']
    done = read_rows(out_path)
    sets_done = {(r['task'], r['ranking'], r['method']) for r in done if r['type'] == 'set'}
    model, G = graph(config)
    E = EdgeIndex(G)
    edges = list(G.edges)
    cached = torch.load(P['orders'], weights_only=False)
    ev = Evaluator(model, G, test, val, info)

    def edge_masks(es):
        m = E.empty_masks()
        for e in es:
            name, i, j = E.entries[e]
            m[name][i, j] = 1.0
        return m
    base = {'config': config, 'checkpoint': dec(config), 'seed': SEED, 'corruption': 'zero'}
    with open(out_path, 'a') as out:
        for task in info['cases']:
            fast = FastEvaluator(ev, task)
            full0 = fast(E.empty_masks())
            obj0 = (full0['scoring']['n_blown'], full0['scoring']['log_err'])
            for ranking in ('blown', 'contrast'):
                for m in METHODS:
                    rs = [r for r in rows if r['task'] == task and r['ranking'] == ranking and r['method'] == m]
                    if not rs or (task, ranking, m) in sets_done:
                        continue
                    t0 = time.time()
                    target = identified_circuit(rs)
                    key = 'weight' if m == 'weight' else f'{m}_{ranking}_{task}'
                    order = [edges[i] for i in cached[key].tolist()]
                    circ = IncrementalCircuit(G, order, E).advance(target['K'])
                    assert circ.n_edges == target['n_edges'], (config, task, ranking, m, circ.n_edges, target['n_edges'])
                    pos = {e: r for r, e in enumerate(order)}
                    cands = sorted(circ.active, key=lambda e: pos[e])
                    chosen, cur, n_tried, n_val_ok = [], obj0, 0, 0
                    for e in cands:
                        n_tried += 1
                        r = fast(edge_masks(chosen + [e]))
                        obj = (r['scoring']['n_blown'], r['scoring']['log_err'])
                        ok = intact(r, ceiling, acc, strict)
                        n_val_ok += ok
                        kept = ok and obj < cur
                        out.write(json.dumps({'type': 'step', **base, 'task': task, 'ranking': ranking, 'method': m,
                                              'step': n_tried, 'edge': list(e), 'rank': pos[e] + 1,
                                              'weight': G.edges[e]['weight'], 'kept': kept, **r}) + '\n')
                        out.flush()
                        if kept:
                            chosen, cur = chosen + [e], obj
                            if cur[0] == 0:
                                break
                    s = {'type': 'set', **base, 'task': task, 'ranking': ranking, 'method': m, 'ceiling': ceiling, 'acc_floor': acc, 'strict': strict,
                         'circuit_K': target['K'], 'circuit_edges': len(cands), 'circuit_fixes_all':
                         target['scoring']['n_blown'] == 0 and target['heldout']['n_blown'] == 0,
                         'n_tried': n_tried, 'n_val_ok': n_val_ok,
                         'edges': [list(e) for e in chosen], 'ranks': [pos[e] + 1 for e in chosen],
                         'weights': [G.edges[e]['weight'] for e in chosen],
                         **(ev(edge_masks(chosen), task) if chosen else ev(E.empty_masks(), task))}
                    s['diagnoses'] = diagnoses(s, ceiling, acc, strict) if chosen else False
                    out.write(json.dumps(s) + '\n')
                    out.flush()
                    print(f"[single] {config} {task} {ranking} {m}: circuit {len(cands)} edges, tried {n_tried} "
                          f"({n_val_ok} within the val constraint{' score acc >= full, MSE <= 1x' if strict else ' acc >= full' if acc else f' MSE <= {ceiling:g}x' if ceiling else ''}); "
                          f"set {[(short(a), short(b)) for a, b in chosen]} -> blown {s['scoring']['n_blown']}/"
                          f"{s['scoring']['n']} + {s['heldout']['n_blown']}/{s['heldout']['n']}, min val agreement "
                          f"{s['min_val_agreement']:.4f}, max val MSE ratio {s['max_val_mse_ratio']:.2f}, "
                          f"min val acc gain {s['min_val_acc_gain']:+.4f}, "
                          f"min val score acc gain {s['min_val_score_acc_gain']:+.4f}"
                          + (' DIAGNOSES' if s['diagnoses'] else '')
                          + f' ({time.time() - t0:.0f}s)', flush=True)


# ------------------------------------------------------------------------------------------------------- report
def summarize_case(rows, n_scoring, n_heldout):
    '''Per method: smallest diagnosing circuit, or the trade-off.'''
    out = {}
    n_all = n_scoring + n_heldout
    for m in sorted({r['method'] for r in rows} - {'none'}, key=lambda m: METHODS.index(m)):
        rs = sorted([r for r in rows if r['method'] == m], key=lambda r: r['K'])
        fixed = lambda r: 1 - (r['scoring']['n_blown'] + r['heldout']['n_blown']) / n_all  # noqa: E731
        d = next((r for r in rs if diagnoses(r)), None)
        ok = [r for r in rs if r['min_val_agreement'] >= VAL_OK]
        best = max(ok, key=lambda r: (fixed(r), -r['K']), default=None)
        all_fixed = next((r for r in rs if r['scoring']['n_blown'] == 0 and r['heldout']['n_blown'] == 0), None)
        out[m] = {
            'diagnosed': d is not None,
            'K': d['K'] if d else None, 'n_edges': d['n_edges'] if d else None,
            'val_at': d['min_val_agreement'] if d else None,
            'unblown_test_at': ({t: v['agreement'] for t, v in d['test_unblown'].items()} if d else None),
            'best_fixed_val_ok': fixed(best) if best else 0.0, 'best_fixed_val_ok_edges': best['n_edges'] if best else None,
            'best_fixed_scoring': (1 - best['scoring']['n_blown'] / n_scoring) if best else 0.0,
            'best_fixed_heldout': (1 - best['heldout']['n_blown'] / n_heldout) if best and n_heldout else None,
            'first_all_fixed_edges': all_fixed['n_edges'] if all_fixed else None,
            'first_all_fixed_val': all_fixed['min_val_agreement'] if all_fixed else None,
            'first_all_fixed_unblown_test': ({t: v['agreement'] for t, v in all_fixed['test_unblown'].items()}
                                             if all_fixed else None),
        }
    return out


def safe_edge_ranks(config, task, info):
    '''Ranks of the earlier val-preserving ablation edges (diagnose_blowup_multitask.py "safe") in each order.'''
    old = p('metrics', 'multitask_blowup_seed0.json')
    if not os.path.exists(old):
        return None
    entry = json.load(open(old)).get('safe', {}).get(f'{dec(config)}|{task}')
    if not entry or not entry.get('set'):
        return None
    edges = [tuple(d['edge']) if isinstance(d, dict) else tuple(d) for d in entry['set']['edges']]
    cached = torch.load(paths(config)['orders'], weights_only=False)
    model, G = graph(config)
    all_edges = list(G.edges)
    ranks = {}
    for m in METHODS:
        k = 'weight' if m == 'weight' else f'{m}_blown_{task}'
        if k in cached:
            pos = {all_edges[i]: r for r, i in enumerate(cached[k].tolist())}
            ranks[m] = [pos[e] + 1 for e in edges]
    return {'edges': [f'{short(u)} → {short(v)}' for u, v in edges], 'removed': entry['removed'], 'ranks': ranks}


def report():
    lines = ['# Diagnosing the OOD blow-ups with circuits on the blown pairs', '',
             'Seed 0, decayed checkpoints, zero corruption. For every case (config, task) the circuits are found on the '
             'blown test pairs among test 0-99 and ablated (weights zeroed) from the full model. *Diagnoses* = no blown '
             f'pair left among the scoring pairs (test 0-99) and the held-out pairs (test 100-199), and val agreement '
             f'with the full model >= {VAL_OK} on all three tasks. Weight is plain |w| (the same order for every case). '
             'Circuit sizes are edges after pruning.', '']
    summary, curves = {}, {}
    for config in CONFIGS:
        if not os.path.exists(paths(config)['info']):
            continue
        info = load_info(config)
        rows = read_rows(paths(config)['rows'])
        for task in info['cases']:
            ti = info['tasks'][task]
            for ranking in ('blown', 'contrast'):
                rs = [r for r in rows if r['task'] == task and r['ranking'] == ranking]
                if not [r for r in rs if r['method'] != 'none']:
                    continue
                summary[(config, task, ranking)] = summarize_case(rs, len(ti['scoring']), len(ti['heldout']))
                curves[(config, task, ranking)] = rs
    for ranking, title in (('blown', 'Blown-pair scores'), ('contrast', 'Contrastive scores (fallback)')):
        keys = [k for k in summary if k[2] == ranking]
        if not keys:
            continue
        lines += [f'## {title}', '', '### Diagnosed? (smallest circuit, edges; min val agreement)', '',
                  '| config | task | blown (scoring + held out) | ' + ' | '.join(METHODS) + ' |',
                  '|---|---|---|' + '---|' * len(METHODS)]
        for config, task, _ in keys:
            ti = load_info(config)['tasks'][task]
            s = summary[(config, task, ranking)]
            cells = []
            for m in METHODS:
                x = s.get(m)
                if x is None:
                    cells.append('(as blown)' if ranking == 'contrast' and m == 'weight' else '')
                elif x['diagnosed']:
                    cells.append(f"**yes**, {x['n_edges']} ({x['val_at']:.4f})")
                else:
                    cells.append('no')
            lines.append(f"| `{config}` | {TASK_NAME[task]} | {len(ti['scoring'])} + {len(ti['heldout'])} | "
                         + ' | '.join(cells) + ' |')
        lines += ['', '### Trade-off', '',
                  'Best fraction of blown pairs fixed (scoring / held out) by a circuit that keeps val agreement >= '
                  f'{VAL_OK} on all tasks, with its size; then the first circuit that fixes every blown pair: its size, '
                  'min val agreement, and agreement on the unblown test pairs (LCS / SW / NW).', '',
                  '| config | task | method | fixed with val ok | size | first all fixed: size | min val agr. | '
                  'unblown test agr. |', '|---|---|---|---|---|---|---|---|']
        for config, task, _ in keys:
            for m, x in summary[(config, task, ranking)].items():
                ho = '–' if x['best_fixed_heldout'] is None else f"{x['best_fixed_heldout']:.2f}"
                ub = x['first_all_fixed_unblown_test']
                lines.append(
                    f"| `{config}` | {TASK_NAME[task]} | {m} | {x['best_fixed_scoring']:.2f} / {ho} | "
                    f"{x['best_fixed_val_ok_edges'] if x['best_fixed_val_ok_edges'] is not None else '–'} | "
                    f"{x['first_all_fixed_edges'] if x['first_all_fixed_edges'] is not None else 'never'} | "
                    f"{'–' if x['first_all_fixed_val'] is None else format(x['first_all_fixed_val'], '.4f')} | "
                    f"{'–' if ub is None else ' / '.join(format(v, '.3f') for v in ub.values())} |")
        lines.append('')
    lines += ['## Earlier val-preserving ablation edges in the blown-pair orders', '',
              'Edges found by the constrained search of diagnose_blowup_multitask.py ("safe"); rank = position in each '
              'method\'s greedy order on the blown pairs (1 = first).', '',
              '| config | task | edges | removes the blow-up | ' + ' | '.join(METHODS) + ' |',
              '|---|---|---|---|' + '---|' * len(METHODS)]
    for config in CONFIGS:
        if not os.path.exists(paths(config)['info']):
            continue
        for task in load_info(config)['cases']:
            sr = safe_edge_ranks(config, task, load_info(config))
            if sr:
                lines.append(f"| `{config}` | {TASK_NAME[task]} | {', '.join(sr['edges'])} | {sr['removed']} | "
                             + ' | '.join(', '.join(map(str, sr['ranks'].get(m, []))) for m in METHODS) + ' |')
    lines += single_report_lines()
    os.makedirs(p('results'), exist_ok=True)
    with open(p('results', 'multitask_blowup_circuits.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(p('metrics', 'multitask_blowup_circuits', 'summary.json'), 'w') as f:
        json.dump({'|'.join(k): v for k, v in summary.items()}, f, indent=1)
    print('wrote results/multitask_blowup_circuits.md')
    plot(curves)


def single_report_lines():
    sets = []
    for config in CONFIGS:
        path = p('results', f'multitask_blowup_single_{dec(config)}_seed{SEED}.jsonl')
        sets += [r for r in read_rows(path) if r['type'] == 'set']
    if not sets:
        return []
    lines = ['', '## Single-edge ablation within the identified circuits', '',
             'Identified circuit = the first circuit of the method that leaves no blown pair (else the largest one '
             'evaluated). Its edges are walked in the method\'s own order, each ablated on top of the edges kept so far; '
             'an edge is kept when val agreement stays >= 0.99 on all tasks and the blow-up on the scoring pairs shrinks; '
             'the walk stops once no scoring pair is blown. Tried = edges tried until then (val ok = how many of those '
             'trials kept val >= 0.99). Held-out pairs are not used for the selection. Unblown test agreement: '
             'LCS / SW / NW.', '',
             '| config | task | ranking | method | circuit (fixes all?) | tried (val ok) | kept edges (rank) | blown left '
             '(scoring + held out) | min val agr. | unblown test agr. | diagnoses |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for s in sets:
        ub = s['test_unblown']
        lines.append(
            f"| `{s['config']}` | {TASK_NAME[s['task']]} | {s['ranking']} | {s['method']} | {s['circuit_edges']} "
            f"({'yes' if s['circuit_fixes_all'] else 'no'}) | {s['n_tried']} ({s['n_val_ok']}) | "
            f"{', '.join(f'{short(a)} → {short(b)} ({k})' for (a, b), k in zip(s['edges'], s['ranks'])) or '–'} | "
            f"{s['scoring']['n_blown']}/{s['scoring']['n']} + {s['heldout']['n_blown']}/{s['heldout']['n']} | "
            f"{s['min_val_agreement']:.4f} | {' / '.join(format(v['agreement'], '.3f') for v in ub.values())} | "
            f"{'**yes**' if s['diagnoses'] else 'no'} |")
    return lines


def plot(curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'weight': '#2a78d6', 'weight_grad': '#e1883a', 'EAP': '#8c62c6', 'EAP-IG': '#1fa37a'}
    keys = list(curves)
    if not keys:
        return
    ncol = 2
    nrow = math.ceil(len(keys) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.1 * nrow), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        config, task, ranking = key
        ti = load_info(config)['tasks'][task]
        for m in METHODS:
            rs = sorted([r for r in curves[key] if r['method'] == m and r['n_edges'] > 0], key=lambda r: r['n_edges'])
            if not rs:
                continue
            x = [r['n_edges'] for r in rs]
            ax.plot(x, [1 - r['scoring']['n_blown'] / max(1, len(ti['scoring'])) for r in rs], '-', color=colors[m],
                    lw=2, label=f'{m}: blown fixed')
            if ti['heldout']:
                ax.plot(x, [1 - r['heldout']['n_blown'] / len(ti['heldout']) for r in rs], '--', color=colors[m], lw=1.2)
            ax.plot(x, [r['min_val_agreement'] for r in rs], ':', color=colors[m], lw=1.5, marker='o', ms=3)
        ax.axhline(VAL_OK, color='#999999', lw=0.8)
        ax.set_xscale('log')
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{config} {TASK_NAME[task]}" + (' (contrastive)' if ranking == 'contrast' else ''), fontsize=9)
        ax.set_xlabel('ablated circuit size (edges)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis('off')
    handles = [plt.Line2D([], [], color=colors[m], lw=2) for m in METHODS]
    handles += [plt.Line2D([], [], color='#555555', ls=ls, lw=1.5) for ls in ('-', '--', ':')]
    fig.legend(handles, METHODS + ['blown fixed (scoring)', 'blown fixed (held out)', 'min val agreement'],
               loc='lower center', ncol=7, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(p('figures'), exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(p('figures', f'multitask_blowup_circuits_ablation.{ext}'), dpi=150)
    print('wrote figures/multitask_blowup_circuits_ablation.{png,pdf}')


CEILINGS = [1.0, 2.0, 5.0]


def report_mse():
    '''results/multitask_blowup_single_mse.md: the single-edge walk under the val agreement floor (>= VAL_OK) and
    under each val MSE ceiling, side by side (user, 2026-11-11: "Try an MSE ceiling").'''
    def short_e(e):
        return f'{short(e[0])} → {short(e[1])}'
    lines = ['# Single-edge walk: val agreement floor vs val MSE ceiling', '',
             'Walk as in results/multitask_blowup_circuits.md (edges of the identified circuit in the order of the method, '
             'each ablated on top of those kept; kept when the val constraint holds and the scoring blow-up shrinks; '
             'stop when no scoring pair is blown). Constraint: `agr` = val agreement with the full model >= '
             f'{VAL_OK} on all tasks; `mse<c>x` = val MSE vs ground truth <= c x the val MSE of the full model on all '
             'tasks; `acc` = val cell accuracy vs ground truth >= that of the full model on all tasks; `strict` = val '
             'score-cell accuracy >= that of the full model and val MSE <= 1x, on all tasks. A set diagnoses when no scoring or held-out pair is left blown and its own constraint holds. '
             'MSE ratio = max over tasks of val MSE / val MSE of the full model. Unblown test agr. = agreement with '
             'the full model on the test 0-199 pairs not blown for the task.', '']
    constraints = [('agr', None)] + [(f'mse{c:g}x', c) for c in CEILINGS] + [('acc', 'acc'), ('strict', 'strict')]
    table, fixed = [], {}
    for config in CONFIGS:
        info_path = paths(config)['info']
        if not os.path.exists(info_path):
            continue
        base_rows = [r for r in read_rows(paths(config)['rows']) if r['method'] == 'none']
        if not base_rows:
            continue
        base_mse = {t: v['mse'] for t, v in base_rows[0]['val'].items()}
        base_acc = {t: v['acc'] for t, v in base_rows[0]['val'].items()}
        sets = {}
        for name, c in constraints:
            path = (single_path(config, strict=True) if c == 'strict' else single_path(config, acc=True) if c == 'acc'
                    else single_path(config, c))
            if not os.path.exists(path):
                continue
            for r in read_rows(path):
                if r['type'] == 'set':
                    sets[(r['task'], r['ranking'], r['method'], name)] = r
        for task in load_info(config)['cases']:
            for ranking in ('blown', 'contrast'):
                for m in METHODS:
                    for name, c in constraints:
                        r = sets.get((task, ranking, m, name))
                        if r is None:
                            continue
                        ratio = max(r['val'][t]['mse'] / base_mse[t] for t in base_mse)
                        gain = min(r['val'][t]['acc'] - base_acc[t] for t in base_acc)
                        ok = r['edges'] and r['scoring']['n_blown'] == 0 and r['heldout']['n_blown'] == 0 and (
                            r['min_val_score_acc_gain'] >= 0 and ratio <= 1 if c == 'strict' else
                            gain >= 0 if c == 'acc' else ratio <= c if c else r['min_val_agreement'] >= VAL_OK)
                        if ok:
                            fixed.setdefault(name, {}).setdefault((config, task), []).append(f'{ranking} {m}')
                        table.append(f"| `{config}` | {TASK_NAME[task]} | {ranking} | {m} | {name} | "
                                     f"{r['n_tried']} ({r['n_val_ok']}) | {len(r['edges'])}: "
                                     f"{', '.join(short_e(e) for e in r['edges']) or '–'} | "
                                     f"{r['scoring']['n_blown']}/{r['scoring']['n']} + {r['heldout']['n_blown']}/"
                                     f"{r['heldout']['n']} | {r['min_val_agreement']:.4f} | {ratio:.2f} | {gain:+.3f} | "
                                     f"{r['test_unblown'][task]['agreement']:.3f} | {'**yes**' if ok else 'no'} |")
    lines += ['## Cases fixed', '', '| constraint | cases fixed | by |', '|---|---|---|']
    for name, _ in constraints:
        d = fixed.get(name, {})
        lines.append(f"| {name} | {len(d)} | " + '; '.join(f"`{k[0]}` {TASK_NAME[k[1]]}: {', '.join(v)}"
                                                         for k, v in d.items()) + ' |')
    lines += ['', '## All walks', '',
              '| config | task | ranking | method | constraint | tried (within constraint) | kept edges | '
              'blown left (scoring + held out) | min val agr. | max val MSE ratio | min val acc. gain | unblown test agr. | '
              'diagnoses |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|'] + table
    out = p('results', 'multitask_blowup_single_mse.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('wrote', out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', choices=CONFIGS)
    parser.add_argument('--stages', nargs='+', default=['characterize', 'score', 'evaluate', 'contrast'])
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--ceilings', type=float, nargs='+', default=None,
                        help="stage single: val MSE ceilings (x the full model's val MSE) instead of the agreement floor")
    parser.add_argument('--acc_floor', action='store_true',
                        help="stage single: val accuracy >= the full model's instead of the agreement floor")
    parser.add_argument('--strict', action='store_true',
                        help="stage single: val score-cell accuracy >= the full model's and val MSE <= 1x")
    parser.add_argument('--report_mse', action='store_true', help='report of the MSE-ceiling walks')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    global TASKS  # the single-task model has one task; every stage loops over TASKS
    TASKS = SINGLE[args.config]['tasks'] if args.config in SINGLE else ALL_TASKS
    if args.report:
        report()
        return
    if args.report_mse:
        report_mse()
        return
    if not args.config:
        parser.error('--config or --report')
    os.makedirs(p('results'), exist_ok=True)
    os.makedirs(p('scored'), exist_ok=True)
    os.makedirs(p('orders'), exist_ok=True)
    test, val = load_data()
    info = stage_characterize(args.config, test) if 'characterize' in args.stages else load_info(args.config)
    if not info['cases']:
        print(f'{args.config}: no blown pairs among test 0-99', flush=True)
        return
    if 'score' in args.stages:
        stage_score(args.config, test, info)
    if 'evaluate' in args.stages:
        stage_evaluate(args.config, test, val, info)
    if 'contrast' in args.stages:
        stage_contrast(args.config, test, val, info)
    if 'single' in args.stages:
        if args.strict:
            stage_single(args.config, test, val, info, strict=True)
        if args.acc_floor:
            stage_single(args.config, test, val, info, acc=True)
        for c in (args.ceilings or ([] if args.acc_floor or args.strict else [None])):
            stage_single(args.config, test, val, info, c)


if __name__ == '__main__':
    main()

