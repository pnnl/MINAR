'''
Outward hyperparameter search for the multi-task DPGNN with the elastic-net penalty on weights AND biases
(train_multitask_dpgnn.py --reg_bias), seed 0, followed by seeds 1-2 of the chosen configuration.

Grid: lambda in LAMS x l1_ratio alpha in ALPHAS (0 = L2 only, 1 = L1 only) x AdamW weight decay in WDS.
Neighbours are one grid step along one axis. The search starts at the old chosen configuration
(lambda=1e-4, alpha=0.5, wd=0) and its neighbours, and goes outward:

  - J(config) = (passes, processor sparsity |w|<1e-2 if it passes else mean test acc), compared as a tuple;
    `passes` is the sweep's selection criterion (summarize_multitask_sweep.passes) against the best
    lambda=0 baseline. Any passing config beats any failing one; among passing ones, sparser is better.
  - When a config finishes, it is compared with its parent (the config it was stepped from). If it is
    better (or it is the centre), its untried neighbours, except the step back, are queued; otherwise that
    direction stops.
  - Asynchronous pool, no rounds: at most --maxpar training jobs run at once and a free slot is refilled as
    soon as a job finishes, with the queued config whose parent has the best J (ties: the one continuing
    its parent's direction).
  - A slot that would otherwise idle (nothing queued, jobs still running) trains seeds 1-2 of the current
    best (at most 2 such jobs at a time). At the end, the best config is chosen and its seeds 1-2 are trained if not already.
  - At most --cap seed-0 configs are trained.

Resumable: a config whose history.json has all epochs is not retrained (it counts as finished at once).
Writes metrics/multitask_sweep_wb_seed0.json after every event and figures/multitask_sweep_wb.{pdf,png}.

    python sweep_multitask_bias.py --maxpar 8
    python sweep_multitask_bias.py --dry_run      # search-logic checks with simulated jobs, no training
'''
import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_multitask_dpgnn import config_name  # noqa: E402

LAMS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
WDS = [0.0, 1e-3, 1e-2, 1e-1]
CENTRE = (LAMS.index(1e-4), ALPHAS.index(0.5), WDS.index(0.0))
SHAPE = (len(LAMS), len(ALPHAS), len(WDS))
RULE = ('outward search from lam0.0001_a0.5 (bias penalty); best J = (passes, sparsity | mean test acc), where '
        'passes = within 0.5 pt of the baseline on every task (val) and >= baseline mean test acc')


def name(pt):
    li, ai, wi = pt
    return config_name(LAMS[li], ALPHAS[ai], WDS[wi], reg_bias=True)


def hyper(pt):
    li, ai, wi = pt
    return {'reg': LAMS[li], 'l1_ratio': ALPHAS[ai], 'weight_decay': WDS[wi]}


def neighbours(pt):
    out = []
    for axis in range(3):
        for step in (-1, 1):
            q = list(pt)
            q[axis] += step
            if 0 <= q[axis] < SHAPE[axis]:
                out.append(tuple(q))
    return out


def objective(row, passed):
    return (1, row['sparsity_1e-2']) if passed else (0, row['mean_test_acc'])


class Search:
    '''Search state, independent of how jobs are run (real subprocesses or the dry-run simulator).'''
    def __init__(self, cap):
        self.cap = cap
        self.parent = {CENTRE: None}        # every discovered point -> the point it was stepped from
        self.queue = [CENTRE] + [nb for nb in neighbours(CENTRE)]
        for nb in self.queue[1:]:
            self.parent[nb] = CENTRE
        self.launched = set()               # (point, seed)
        self.J = {}                         # finished seed-0 points
        self.rows = {}
        self.failed = []
        self.order = []                     # finished seed-0 points, in finish order
        self.decided = set()                # finished points compared with their (finished) parent
        self.capped = False
        self.trace = []

    def best(self):
        return max(self.J, key=lambda pt: self.J[pt]) if self.J else None

    def _priority(self, pt):
        par = self.parent[pt]
        if par is None:
            return (2,)
        pj = self.J.get(par)
        gp = self.parent.get(par)
        same_dir = gp is not None and tuple(a - b for a, b in zip(pt, par)) == tuple(a - b for a, b in zip(par, gp))
        return (1, pj if pj is not None else (-1, 0.0), same_dir)

    def next_job(self, n_running_search, n_running_seeds=0):
        '''Next (point, seed) to launch, or None, given the seed-0 and seed-1/2 jobs currently running.'''
        ready = [pt for pt in self.queue if self.parent[pt] is None or self.parent[pt] in self.J
                 or self.parent[pt] == CENTRE]
        n_search = sum(1 for _, s in self.launched if s == 0)
        if ready and n_search < self.cap:
            pt = max(ready, key=self._priority)
            self.queue.remove(pt)
            self.launched.add((pt, 0))
            return pt, 0
        if ready and n_search >= self.cap and not self.capped:
            self.capped = True
            self.trace.append({'event': 'cap', 'n_search': n_search, 'dropped': [name(p) for p in ready]})
        if n_running_search > 0 and n_running_seeds < 2:  # idle slot during the search: speculative seeds of the
            # current best, at most 2 running at a time so they don't hold slots the search will need
            b = self.best()
            if b is not None:
                for s in (1, 2):
                    if (b, s) not in self.launched:
                        self.launched.add((b, s))
                        return b, s
        return None

    def on_finish(self, pt, seed, row, passed):
        if seed != 0:
            self.trace.append({'event': 'finish', 'config': name(pt), 'seed': seed})
            return
        self.order.append(pt)
        if row is None:  # training failed: treated as worse than anything
            self.failed.append(name(pt))
            self.J[pt] = (-1, 0.0)
            self.trace.append({'event': 'failed', 'config': name(pt)})
        else:
            self.rows[pt] = {**row, 'passes': passed, 'parent': name(self.parent[pt]) if self.parent[pt] else None}
            self.J[pt] = objective(row, passed)
        # decide this point (if its parent has finished) and any finished children that waited for it
        todo = [pt] + [c for c in self.order if self.parent.get(c) == pt and c not in self.decided]
        for q in todo:
            par = self.parent[q]
            if q in self.decided or (par is not None and par not in self.J):
                continue
            self._decide(q)

    def _decide(self, pt):
        self.decided.add(pt)
        if pt not in self.rows:  # failed
            return
        par = self.parent[pt]
        better = par is None or self.J[pt] > self.J[par]
        expanded = []
        if better:
            for nb in neighbours(pt):
                if nb not in self.parent:
                    self.parent[nb] = pt
                    self.queue.append(nb)
                    expanded.append(name(nb))
        self.rows[pt]['better_than_parent'] = better
        self.trace.append({'event': 'finish', 'config': name(pt), 'seed': 0, 'parent': self.rows[pt]['parent'],
                           'passes': self.rows[pt]['passes'], 'J': list(self.J[pt]), 'better_than_parent': better,
                           'queued': expanded, 'best': name(self.best())})


# ---------------------------------------------------------------------------
# Real backend
# ---------------------------------------------------------------------------
def ckpt_dir(pt, seed):
    return os.path.join(HERE, 'checkpoints', 'multitask', name(pt), f'seed_{seed}')


def complete(pt, seed, epochs):
    d = ckpt_dir(pt, seed)
    try:
        with open(os.path.join(d, 'history.json')) as f:
            hist = json.load(f)
        return len(hist['val']) >= epochs and os.path.exists(os.path.join(d, 'best_model.pt'))
    except (OSError, json.JSONDecodeError, KeyError):
        return False


def launch(pt, seed, args):
    h = hyper(pt)
    cmd = [sys.executable, os.path.join(HERE, 'train_multitask_dpgnn.py'), '--seed', str(seed), '--reg', f"{h['reg']:g}",
           '--l1_ratio', f"{h['l1_ratio']:g}", '--weight_decay', f"{h['weight_decay']:g}", '--reg_bias',
           '--epochs', str(args.epochs)]
    os.makedirs(os.path.join(HERE, 'logs', 'multitask'), exist_ok=True)
    log = open(os.path.join(HERE, 'logs', 'multitask', f'train_{name(pt)}_seed{seed}.log'), 'w')
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE), log


def write_state(search, baseline, args, final=False):
    rows = [search.rows[pt] for pt in search.order if pt in search.rows]
    out = {'baseline': baseline['config'], 'baseline_row': baseline, 'grid': {'lam': LAMS, 'alpha': ALPHAS, 'wd': WDS},
           'rows': rows, 'trace': search.trace, 'best': name(search.best()) if search.best() else None,
           'capped': search.capped, 'failed': search.failed, 'rule': RULE}
    if final:
        out['chosen'] = out['best']
    os.makedirs(os.path.join(HERE, 'metrics'), exist_ok=True)
    path = os.path.join(HERE, 'metrics', 'multitask_sweep_wb_seed0.json')
    with open(path + '.tmp', 'w') as f:
        json.dump(out, f, indent=1)
    os.replace(path + '.tmp', path)
    return out


def plot(state):
    import matplotlib.pyplot as plt
    from summarize_multitask_sweep import TITLES
    from MultiTaskComputationGraph import TASKS
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e5e5e2', 'grid.linewidth': 0.6})
    rows, base = state['rows'], state['baseline_row']
    groups = sorted({(r['l1_ratio'], r['weight_decay']) for r in rows})
    colors = plt.get_cmap('tab10')
    fig, axes = plt.subplots(2, len(TASKS) + 1, figsize=(3 * (len(TASKS) + 1), 5.4), constrained_layout=True)
    panels = [[(lambda r, t=t: r['val'][t]['acc'], f'{TITLES[t]}: val acc') for t in TASKS] +
              [(lambda r: r['sparsity_1e-2'], 'Processor weights |w| < 1e-2')],
              [(lambda r, t=t: r['test'][t]['acc'], f'{TITLES[t]}: test acc (OOD)') for t in TASKS] +
              [(lambda r: r['mean_test_acc'], 'Mean test acc over tasks')]]
    for i, row_panels in enumerate(panels):
        for j, (fn, title) in enumerate(row_panels):
            ax = axes[i, j]
            for g, (a, wd) in enumerate(groups):
                rs = sorted([r for r in rows if (r['l1_ratio'], r['weight_decay']) == (a, wd)], key=lambda r: r['reg'])
                ax.plot([r['reg'] for r in rs], [fn(r) for r in rs], marker='o', ms=4, lw=1.5, color=colors(g % 10),
                        label=f'α={a:g}, wd={wd:g}')
                for r in rs:
                    if not r['passes']:
                        ax.plot(r['reg'], fn(r), marker='x', ms=6, color='#52514e', ls='none')
            ax.axhline(fn(base), color='#52514e', lw=1, ls='--', label=f"baseline {base['config']}")
            ax.set_xscale('log')
            ax.set_title(title)
            if i == 1:
                ax.set_xlabel('λ')
    axes[0, 0].legend(frameon=False, fontsize=6)
    fig.suptitle(f"Multi-task DPGNN, penalty on weights and biases (seed 0; x = fails the criterion); "
                 f"best: {state['best']}")
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(os.path.join(HERE, f'figures/multitask_sweep_wb.{ext}'), dpi=130)
    plt.close(fig)


def run(args):
    from summarize_multitask_sweep import evaluate_config, load_splits, passes
    splits = load_splits()
    bases = [evaluate_config(os.path.join(HERE, 'checkpoints', 'multitask', c, 'seed_0'), splits)
             for c in ['lam0_wd0', 'lam0_wd0.01']
             if os.path.exists(os.path.join(HERE, 'checkpoints', 'multitask', c, 'seed_0', 'best_model.pt'))]
    baseline = max(bases, key=lambda r: r['mean_val_acc'])
    print(f"baseline {baseline['config']}: mean test acc {baseline['mean_test_acc']:.4f}", flush=True)
    search = Search(args.cap)
    running = {}  # (pt, seed) -> (Popen, log file)

    def finish(pt, seed, ok):
        row, passed = None, False
        if ok and seed == 0:
            row = evaluate_config(ckpt_dir(pt, 0), splits)
            passed = passes(row, baseline)
        search.on_finish(pt, seed, row, passed)
        if seed == 0:
            r = search.rows.get(pt)
            msg = 'FAILED' if r is None else (f"{'pass' if passed else 'fail'} sparsity {r['sparsity_1e-2']:.3f} "
                                             f"mean test {r['mean_test_acc']:.4f}")
            print(f"[{time.strftime('%H:%M')}] {name(pt)}: {msg}; best {name(search.best())}; "
                  f"queued {len(search.queue)}; running {len(running)}", flush=True)
            state = write_state(search, baseline, args)
            plot(state)
        else:
            print(f"[{time.strftime('%H:%M')}] {name(pt)} seed {seed}: {'done' if ok else 'FAILED'}", flush=True)

    def fill():
        while len(running) < args.maxpar:
            job = search.next_job(sum(1 for _, s in running if s == 0), sum(1 for _, s in running if s > 0))
            if job is None:
                return
            pt, seed = job
            if complete(pt, seed, args.epochs):
                finish(pt, seed, True)  # resume: already trained
                continue
            running[job] = launch(pt, seed, args)
            print(f"[{time.strftime('%H:%M')}] launched {name(pt)} seed {seed} (parent "
                  f"{name(search.parent[pt]) if search.parent[pt] else '-'})", flush=True)

    fill()
    while running:
        time.sleep(args.poll)
        for job, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[job]
                finish(*job, proc.returncode == 0 and complete(*job, args.epochs))
        fill()
    chosen = search.best()
    for s in (1, 2):  # seeds 1-2 of the chosen config
        if (chosen, s) not in search.launched:
            search.launched.add((chosen, s))
            if not complete(chosen, s, args.epochs):
                running[(chosen, s)] = launch(chosen, s, args)
    while running:
        time.sleep(args.poll)
        for job, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[job]
                finish(*job, proc.returncode == 0 and complete(*job, args.epochs))
    state = write_state(search, baseline, args, final=True)
    plot(state)
    missing = [s for s in (1, 2) if not complete(chosen, s, args.epochs)]
    print(f"chosen: {state['chosen']} ({len(search.rows)} configs trained; capped={search.capped}; "
          f"failed={search.failed})", flush=True)
    if search.failed or missing:
        raise SystemExit(f'failed configs {search.failed}; chosen seeds missing {missing}')


# ---------------------------------------------------------------------------
# Dry run: simulated jobs, checks of the search logic
# ---------------------------------------------------------------------------
def dry_run(args):
    rng = random.Random(0)

    def fake(pt):  # passes up to lambda=3e-4 (less with large wd); sparsity grows with lambda and alpha
        li, ai, wi = pt
        passed = li + wi <= 5
        return {'sparsity_1e-2': 0.1 * li + 0.05 * ai + 0.01 * wi, 'mean_test_acc': 0.8 - 0.02 * li}, passed

    def simulate(search, maxpar, done_already=()):
        nonlocal max_spec
        t, running, launches, max_running, idle_with_queue = 0.0, {}, [], 0, 0
        while True:
            while len(running) < maxpar:
                job = search.next_job(sum(1 for _, s in running if s == 0), sum(1 for _, s in running if s > 0))
                if job is None:
                    break
                launches.append(job)
                if job in done_already:
                    row, p = fake(job[0])
                    search.on_finish(*job, row, p)
                    continue
                running[job] = t + rng.uniform(1.0, 1.5)
            max_running = max(max_running, len(running))
            max_spec = max(max_spec, sum(1 for _, sd in running if sd > 0))
            ready = [pt for pt in search.queue if search.parent[pt] in search.J or search.parent[pt] == CENTRE]
            if len(running) < maxpar and ready and sum(1 for _, s in search.launched if s == 0) < search.cap:
                idle_with_queue += 1
            if not running:
                break
            job = min(running, key=running.get)
            t = running.pop(job)
            row, p = fake(job[0])
            search.on_finish(*job, row, p)
        return launches, max_running, idle_with_queue, t

    ok, max_spec = True, 0

    def check(msg, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}: {msg}")

    s = Search(args.cap)
    launches, max_running, idle, t_end = simulate(s, args.maxpar)
    first = {name(pt) for pt, _ in launches[:6]}
    check(f'first launches are the centre and its 5 neighbours: {sorted(first)}',
          first == {name(CENTRE)} | {name(nb) for nb in neighbours(CENTRE)} and len(neighbours(CENTRE)) == 5)
    check(f'never more than maxpar={args.maxpar} running (max {max_running})', max_running <= args.maxpar)
    check(f'no slot idle while a ready config is queued ({idle} times)', idle == 0)
    worse = [e for e in s.trace if e['event'] == 'finish' and e.get('seed') == 0 and not e['better_than_parent']]
    check(f'worse steps queue nothing ({len(worse)} worse steps)', worse and all(not e['queued'] for e in worse))
    spec = [(pt, sd) for pt, sd in launches if sd > 0]
    check(f'speculative seeds launched while the search ran: {len(spec)}', len(spec) > 0)
    check(f'at most 2 speculative seed jobs at once (max {max_spec})', max_spec <= 2)
    best = s.best()
    check(f'search terminates; best {name(best)} (passes={s.rows[best]["passes"]}), '
          f'{len(s.rows)} configs, simulated time {t_end:.1f} runs', s.rows[best]['passes'] and not s.queue)
    exp = max((pt for pt in s.rows if s.rows[pt]['passes']), key=lambda pt: s.J[pt])
    check('best is the sparsest passing config found', best == exp)
    # resume: rerun with everything already trained -> nothing actually runs, same set of configs
    s2 = Search(args.cap)
    done = set(s.launched)
    launches2, _, _, t2 = simulate(s2, args.maxpar, done_already=done)
    check(f'resume reuses finished configs (simulated time {t2:.1f}) and reaches the same best {name(s2.best())}',
          t2 == 0.0 and s2.best() == best)
    s3 = Search(3)
    simulate(s3, args.maxpar)
    check(f'cap of 3 configs respected ({sum(1 for _, sd in s3.launched if sd == 0)} launched; capped={s3.capped})',
          sum(1 for _, sd in s3.launched if sd == 0) == 3 and s3.capped)
    print('DRY RUN', 'PASSED' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--maxpar', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--cap', type=int, default=40, help='maximum number of seed-0 configs trained')
    parser.add_argument('--poll', type=float, default=30.0, help='seconds between job polls')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        dry_run(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
