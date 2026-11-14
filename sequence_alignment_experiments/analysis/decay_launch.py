# One-off launcher, 2026-11-10 08:37 (README, 'Configs and choices', step 5). Continued every finished
# seed-0 config of the bias-penalty search, plus lam0_wd0 / lam0_wd0.01, for 10 epochs at lr 3e-5 from
# its 100-epoch final_model.pt, with per-epoch test logging -> checkpoints/multitask/_decay/<cfg>/seed_0/.
# Scored by ../select_decay_config.py. Skips finished runs; do not rerun unless intended.
'''Continue every finished seed-0 search config (+ lambda=0 baselines) for 10 epochs at lr 3e-5 with per-epoch test.'''
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # sequence_alignment_experiments/
os.chdir(HERE)
s = json.load(open('metrics/multitask_sweep_wb_seed0.json'))
cfgs = ['lam0_wd0', 'lam0_wd0.01'] + [r['config'] for r in s['rows']]
jobs = []
for c in cfgs:
    a = json.load(open(f'checkpoints/multitask/{c}/seed_0/history.json'))['args']
    out = f'checkpoints/multitask/_decay/{c}/seed_0'
    try:
        if len(json.load(open(os.path.join(out, 'history.json')))['val']) >= 10:
            continue  # resume
    except (OSError, json.JSONDecodeError, KeyError):
        pass
    cmd = [sys.executable, 'train_multitask_dpgnn.py', '--seed', '0', '--reg', f"{a['reg']:g}", '--l1_ratio', f"{a['l1_ratio']:g}",
           '--weight_decay', f"{a['weight_decay']:g}", '--lr', '3e-5', '--epochs', '10', '--log_test',
           '--init_from', f'checkpoints/multitask/{c}/seed_0/final_model.pt', '--out', out] + (['--reg_bias'] if a.get('reg_bias') else [])
    jobs.append((c, cmd))
print(f'{len(jobs)} jobs', flush=True)
os.makedirs('logs/multitask/decay', exist_ok=True)
running, maxpar, failed = {}, 10, []
while jobs or running:
    while jobs and len(running) < maxpar:
        c, cmd = jobs.pop(0)
        running[c] = subprocess.Popen(cmd, stdout=open(f'logs/multitask/decay/{c}.log', 'w'), stderr=subprocess.STDOUT)
        print(f"[{time.strftime('%H:%M')}] launched {c}", flush=True)
    time.sleep(15)
    for c, p in list(running.items()):
        if p.poll() is not None:
            del running[c]
            print(f"[{time.strftime('%H:%M')}] {'done' if p.returncode == 0 else 'FAILED'} {c}", flush=True)
            if p.returncode:
                failed.append(c)
print('ALL DONE; failed:', failed, flush=True)
sys.exit(1 if failed else 0)
