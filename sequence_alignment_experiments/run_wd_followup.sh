#!/bin/bash
# Follow-up of the weight-decay sweep (user, 2026-11-10: "proceed with circuits and seed 1, 2 training if they meet the
# same 'reasonable' threshold"). Unattended:
#   1. wait until the sweep runs (run_wd_sweep.sh) and the 150-epoch lam0_wd0 rerun have 150 epochs; summarize
#   2. for every config that passes (summarize_wd_sweep.py --reasonable):
#        seeds 1-2 trained for 150 epochs (per-epoch checkpoints; lam0_wd0 into _wd150/, as its seed-0 rerun)
#        each seed read with the epoch-100 rule and staged to checkpoints/multitask/<cfg>_sel/seed_s (--stage)
#        circuits (zero corruption, 4 methods) + fine-K (--grid wide) on <cfg>_sel, seeds 0-2
#   3. fine-K summary per config over seeds 0-2; the sweep summary again (with the per-seed table)
# At most MAXPAR circuit jobs at a time, THREADS torch threads each. Resumable.
# Usage: PY=<python> MAXPAR=7 THREADS=2 ./run_wd_followup.sh
{
PY=${PY:-python}
MAXPAR=${MAXPAR:-7}
THREADS=${THREADS:-2}
WDS=${WDS:-0 0.0001 0.001 0.003 0.03 0.1}
cd "$(dirname "$0")"
mkdir -p logs/multitask/wd
epochs() { $PY -c "import json,sys; print(len(json.load(open(sys.argv[1]))['val']))" "$1" 2>/dev/null || echo 0; }
hist() {  # hist CFG SEED -> history.json of a sweep run
  if [[ $1 == lam0_wd0 ]]; then echo checkpoints/multitask/_wd150/$1/seed_$2/history.json
  else echo checkpoints/multitask/$1/seed_$2/history.json; fi
}

# 1. wait for the sweep
for wd in $WDS; do
  until [[ $(epochs $(hist lam0_wd$wd 0)) -ge 150 ]]; do sleep 120; done
done
sleep 60  # let run_wd_sweep.sh write its own summary first
$PY -W ignore summarize_wd_sweep.py > logs/multitask/wd/summary_seed0.log 2>&1 || { echo "FAILED: summary"; exit 1; }
ALL_PASS=$($PY summarize_wd_sweep.py --reasonable) || { echo "FAILED: reasonable"; exit 1; }
PASS=""
for c in $ALL_PASS; do  # only the 150-epoch sweep runs (lam0_wd0.01 is a 100-epoch first-sweep run without optimizer state)
  for wd in $WDS; do [[ $c == lam0_wd$wd ]] && PASS="$PASS $c"; done
done
[[ "$ALL_PASS" != "$(echo $PASS)" ]] && echo "passing but not part of the 150-epoch sweep (not followed up): $ALL_PASS vs$PASS"
echo "[$(date +%H:%M)] passing the reasonable check: ${PASS:-none}"
[[ -z $PASS ]] && exit 0

# 2. seeds 1-2 (training in parallel, single thread each)
pids=()
for c in $PASS; do
  for s in 1 2; do
    h=$(hist $c $s)
    [[ $(epochs $h) -ge 150 ]] && continue
    wd=${c#lam0_wd}
    out=$(dirname $h)
    $PY train_multitask_dpgnn.py --seed $s --reg 0 --weight_decay $wd --epochs 150 --epoch_ckpts on --out $out \
        > logs/multitask/wd/${c}_seed${s}_150.log 2>&1 &
    pids+=($!)
  done
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
(( fail )) && { echo "FAILED: training (logs/multitask/wd/)"; exit 1; }
echo "[$(date +%H:%M)] seeds 1-2 trained"

jobs=()
for c in $PASS; do
  for s in 0 1 2; do
    $PY -W ignore summarize_wd_sweep.py --stage $c $s >> logs/multitask/wd/stage.log 2>&1 || { echo "FAILED: stage $c $s"; exit 1; }
    jobs+=("$PY -W ignore run_multitask_circuits.py --config ${c}_sel --seed $s --corruption zero --methods weight weight_grad EAP EAP-IG --threads $THREADS >> logs/multitask/wd/${c}_sel_seed${s}_main.log 2>&1 && $PY -W ignore fine_k_multitask.py --config ${c}_sel --seed $s --grid wide --threads $THREADS >> logs/multitask/wd/${c}_sel_seed${s}_fineK.log 2>&1")
  done
done
running=0; fail=0
for cmd in "${jobs[@]}"; do
  bash -c "$cmd" &
  running=$((running + 1))
  if (( running >= MAXPAR )); then wait -n || fail=1; running=$((running - 1)); fi
done
while (( running > 0 )); do wait -n || fail=1; running=$((running - 1)); done
(( fail )) && { echo "FAILED: circuits (logs/multitask/wd/)"; exit 1; }
echo "[$(date +%H:%M)] circuits done"

# 3. summaries
for c in $PASS; do
  $PY -W ignore fine_k_multitask.py --config ${c}_sel --summarize --seeds 0 1 2 --grid wide > logs/multitask/wd/${c}_fineK_summary.log 2>&1 \
    || { echo "FAILED: fine-K summary $c"; exit 1; }
done
$PY -W ignore summarize_wd_sweep.py > logs/multitask/wd/summary_final.log 2>&1 || { echo "FAILED: final summary"; exit 1; }
echo "[$(date +%H:%M)] done: $PASS"
exit
}
