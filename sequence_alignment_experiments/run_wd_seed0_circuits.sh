#!/bin/bash
# Seed-0 circuits for the weight-decay sweep configs that pass the "reasonable" check (user, 2026-11-11: "Prioritize
# zero corruption seed 0 runs before deciding whether to run seed 1-2 runs"). Replaces step 2 of run_wd_followup.sh,
# which was stopped after it had launched the seed 1-2 training (that training was left to finish).
# Per config (in parallel): stage seed 0 (summarize_wd_sweep.py --stage, the epoch-100 rule) to <cfg>_sel/seed_0, then
# main circuits (zero corruption, 4 methods) and fine-K (--grid wide). Then the seed-0 sweep summary.
# Usage: PY=<python> THREADS=2 ./run_wd_seed0_circuits.sh
{
PY=${PY:-python}
THREADS=${THREADS:-2}
CFGS=${CFGS:-lam0_wd0 lam0_wd0.0001 lam0_wd0.001 lam0_wd0.003}
cd "$(dirname "$0")"
L=logs/multitask/wd
one() {
  local c=$1
  $PY -W ignore summarize_wd_sweep.py --stage $c 0 >> $L/stage.log 2>&1 || { echo "FAILED: stage $c"; return 1; }
  $PY -W ignore run_multitask_circuits.py --config ${c}_sel --seed 0 --corruption zero \
      --methods weight weight_grad EAP EAP-IG --threads $THREADS >> $L/${c}_sel_seed0_main.log 2>&1 \
      || { echo "FAILED: circuits $c"; return 1; }
  $PY -W ignore fine_k_multitask.py --config ${c}_sel --seed 0 --grid wide --threads $THREADS >> $L/${c}_sel_seed0_fineK.log 2>&1 \
      || { echo "FAILED: fineK $c"; return 1; }
  echo "[$(date +%H:%M)] $c seed 0 done"
}
pids=()
for c in $CFGS; do one $c & pids+=($!); done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
(( fail )) && exit 1
echo "[$(date +%H:%M)] done"
exit
}
