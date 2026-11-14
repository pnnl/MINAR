#!/bin/bash
# Circuits on ruled-out configs (README, "Configs and choices" -> "Ruled-out configs"), seed 0 only.
# Each config's lr-3e-5 decay continuation (checkpoints/multitask/_decay/<cfg>/seed_0/, analysis/decay_launch.py) is
# copied to checkpoints/multitask/<cfg>_decay/seed_0/ (new folders; existing ones are left alone), then:
#   main   : run_multitask_circuits.py, zero corruption, Weight / Weight Grad / EAP / EAP-IG, val + test, standard K grid
#   fineK  : fine_k_multitask.py --grid wide, val only (checks itself against the main run at the shared Ks)
# All configs run in parallel, THREADS torch threads each. Resumable: both drivers skip finished rows.
# Afterwards: compare_configs_multitask.py (Part A) and diagnose_blowup_multitask.py (Part B).
# Usage: PY=<python> THREADS=2 ./run_ruled_out_circuits.sh
{
PY=${PY:-python}
THREADS=${THREADS:-2}
CONFIGS="lam0_wd0 lam0.0001_a0_wb lam3e-05_a0.25_wb lam3e-05_a0.5_wb lam3e-05_a1_wb lam0.0001_a0.5_wb lam0.0001_a0.75_wb lam0.0003_a1_wb"
cd "$(dirname "$0")"
mkdir -p logs/multitask/ruled_out

one() {
  local cfg=$1 dec=${1}_decay
  local src=checkpoints/multitask/_decay/$cfg/seed_0 dst=checkpoints/multitask/$dec/seed_0
  [[ -f $src/best_model.pt ]] || { echo "FAILED: $src/best_model.pt missing"; return 1; }
  if [[ ! -f $dst/best_model.pt ]]; then
    mkdir -p $dst && cp -n $src/{best_model.pt,final_model.pt,history.json} $dst/ || return 1
  fi
  $PY -W ignore run_multitask_circuits.py --config $dec --seed 0 --corruption zero --methods weight weight_grad EAP EAP-IG \
      --threads $THREADS >> logs/multitask/ruled_out/${dec}_main.log 2>&1 || { echo "FAILED: $dec main"; return 1; }
  echo "[$(date +%H:%M)] $dec main done"
  $PY -W ignore fine_k_multitask.py --config $dec --seed 0 --grid wide --threads $THREADS \
      >> logs/multitask/ruled_out/${dec}_fineK.log 2>&1 || { echo "FAILED: $dec fineK"; return 1; }
  echo "[$(date +%H:%M)] $dec fineK done"
}

pids=()
for cfg in $CONFIGS; do one $cfg & pids+=($!); done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
(( fail )) && { echo "FAILED (see logs/multitask/ruled_out/)"; exit 1; }
echo "[$(date +%H:%M)] all done"
exit
}
