#!/bin/bash
# Circuits on the blown test pairs, ablated from the full model (user, 2026-11-11: "does EAP-IG beat weight at
# diagnosing blow-ups?"). Seed 0, the decayed checkpoints of the configs that pass on val but were ruled out for test
# blow-ups. The three configs not in run_ruled_out_circuits.sh are copied from _decay/ to <cfg>_decay/ first (new
# folders only; an existing folder is never touched). One process per config, then the report.
# Single-edge ablation within the identified circuits (user, 2026-11-11), after the above:
#   PY=<python> STAGES=single ./run_blowup_circuits.sh
# Usage: PY=<python> THREADS=2 ./run_blowup_circuits.sh
{
PY=${PY:-python}
THREADS=${THREADS:-2}
STAGES=${STAGES:-characterize score evaluate contrast}
CFGS=${CFGS:-lam3e-05_a0.25_wb lam3e-05_a0.5_wb lam0.0001_a0.5_wb lam0.0001_a0.75_wb lam0.0001_a0.25_wb lam0.0001_a0.75_wd0.001_wb lam3e-05_a0.75_wb}
cd "$(dirname "$0")"
L=logs/multitask/blowup_circuits
mkdir -p $L
for c in lam0.0001_a0.25_wb lam0.0001_a0.75_wd0.001_wb lam3e-05_a0.75_wb; do
  dst=checkpoints/multitask/${c}_decay/seed_0
  [[ -e $dst ]] && continue
  mkdir -p $dst
  cp checkpoints/multitask/_decay/$c/seed_0/{best_model.pt,final_model.pt,history.json} $dst/ || { echo "FAILED: copy $c"; exit 1; }
done
pids=()
for c in $CFGS; do
  $PY -W ignore blowup_circuits_multitask.py --config $c --stages $STAGES --threads $THREADS >> $L/$c.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
(( fail )) && { echo "FAILED (see $L/)"; exit 1; }
$PY -W ignore blowup_circuits_multitask.py --report > $L/report.log 2>&1 || { echo "FAILED: report"; exit 1; }
echo "[$(date +%H:%M)] done"
exit
}
