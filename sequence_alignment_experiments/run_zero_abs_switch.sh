#!/bin/bash
# After switch_abs_default.py: zero-corruption circuits with every method (the new defaults weight_grad / EAP /
# EAP-IG were missing there), for the 3 configs x 3 seeds, then the plots. Cross-corruption (gap vs random) is not
# rerun: its orders and rows were renamed in place by switch_abs_default.py. Existing rows are reused; the
# early-stopping point is decided again over all methods.
{
PY=${PY:-python}
cd "$(dirname "$0")"
CONFIGS="lam0.0001_a1_wb_decay lam0.0001_a0.5 lam0_wd0"
pids=()
for cfg in $CONFIGS; do for s in 0 1 2; do
  $PY run_multitask_circuits.py --config $cfg --seed $s --corruption zero --threads 2 \
    >> logs/multitask/circuits_${cfg}_seed${s}_zero.log 2>&1 &
  pids+=($!)
done; done
fail=0
for pid in "${pids[@]}"; do wait $pid || fail=1; done
(( fail )) && { echo "FAILED: zero circuits (see logs/multitask/circuits_*_zero.log)"; exit 1; }
echo "[$(date +%H:%M)] zero circuits done; plots"
$PY plot_multitask_circuits.py --configs $CONFIGS > logs/multitask/plot.log 2>&1 || { echo "FAILED: plot"; exit 1; }
echo "[$(date +%H:%M)] ALL DONE"
exit
}
