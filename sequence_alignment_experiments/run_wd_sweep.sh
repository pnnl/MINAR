#!/bin/bash
# Weight-decay sweep without the elastic-net penalty (lambda = 0), seed 0 (user, 2026-11-10 evening). With
# lam0_wd0 (wd 0) and lam0_wd0.01 (wd 1e-2) from the first sweep, the grid is wd in {0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}.
# No lr-3e-5 decay phase (user: "If they look reasonable at epoch 100 it is OK to skip the learning rate decay step.
# If they are still improving, give them another 50 epochs").
# Each run trains 150 epochs at constant lr 1e-3 with per-epoch checkpoints (model + optimizer). The training is seeded
# and the lr is constant, so epochs 1-100 are exactly a 100-epoch run; summarize_wd_sweep.py decides from the history
# whether a run was still improving at epoch 100 and reads the model at epoch <= 100 or <= 150 accordingly.
# lam0_wd0 turned out to be still improving at epoch 100 by the same rule; it was retrained for 150 epochs separately:
#   python train_multitask_dpgnn.py --seed 0 --reg 0 --weight_decay 0 --epochs 150 --epoch_ckpts on \
#       --out checkpoints/multitask/_wd150/lam0_wd0/seed_0
# Usage: PY=<python> ./run_wd_sweep.sh
{
PY=${PY:-python}
WDS=${WDS:-0.0001 0.001 0.003 0.03 0.1}
cd "$(dirname "$0")"
mkdir -p logs/multitask/wd
pids=()
for wd in $WDS; do
  $PY train_multitask_dpgnn.py --seed 0 --reg 0 --weight_decay $wd --epochs 150 --epoch_ckpts on \
      > logs/multitask/wd/lam0_wd${wd}_seed0.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
(( fail )) && { echo "FAILED (see logs/multitask/wd/)"; exit 1; }
$PY -W ignore summarize_wd_sweep.py > logs/multitask/wd/summary.log 2>&1 || { echo "FAILED: summary"; exit 1; }
echo "[$(date +%H:%M)] done"
exit
}
