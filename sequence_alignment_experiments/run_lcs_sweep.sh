#!/bin/bash
# Elastic-net regularization sweep for LCS DPGNNs (seed 0), run in parallel on CPU.
PY=${PY:-python}
SEED=${SEED:-0}
cd "$(dirname "$0")"
mkdir -p logs/lcs_sweep
for lam in 1e-6 1e-5 1e-4 1e-3; do for a in 0 0.5 1; do
  $PY train_dpgnn_reg.py --task lcs --seed $SEED --reg $lam --l1_ratio $a > logs/lcs_sweep/lam${lam}_a${a}_seed${SEED}.log 2>&1 &
done; done
$PY train_dpgnn_reg.py --task lcs --seed $SEED --reg 0 --l1_ratio 0 > logs/lcs_sweep/lam0_a0_seed${SEED}.log 2>&1 &
$PY train_dpgnn_reg.py --task lcs --seed $SEED --reg 0 --l1_ratio 0 --weight_decay 0.01 \
    --out checkpoints/lcs_reg/watermelon_wd0.01/seed_$SEED > logs/lcs_sweep/watermelon_wd0.01_seed${SEED}.log 2>&1 &
wait
echo sweep done
