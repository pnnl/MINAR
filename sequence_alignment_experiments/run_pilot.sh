#!/bin/bash
# Launch pilot runs in parallel (single-threaded each). Logs in logs/.
PY=${PY:-python}
cd "$(dirname "$0")"
mkdir -p logs
for sup in full; do for seed in 0 1 2 3 4; do for corr in gap random; do
  $PY compute_dpgnn_circuits.py --supervision $sup --seed $seed --corruption $corr > logs/${sup}_seed${seed}_${corr}.log 2>&1 &
done; done; done
for seed in 0 1 2; do
  $PY compute_dpgnn_circuits.py --supervision partial --seed $seed --corruption gap > logs/partial_seed${seed}_gap.log 2>&1 &
done
wait
echo all done
