#!/bin/bash
# Step-decay version of a bias-penalty config and its circuit pipeline.
#   seeds 0-2: 100 epochs at lr 1e-3 (checkpoints/multitask/<CFG>/seed_s), then 10 epochs at lr 3e-5 continued from
#   final_model.pt -> checkpoints/multitask/<CFG>_decay/seed_s (best epoch by val MSE = best_model.pt)
#   circuits (gap, random, zero), cross and plot for <CFG>_decay. Seed 0/1 circuits start while seed 2 still trains.
# Usage: PY=<python> CFG=lam0.0001_a1_wb TRAIN_ARGS="--reg 1e-4 --l1_ratio 1 --reg_bias" ./run_decay_circuits.sh
{
PY=${PY:-python}
CFG=${CFG:-lam0.0001_a1_wb}
TRAIN_ARGS=${TRAIN_ARGS:---reg 1e-4 --l1_ratio 1 --reg_bias}
DEC=${CFG}_decay
cd "$(dirname "$0")"
mkdir -p logs/multitask/decay
complete() { $PY -c "import json,sys; h=json.load(open('$1/history.json')); sys.exit(0 if len(h['val'])>=$2 else 1)" 2>/dev/null; }

decay() {  # decay SEED: 10 epochs at 3e-5 from the 100-epoch final model
  local s=$1 out=checkpoints/multitask/$DEC/seed_$1
  if [[ $s == 0 && -f checkpoints/multitask/_decay/$CFG/seed_0/best_model.pt ]] && ! complete $out 10; then
    mkdir -p $out && cp checkpoints/multitask/_decay/$CFG/seed_0/{best_model.pt,final_model.pt,history.json} $out/  # already run
  fi
  complete $out 10 && return 0
  $PY train_multitask_dpgnn.py --seed $s $TRAIN_ARGS --lr 3e-5 --epochs 10 --log_test \
      --init_from checkpoints/multitask/$CFG/seed_$s/final_model.pt --out $out > logs/multitask/decay/${DEC}_seed$s.log 2>&1
}
circuits() {  # circuits SEED: gap, random (all methods) and zero (4 methods) in parallel
  local s=$1 pids=() fail=0
  for corr in gap random; do
    $PY run_multitask_circuits.py --config $DEC --seed $s --corruption $corr >> logs/multitask/circuits_${DEC}_seed${s}_${corr}.log 2>&1 &
    pids+=($!)
  done
  $PY run_multitask_circuits.py --config $DEC --seed $s --corruption zero --methods weight weight_grad EAP EAP-IG \
      >> logs/multitask/circuits_${DEC}_seed${s}_zero.log 2>&1 &
  pids+=($!)
  for p in "${pids[@]}"; do wait $p || fail=1; done
  return $fail
}

seed2() {
  complete checkpoints/multitask/$CFG/seed_2 100 || \
    $PY train_multitask_dpgnn.py --seed 2 $TRAIN_ARGS > logs/multitask/train_${CFG}_seed2.log 2>&1 || return 1
  decay 2 || return 1
  echo "[$(date +%H:%M)] seed 2 trained and decayed"
  circuits 2
}

for s in 0 1; do
  complete checkpoints/multitask/$CFG/seed_$s 100 || { echo "FAILED: $CFG seed $s has no finished 100-epoch run"; exit 1; }
done
seed2 & P2=$!
decay 0 || { echo "FAILED: decay seed 0"; exit 1; }
decay 1 || { echo "FAILED: decay seed 1"; exit 1; }
echo "[$(date +%H:%M)] seeds 0-1 decayed; circuits for seeds 0-1"
circuits 0 & C0=$!
circuits 1 & C1=$!
fail=0
wait $C0 || { echo "FAILED: circuits seed 0"; fail=1; }
wait $C1 || { echo "FAILED: circuits seed 1"; fail=1; }
wait $P2 || { echo "FAILED: seed 2 (training, decay or circuits)"; fail=1; }
(( fail )) && exit 1
echo "[$(date +%H:%M)] circuits done; cross + plot"
for s in 0 1 2; do
  $PY run_multitask_circuits.py --config $DEC --seed $s --cross_corruption > logs/multitask/cross_${DEC}_seed${s}.log 2>&1 || { echo "FAILED: cross $s"; exit 1; }
done
$PY plot_multitask_circuits.py --configs $DEC lam0.0001_a0.5 lam0_wd0 > logs/multitask/plot.log 2>&1 || { echo "FAILED: plot"; exit 1; }
echo "[$(date +%H:%M)] done: $DEC"
exit
}
