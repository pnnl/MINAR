#!/bin/bash
# More seeds of a config, trained and analysed like the ruled-out configs (README, "Ruled-out configs").
# Per seed (in parallel):
#   train  : 100 epochs at lr 1e-3 -> checkpoints/multitask/<CFG>/seed_s (per-epoch checkpoints, --epoch_ckpts auto)
#   decay  : 10 epochs at lr 3e-5 from its final_model.pt, per-epoch test -> checkpoints/multitask/<CFG>_decay/seed_s
#            (the same command analysis/decay_launch.py used for seed 0)
#   main   : run_multitask_circuits.py, zero corruption, Weight / Weight Grad / EAP / EAP-IG
#   fineK  : fine_k_multitask.py --grid wide
# Then the fine-K summary over seeds 0..: results/multitask_fineK_<CFG>_decay_zero.md. Resumable; finished steps are skipped.
# Usage: PY=<python> CFG=lam0.0001_a0_wb TRAIN_ARGS="--reg 1e-4 --l1_ratio 0 --reg_bias" SEEDS="1 2" ./run_seeds_circuits.sh
{
PY=${PY:-python}
CFG=${CFG:-lam0.0001_a0_wb}
TRAIN_ARGS=${TRAIN_ARGS:---reg 1e-4 --l1_ratio 0 --reg_bias}
SEEDS=${SEEDS:-1 2}
THREADS=${THREADS:-2}
DEC=${CFG}_decay
cd "$(dirname "$0")"
mkdir -p logs/multitask/seeds
complete() { $PY -c "import json,sys; h=json.load(open('$1/history.json')); sys.exit(0 if len(h['val'])>=$2 else 1)" 2>/dev/null; }

one() {
  local s=$1 L=logs/multitask/seeds/${CFG}_seed$1
  complete checkpoints/multitask/$CFG/seed_$s 100 || \
    $PY train_multitask_dpgnn.py --seed $s $TRAIN_ARGS > $L.train.log 2>&1 || { echo "FAILED: train seed $s"; return 1; }
  echo "[$(date +%H:%M)] seed $s trained"
  complete checkpoints/multitask/$DEC/seed_$s 10 || \
    $PY train_multitask_dpgnn.py --seed $s $TRAIN_ARGS --lr 3e-5 --epochs 10 --log_test \
        --init_from checkpoints/multitask/$CFG/seed_$s/final_model.pt --out checkpoints/multitask/$DEC/seed_$s \
        > $L.decay.log 2>&1 || { echo "FAILED: decay seed $s"; return 1; }
  echo "[$(date +%H:%M)] seed $s decayed"
  $PY -W ignore run_multitask_circuits.py --config $DEC --seed $s --corruption zero --methods weight weight_grad EAP EAP-IG \
      --threads $THREADS >> $L.main.log 2>&1 || { echo "FAILED: circuits seed $s"; return 1; }
  $PY -W ignore fine_k_multitask.py --config $DEC --seed $s --grid wide --threads $THREADS >> $L.fineK.log 2>&1 \
      || { echo "FAILED: fineK seed $s"; return 1; }
  echo "[$(date +%H:%M)] seed $s circuits + fineK done"
}

pids=()
for s in $SEEDS; do one $s & pids+=($!); done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
(( fail )) && { echo "FAILED (see logs/multitask/seeds/)"; exit 1; }
ALL=$(for d in checkpoints/multitask/$DEC/seed_*; do echo ${d##*_}; done | sort -n | tr '\n' ' ')
$PY -W ignore fine_k_multitask.py --config $DEC --summarize --seeds $ALL --grid wide > logs/multitask/seeds/${CFG}_summary.log 2>&1 \
  || { echo "FAILED: summary"; exit 1; }
echo "[$(date +%H:%M)] done: $DEC seeds $ALL"
exit
}
