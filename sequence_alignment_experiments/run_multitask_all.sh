#!/bin/bash
# Multi-task DPGNN pipeline (CPU; single-thread processes in parallel, at most MAXPAR at a time).
#   sweep    : elastic-net sweep on seed 0 (11 runs)
#   summary  : evaluate the sweep and choose a configuration (metrics/multitask_sweep_seed0.json)
#   seeds    : chosen configuration + lambda=0 baseline, seeds 1-2 (seed 0 comes from the sweep)
#   circuits : scores + incremental circuits for {chosen, baseline} x seeds 0-2 x {gap, random}
#   cross    : gap vs random circuit overlap
#   plot     : figures + results/multitask_summary.md
#   zero     : (not part of all) zero corruption -- tokens and edge_attr zeroed -- for weight, weight_grad,
#              EAP, EAP-IG, then plot
#   wb       : (not part of all) penalty on weights AND biases: outward search from lam0.0001_a0.5 over
#              lambda x L1/L2 mix x AdamW weight decay (sweep_multitask_bias.py, seed 0, then seeds 1-2 of the
#              chosen config), then circuits (gap, random, zero), cross and plot for the chosen config only.
#              The search was stopped before its final step; the config was chosen after a low-lr continuation
#              (select_decay_config.py -> metrics/multitask_decay_selection_seed0.json), and the circuits for it
#              were run by run_decay_circuits.sh. This stage reads that choice when the search recorded none.
# Usage: PY=<python> MAXPAR=12 ./run_multitask_all.sh [sweep|summary|seeds|circuits|cross|plot|all|zero|wb]
{  # bash parses this whole block before running it, so editing the file mid-run cannot change a running pipeline
PY=${PY:-python}
MAXPAR=${MAXPAR:-12}
STAGE=${1:-all}
BASELINE=lam0_wd0
cd "$(dirname "$0")"
mkdir -p logs/multitask

run_jobs() {  # run_jobs MAX "cmd" ... ; non-zero if any job failed
  local max=$1; shift
  local fail=0 running=0
  for cmd in "$@"; do
    bash -c "$cmd" &
    running=$((running + 1))
    if (( running >= max )); then wait -n || fail=1; running=$((running - 1)); fi
  done
  while (( running > 0 )); do wait -n || fail=1; running=$((running - 1)); done
  return $fail
}
die() { echo "FAILED: $1 (see logs/multitask/)"; exit 1; }
chosen() { $PY -c "import json; print(json.load(open('metrics/multitask_sweep_seed0.json'))['chosen'])"; }
train() {  # train CONFIG SEED -> command string
  local cfg=$1 seed=$2 args
  case $cfg in
    *_wb) local c=${cfg%_wb} lam a wd=0  # lam{l}_a{a}[_wd{wd}]_wb
          lam=${c#lam}; lam=${lam%%_a*}; a=${c#*_a}; a=${a%%_wd*}; [[ $c == *_wd* ]] && wd=${c##*_wd}
          args="--reg $lam --l1_ratio $a --weight_decay $wd --reg_bias" ;;
    lam0_wd0) args="--reg 0 --weight_decay 0" ;;
    lam0_wd0.01) args="--reg 0 --weight_decay 0.01" ;;
    lam*_a*) local lam=${cfg#lam}; lam=${lam%_a*}; local a=${cfg##*_a}; args="--reg $lam --l1_ratio $a" ;;
  esac
  echo "$PY train_multitask_dpgnn.py --seed $seed $args > logs/multitask/train_${cfg}_seed${seed}.log 2>&1"
}

if [[ $STAGE == sweep || $STAGE == all ]]; then
  jobs=()
  for cfg in lam1e-06_a0.5 lam1e-06_a1 lam1e-05_a0.5 lam1e-05_a1 lam0.0001_a0.5 lam0.0001_a1 lam0.001_a0.5 lam0.001_a1 \
             lam0.0001_a0 lam0_wd0 lam0_wd0.01; do
    jobs+=("$(train $cfg 0)")
  done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "sweep"
fi
if [[ $STAGE == summary || $STAGE == all ]]; then
  $PY summarize_multitask_sweep.py > logs/multitask/sweep_summary.log 2>&1 || die "summary"
  cat logs/multitask/sweep_summary.log
fi
if [[ $STAGE == seeds || $STAGE == all ]]; then
  CHOSEN=$(chosen) || die "no chosen configuration (run the summary stage)"
  jobs=()
  for seed in 1 2; do for cfg in $CHOSEN $BASELINE; do jobs+=("$(train $cfg $seed)"); done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "seeds"
fi
if [[ $STAGE == circuits || $STAGE == all ]]; then
  CHOSEN=$(chosen) || die "no chosen configuration"
  jobs=()
  for cfg in $CHOSEN $BASELINE; do for seed in 0 1 2; do for corr in gap random; do
    jobs+=("$PY run_multitask_circuits.py --config $cfg --seed $seed --corruption $corr >> logs/multitask/circuits_${cfg}_seed${seed}_${corr}.log 2>&1")
  done; done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "circuits"
fi
if [[ $STAGE == cross || $STAGE == all ]]; then
  CHOSEN=$(chosen) || die "no chosen configuration"
  jobs=()
  for cfg in $CHOSEN $BASELINE; do for seed in 0 1 2; do
    jobs+=("$PY run_multitask_circuits.py --config $cfg --seed $seed --cross_corruption > logs/multitask/cross_${cfg}_seed${seed}.log 2>&1")
  done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "cross"
fi
if [[ $STAGE == zero ]]; then
  CHOSEN=$(chosen) || die "no chosen configuration"
  [[ -f data_corrupted/multitask_zero.pt ]] || $PY generate_corrupted_data.py --task all --zero_from_clean || die "zero data"
  jobs=()
  for cfg in $CHOSEN $BASELINE; do for seed in 0 1 2; do
    jobs+=("$PY run_multitask_circuits.py --config $cfg --seed $seed --corruption zero --methods weight weight_grad EAP EAP-IG >> logs/multitask/circuits_${cfg}_seed${seed}_zero.log 2>&1")
  done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "zero circuits"
  $PY plot_multitask_circuits.py --configs $CHOSEN $BASELINE > logs/multitask/plot.log 2>&1 || die "plot"
fi
if [[ $STAGE == wb ]]; then
  $PY sweep_multitask_bias.py --maxpar "$MAXPAR" > logs/multitask/sweep_wb.log 2>&1 || die "wb search (logs/multitask/sweep_wb.log)"
  CHOSEN_WB=$($PY -c "import json, os
s = json.load(open('metrics/multitask_sweep_wb_seed0.json'))
sel = 'metrics/multitask_decay_selection_seed0.json'
print(s.get('chosen') or (json.load(open(sel))['chosen_decay_config'] if os.path.exists(sel) else s['chosen']))") || die "no wb choice"
  echo "wb: chosen $CHOSEN_WB"
  [[ -f data_corrupted/multitask_zero.pt ]] || $PY generate_corrupted_data.py --task all --zero_from_clean || die "zero data"
  jobs=()
  for seed in 0 1 2; do
    for corr in gap random; do
      jobs+=("$PY run_multitask_circuits.py --config $CHOSEN_WB --seed $seed --corruption $corr >> logs/multitask/circuits_${CHOSEN_WB}_seed${seed}_${corr}.log 2>&1")
    done
    jobs+=("$PY run_multitask_circuits.py --config $CHOSEN_WB --seed $seed --corruption zero --methods weight weight_grad EAP EAP-IG >> logs/multitask/circuits_${CHOSEN_WB}_seed${seed}_zero.log 2>&1")
  done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "wb circuits"
  jobs=()
  for seed in 0 1 2; do
    jobs+=("$PY run_multitask_circuits.py --config $CHOSEN_WB --seed $seed --cross_corruption > logs/multitask/cross_${CHOSEN_WB}_seed${seed}.log 2>&1")
  done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "wb cross"
  $PY plot_multitask_circuits.py --configs $CHOSEN_WB lam0.0001_a0.5 $BASELINE > logs/multitask/plot.log 2>&1 || die "plot"
fi
if [[ $STAGE == plot || $STAGE == all ]]; then
  CHOSEN=$(chosen) || die "no chosen configuration"
  $PY plot_multitask_circuits.py --configs $CHOSEN $BASELINE > logs/multitask/plot.log 2>&1 || die "plot"
fi
echo "stage $STAGE done"
exit
}
