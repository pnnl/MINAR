#!/bin/bash
# Full rerun: score (3 seeds x 2 corruptions), timing benchmark, circuits, Jaccard passes, plots.
# GPU jobs run at most MAXPAR at a time (6 concurrent scoring jobs ran out of memory on an 8 GB GPU);
# any failed job stops the pipeline instead of letting later stages run on partial scores.
# Usage: PY=<python> MAXPAR=2 ./run_all.sh [score|bench|circuits|jaccard|plot|all|abs_mode|patch]
#        (abs_mode and patch are not part of all)
{  # bash parses this whole block before running it, so editing the file mid-run cannot change a running pipeline
PY=${PY:-python}
MAXPAR=${MAXPAR:-2}
STAGE=${1:-all}
cd "$(dirname "$0")"
mkdir -p logs

run_jobs() {  # run_jobs MAX "cmd" "cmd" ... ; returns non-zero if any job failed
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
die() { echo "FAILED: $1 (see logs/)"; exit 1; }

if [[ $STAGE == score || $STAGE == all ]]; then
  jobs=()
  for seed in 0 1 2; do for corr in zero random; do
    jobs+=("$PY score_salsa_clrs.py --seed $seed --corruption $corr >> logs/score_${corr}_seed${seed}.log 2>&1")
  done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "scoring"
fi
if [[ $STAGE == bench || $STAGE == all ]]; then
  # alone on the GPU, so timings are not contaminated by other jobs
  $PY benchmark_scoring.py --seed 0 > logs/benchmark_seed0.log 2>&1 || die "benchmark"
fi
if [[ $STAGE == circuits || $STAGE == all ]]; then
  jobs=()
  for seed in 0 1 2; do for corr in zero random; do
    jobs+=("$PY run_circuits.py --seed $seed --corruption $corr >> logs/circuits_${corr}_seed${seed}.log 2>&1")
  done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "circuits"
fi
if [[ $STAGE == jaccard || $STAGE == all ]]; then
  jobs=()
  for seed in 0 1 2; do
    jobs+=("$PY run_circuits.py --seed $seed --cross_corruption > logs/cross_seed${seed}.log 2>&1")
    for corr in zero random; do
      jobs+=("$PY run_circuits.py --seed $seed --corruption $corr --task_jaccard > logs/task_jaccard_${corr}_seed${seed}.log 2>&1")
    done
  done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "jaccard"
fi
if [[ $STAGE == abs_mode ]]; then
  # |score| after summing (default) vs per sample (weight_grad, EAP, EAP-IG); scoring one job at a time (EAP-IG ~3.3 GB)
  for seed in 0 1 2; do for corr in zero random; do
    $PY score_salsa_clrs.py --seed $seed --corruption $corr --abs_mode per_sample \
      >> logs/score_per_sample_${corr}_seed${seed}.log 2>&1 || die "per-sample scoring seed $seed $corr"
  done; done
  jobs=()
  for seed in 0 1 2; do for corr in zero random; do
    jobs+=("$PY run_circuits.py --seed $seed --corruption $corr --methods weight_grad EAP EAP-IG weight_grad-per_sample EAP-per_sample EAP-IG-per_sample >> logs/circuits_per_sample_${corr}_seed${seed}.log 2>&1")
  done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "per-sample circuits"
  $PY compare_abs_modes.py > logs/compare_abs_modes.log 2>&1 || die "compare_abs_modes"
fi
if [[ $STAGE == patch ]]; then
  # same circuits evaluated with corrupted-activation patching instead of zero-weight ablation
  jobs=()
  for seed in 0 1 2; do for corr in zero random; do
    jobs+=("$PY run_circuits.py --seed $seed --corruption $corr --ablation patch --methods weight weight_grad EAP EAP-IG EAP-lib EAP-IG-lib >> logs/circuits_patch_${corr}_seed${seed}.log 2>&1")
  done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "patching circuits"
  $PY compare_ablations.py > logs/compare_ablations.log 2>&1 || die "compare_ablations"
fi
if [[ $STAGE == plot || $STAGE == all ]]; then
  $PY plot_results.py > logs/plot.log 2>&1 || die "plot"
fi
echo "stage $STAGE done"
exit
}
