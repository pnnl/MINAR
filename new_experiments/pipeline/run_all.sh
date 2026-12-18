#!/bin/bash
# Full pipeline: scores (3 seeds x 2 corruptions), timing benchmark, greedy circuits over the K grid (zero corruption),
# the K = 10000 comparisons (run_k10000_unweighted.sh), circuit-selection algorithms, BFS circuit formation, plots and
# tables. Every stage resumes from scored/, orders/ and results/*.jsonl.
# GPU jobs run at most MAXPAR at a time (6 concurrent scoring jobs ran out of memory on an 8 GB GPU);
# any failed job stops the pipeline instead of letting later stages run on partial results.
# Usage: PY=<python> MAXPAR=2 ./run_all.sh [score|bench|circuits|k10000|algorithms|bfs|plot|all]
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
stamp() { echo "[$(date +%H:%M)] $1"; }

if [[ $STAGE == score || $STAGE == all ]]; then
  stamp "scoring"
  # |score| after summing (default) and per sample; EAP-IG needs ~3.3 GB of GPU memory
  jobs=()
  for seed in 0 1 2; do for corr in zero random; do
    jobs+=("{ $PY score_salsa_clrs.py --seed $seed --corruption $corr && \
              $PY score_salsa_clrs.py --seed $seed --corruption $corr --abs_mode per_sample; } \
            >> logs/score_${corr}_seed${seed}.log 2>&1")
  done; done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "scoring"
fi
if [[ $STAGE == bench || $STAGE == all ]]; then
  stamp "timing benchmark"
  # alone on the GPU, so timings are not contaminated by other jobs
  $PY benchmark_scoring.py --seed 0 > logs/benchmark_seed0.log 2>&1 || die "benchmark"
fi
if [[ $STAGE == circuits || $STAGE == all ]]; then
  stamp "greedy circuits, zero corruption, every K"
  jobs=()
  for seed in 0 1 2; do
    jobs+=("{ $PY run_circuits.py --seed $seed --corruption zero && \
              $PY run_circuits.py --seed $seed --corruption zero --task_jaccard; } \
            >> logs/circuits_zero_seed${seed}.log 2>&1")
  done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "circuits"
fi
if [[ $STAGE == k10000 || $STAGE == all ]]; then
  stamp "K = 10000 comparisons"
  PY=$PY MAXPAR=$MAXPAR ./run_k10000_unweighted.sh > logs/k10000.log 2>&1 || die "K = 10000 comparisons"
fi
if [[ $STAGE == algorithms || $STAGE == all ]]; then
  stamp "circuit-selection algorithms"
  jobs=()
  for seed in 0 1 2; do
    jobs+=("$PY run_circuit_algorithms.py --seed $seed >> logs/algorithms_zero_seed${seed}.log 2>&1")
  done
  run_jobs "$MAXPAR" "${jobs[@]}" || die "algorithms"
fi
if [[ $STAGE == bfs || $STAGE == all ]]; then
  stamp "BFS circuit over training"
  $PY bfs_circuit_formation.py > logs/bfs_circuit_formation.log 2>&1 || die "bfs_circuit_formation"
fi
if [[ $STAGE == plot || $STAGE == all ]]; then
  stamp "plots and tables"
  $PY plot_results.py > logs/plot.log 2>&1 || die "plot_results"
  $PY plot_k10000.py > logs/plot_k10000.log 2>&1 || die "plot_k10000"
  $PY plot_pilot_per_node.py --K 10000 > logs/plot_pilot.log 2>&1 || die "plot_pilot_per_node"
  $PY plot_algorithms.py > logs/plot_algorithms.log 2>&1 || die "plot_algorithms"
  $PY bfs_circuit_formation.py --plot_only > logs/plot_bfs.log 2>&1 || die "bfs_circuit_formation --plot_only"
  $PY make_latex_tables.py > logs/tables.log 2>&1 || die "make_latex_tables"
fi
stamp "stage $STAGE done"
exit
}
