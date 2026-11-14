#!/bin/bash
# Rerun after making addition edges connectors (destination membership; incremental_circuits docstring).
# Scores are unchanged; greedy orders, circuits and their evaluations are recomputed:
#   1. zero corruption: every task and K (6 methods), task Jaccard, per-sample variants at K=10000 on the
#      weighted tasks
#   2. random corruption, weighted tasks, K=10000 (6 methods + per-sample); zero-vs-random circuit Jaccard
#   3. corrupted-activation patching, weighted tasks, K=10000, both corruptions
#   4. circuit-selection algorithms (top-K / longest path / greedy), zero corruption, all tasks and K
#   5. figures and summaries
# The previous orders / results / figures are in backup_addition_edges_ranked/.
# Usage: PY=<python> MAXPAR=2 ./run_destination_membership.sh
{  # parsed as a whole before running, so editing the file mid-run cannot change a running pipeline
PY=${PY:-python}
MAXPAR=${MAXPAR:-2}
cd "$(dirname "$0")"
mkdir -p logs
WEIGHTED="dijkstra mst_prim bellman_ford"
PER_SAMPLE="weight_grad-per_sample EAP-per_sample EAP-IG-per_sample"
PATCH_METHODS="weight weight_grad EAP EAP-IG EAP-lib EAP-IG-lib"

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

[[ -d backup_addition_edges_ranked/orders ]] || die "no backup in backup_addition_edges_ranked/"
rm -f orders/*.pt results/{zero,random,patch_zero,patch_random,cross,task_jaccard_zero,task_jaccard_random}_seed*.jsonl \
      results/summary.md results/ablation_summary.md results/abs_mode_summary.md results/algorithms_zero_seed*.jsonl

stamp "zero corruption"
jobs=()
for seed in 0 1 2; do
  jobs+=("{ $PY run_circuits.py --seed $seed --corruption zero && \
            $PY run_circuits.py --seed $seed --corruption zero --methods $PER_SAMPLE --tasks $WEIGHTED --Ks 10000 && \
            $PY run_circuits.py --seed $seed --corruption zero --task_jaccard; } \
          >> logs/dm_zero_seed${seed}.log 2>&1")
done
run_jobs "$MAXPAR" "${jobs[@]}" || die "zero corruption"

stamp "random corruption (weighted tasks, K=10000)"
jobs=()
for seed in 0 1 2; do
  jobs+=("{ $PY run_circuits.py --seed $seed --corruption random --tasks $WEIGHTED --Ks 10000 && \
            $PY run_circuits.py --seed $seed --corruption random --methods $PER_SAMPLE --tasks $WEIGHTED --Ks 10000 && \
            $PY run_circuits.py --seed $seed --cross_corruption --tasks $WEIGHTED --Ks 10000; } \
          >> logs/dm_random_seed${seed}.log 2>&1")
done
run_jobs "$MAXPAR" "${jobs[@]}" || die "random corruption"

stamp "patching (weighted tasks, K=10000)"
jobs=()
for seed in 0 1 2; do for corr in zero random; do
  jobs+=("$PY run_circuits.py --seed $seed --corruption $corr --ablation patch --tasks $WEIGHTED --Ks 10000 \
          --methods $PATCH_METHODS >> logs/dm_patch_${corr}_seed${seed}.log 2>&1")
done; done
run_jobs "$MAXPAR" "${jobs[@]}" || die "patching"

stamp "circuit-selection algorithms"
jobs=()
for seed in 0 1 2; do
  jobs+=("$PY run_circuit_algorithms.py --seed $seed >> logs/dm_algorithms_zero_seed${seed}.log 2>&1")
done
run_jobs "$MAXPAR" "${jobs[@]}" || die "algorithms"

stamp "plots"
$PY plot_results.py --corruptions zero > logs/dm_plot_results.log 2>&1 || die "plot_results"
$PY plot_algorithms.py > logs/dm_plot_algorithms.log 2>&1 || die "plot_algorithms"
$PY compare_destination_membership.py > logs/dm_compare.log 2>&1 || die "compare_destination_membership"
stamp "done"
}
