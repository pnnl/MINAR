#!/bin/bash
# Extends the K = 10000 comparisons of run_destination_membership.sh (weighted tasks only) to the unweighted
# tasks, so that every comparison covers all seven tasks at K = 10000:
#   1. |score| per graph (`<method>-per_sample`), zero and random corruption
#   2. random corruption (6 methods) and the zero-vs-random circuit Jaccard (all tasks)
#   3. corrupted-activation patching, both corruptions
#   4. |score| per node (pilot_per_node.py, seed 0, zero corruption; cached per-node scores)
#   5. K = 10000 figures (plot_k10000.py) and the per-node pilot figure
# Scores are unchanged; only greedy orders, circuits and evaluations are computed. Rows already present are
# skipped (run_circuits.py resumes), so the weighted-task rows are not recomputed.
# Usage: PY=<python> MAXPAR=2 ./run_k10000_unweighted.sh
{  # parsed as a whole before running, so editing the file mid-run cannot change a running pipeline
PY=${PY:-python}
MAXPAR=${MAXPAR:-2}
cd "$(dirname "$0")"
mkdir -p logs
UNWEIGHTED="bfs dfs articulation_points bridges"
PER_SAMPLE="weight_grad-per_sample EAP-per_sample EAP-IG-per_sample"
METHODS="weight weight_grad EAP EAP-IG EAP-lib EAP-IG-lib"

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

stamp "zero and random corruption (unweighted tasks, K=10000)"
jobs=()
for seed in 0 1 2; do
  jobs+=("{ $PY run_circuits.py --seed $seed --corruption zero --methods $PER_SAMPLE --tasks $UNWEIGHTED --Ks 10000 && \
            $PY run_circuits.py --seed $seed --corruption random --methods $METHODS --tasks $UNWEIGHTED --Ks 10000 && \
            $PY run_circuits.py --seed $seed --corruption random --methods $PER_SAMPLE --tasks $UNWEIGHTED --Ks 10000 && \
            $PY run_circuits.py --seed $seed --cross_corruption --Ks 10000; } \
          >> logs/k10k_seed${seed}.log 2>&1")
done
run_jobs "$MAXPAR" "${jobs[@]}" || die "zero / random corruption"

stamp "patching (unweighted tasks, K=10000)"
jobs=()
for seed in 0 1 2; do for corr in zero random; do
  jobs+=("$PY run_circuits.py --seed $seed --corruption $corr --ablation patch --tasks $UNWEIGHTED --Ks 10000 \
          --methods $METHODS >> logs/k10k_patch_${corr}_seed${seed}.log 2>&1")
done; done
run_jobs "$MAXPAR" "${jobs[@]}" || die "patching"

stamp "per-node |score| (seed 0, all tasks, K=10000)"
$PY pilot_per_node.py --methods weight_grad EAP EAP-IG --Ks 10000 > logs/k10k_pilot_per_node.log 2>&1 \
  || die "pilot_per_node"

stamp "plots"
$PY plot_k10000.py > logs/k10k_plot.log 2>&1 || die "plot_k10000"
$PY plot_pilot_per_node.py --K 10000 > logs/k10k_plot_pilot.log 2>&1 || die "plot_pilot_per_node"
stamp "done"
}
