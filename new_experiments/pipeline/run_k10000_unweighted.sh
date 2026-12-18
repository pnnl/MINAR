#!/bin/bash
# The comparisons at K = 10000 (greedy circuits; zero corruption with zero-weight ablation and |score| after summing
# is the default they are compared with):
#   1. |score| per graph (`<method>-per_sample`), zero and random corruption
#   2. random corruption and the zero-vs-random circuit Jaccard
#   3. corrupted-activation patching, both corruptions
#   4. |score| per node (pilot_per_node.py, zero corruption, seeds 0-2; cached per-node scores)
# for TASKS (default: all seven tasks). Needs the scores of score_salsa_clrs.py (both abs modes); figures and
# tables come from plot_k10000.py, plot_pilot_per_node.py and make_latex_tables.py (run_all.sh plot).
# Rows already present are skipped (run_circuits.py resumes).
# Usage: PY=<python> MAXPAR=2 [TASKS="bfs dfs ..."] ./run_k10000_unweighted.sh
{  # parsed as a whole before running, so editing the file mid-run cannot change a running pipeline
PY=${PY:-python}
MAXPAR=${MAXPAR:-2}
cd "$(dirname "$0")"
mkdir -p logs
TASKS=${TASKS:-"bfs dfs dijkstra mst_prim bellman_ford articulation_points bridges"}
PER_SAMPLE="weight_grad-per_sample EAP-per_sample EAP-IG-per_sample"
METHODS="weight weight_grad EAP EAP-IG"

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

stamp "per-graph |score| and random corruption (K=10000)"
jobs=()
for seed in 0 1 2; do
  jobs+=("{ $PY run_circuits.py --seed $seed --corruption zero --methods $PER_SAMPLE --tasks $TASKS --Ks 10000 && \
            $PY run_circuits.py --seed $seed --corruption random --methods $METHODS --tasks $TASKS --Ks 10000 && \
            $PY run_circuits.py --seed $seed --corruption random --methods $PER_SAMPLE --tasks $TASKS --Ks 10000 && \
            $PY run_circuits.py --seed $seed --cross_corruption --methods $METHODS --tasks $TASKS --Ks 10000; } \
          >> logs/k10k_seed${seed}.log 2>&1")
done
run_jobs "$MAXPAR" "${jobs[@]}" || die "zero / random corruption"

stamp "patching (K=10000)"
jobs=()
for seed in 0 1 2; do for corr in zero random; do
  jobs+=("$PY run_circuits.py --seed $seed --corruption $corr --ablation patch --tasks $TASKS --Ks 10000 \
          --methods $METHODS >> logs/k10k_patch_${corr}_seed${seed}.log 2>&1")
done; done
run_jobs "$MAXPAR" "${jobs[@]}" || die "patching"

stamp "per-node |score| (zero corruption, K=10000)"
for seed in 0 1 2; do
  $PY pilot_per_node.py --seed $seed --tasks $TASKS --methods weight_grad EAP EAP-IG --Ks 10000 \
    >> logs/k10k_pilot_per_node.log 2>&1 || die "pilot_per_node seed $seed"
done
stamp "done"
}
