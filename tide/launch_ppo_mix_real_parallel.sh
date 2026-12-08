#!/usr/bin/env bash
# Parallel PPO mix seeds on REAL data (CPU by default — safe to fan out on one TIDE node).
#
#   bash tide/launch_ppo_mix_real_parallel.sh            # seeds 0,2,3,6,7
#   bash tide/launch_ppo_mix_real_parallel.sh 0,1,2,3,4
#   MAX_PARALLEL=3 DEVICE=cpu bash tide/launch_ppo_mix_real_parallel.sh
#
# Prefer DEVICE=cpu for parallel. Only use cuda with MAX_PARALLEL=1 on a single L40.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SEEDS_CSV="${1:-0,2,3,6,7}"
DEVICE="${DEVICE:-cpu}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"

mkdir -p results_ppo_mix_real/logs data/processed_real

if [[ ! -f data/processed_real/pv.npy ]]; then
  echo "Building data/processed_real (fetch --proxy if raw CSVs missing)…"
  if [[ ! -f data/raw/pvwatts_sandiego.csv ]]; then
    PYTHONPATH=src python scripts/fetch_real_data.py --proxy
  fi
  PYTHONPATH=src python scripts/build_real_processed.py
fi

IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
echo "Parallel PPO real-data seeds=(${SEEDS[*]}) device=$DEVICE max_parallel=$MAX_PARALLEL"

running=0
pids=()
for SEED in "${SEEDS[@]}"; do
  SEED="$(echo "$SEED" | tr -d '[:space:]')"
  [[ -z "$SEED" ]] && continue
  log="results_ppo_mix_real/logs/ppo_mix_real_seed_${SEED}.log"
  echo "→ launch seed=$SEED log=$log"
  nohup bash tide/launch_ppo_mix_real_seed.sh "$SEED" "$DEVICE" >"$log" 2>&1 &
  pids+=("$!")
  running=$((running + 1))
  if (( running >= MAX_PARALLEL )); then
    wait "${pids[0]}"
    pids=("${pids[@]:1}")
    running=$((running - 1))
  fi
done

echo "Waiting for ${#pids[@]} remaining jobs…"
for pid in "${pids[@]}"; do
  wait "$pid" || echo "WARNING: pid $pid exited non-zero"
done
echo "All requested seeds finished. Eval with:"
echo "  PYTHONPATH=src python scripts/evaluate_all.py --config-base configs/default.yaml --config configs/ppo_mix_real.yaml --results-dir results_ppo_mix_real --seeds $SEEDS_CSV"
