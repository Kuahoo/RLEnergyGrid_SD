#!/usr/bin/env bash
# Fan-out SAC real-data seeds. Default MAX_PARALLEL=1 on cuda (one L40).
# For multi-GPU nodes: DEVICE=cuda MAX_PARALLEL=2 GPU_LIST=0,1 …
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SEEDS_CSV="${1:-0,1,2,3,4}"
DEVICE="${DEVICE:-cuda}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

mkdir -p results_sac_real/logs
if [[ ! -f data/processed_real/pv.npy ]]; then
  PYTHONPATH=src python scripts/fetch_real_data.py --proxy
  PYTHONPATH=src python scripts/build_real_processed.py
fi

IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
pids=()
running=0
for SEED in "${SEEDS[@]}"; do
  SEED="$(echo "$SEED" | tr -d '[:space:]')"
  [[ -z "$SEED" ]] && continue
  log="results_sac_real/logs/sac_real_seed_${SEED}.log"
  echo "→ SAC seed=$SEED → $log"
  nohup bash tide/launch_sac_real_seed.sh "$SEED" "$DEVICE" >"$log" 2>&1 &
  pids+=("$!")
  running=$((running + 1))
  if (( running >= MAX_PARALLEL )); then
    wait "${pids[0]}"
    pids=("${pids[@]:1}")
    running=$((running - 1))
  fi
done
for pid in "${pids[@]}"; do wait "$pid" || true; done
echo "SAC real-data fan-out done."
