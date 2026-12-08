#!/usr/bin/env bash
# Parallel PPO seeds on CityLearn Challenge 2023 (CPU by default).
#
#   bash tide/launch_ppo_citylearn2023_parallel.sh
#   bash tide/launch_ppo_citylearn2023_parallel.sh 0,1,2,3,4
#   DEVICE=cpu MAX_PARALLEL=4 TIMESTEPS=200000 bash tide/launch_ppo_citylearn2023_parallel.sh 0,1,2,3,4
#
# Prefer DEVICE=cpu for fan-out on one TIDE node. Use MAX_PARALLEL=1 with cuda.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SEEDS_CSV="${1:-0,1,2,3,4}"
DEVICE="${DEVICE:-cpu}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
TIMESTEPS="${TIMESTEPS:-200000}"
RESULTS="${RESULTS_DIR:-results_ppo_citylearn2023}"
SCHEMA="${CITYLEARN_SCHEMA:-data/raw/citylearn_challenge_2023_sdge/schema.json}"

mkdir -p "$RESULTS/logs"

if [[ ! -f "$SCHEMA" ]]; then
  echo "Preparing Challenge 2023 + SDG&E TOU schema…"
  bash scripts/run_citylearn2023.sh scripts/prepare_citylearn_2023_sdge.py
fi

IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
echo "Parallel PPO CityLearn2023 seeds=(${SEEDS[*]}) device=$DEVICE max_parallel=$MAX_PARALLEL timesteps=$TIMESTEPS"

running=0
pids=()
for SEED in "${SEEDS[@]}"; do
  SEED="$(echo "$SEED" | tr -d '[:space:]')"
  [[ -z "$SEED" ]] && continue
  log="$RESULTS/logs/ppo_citylearn2023_seed_${SEED}.log"
  echo "→ launch seed=$SEED log=$log"
  nohup bash tide/launch_ppo_citylearn2023_seed.sh "$SEED" "$DEVICE" "$TIMESTEPS" >"$log" 2>&1 &
  pids+=("$!")
  running=$((running + 1))
  if (( running >= MAX_PARALLEL )); then
    wait "${pids[0]}" || echo "WARNING: pid ${pids[0]} exited non-zero"
    pids=("${pids[@]:1}")
    running=$((running - 1))
  fi
done

echo "Waiting for ${#pids[@]} remaining jobs…"
for pid in "${pids[@]}"; do
  wait "$pid" || echo "WARNING: pid $pid exited non-zero"
done

echo "All requested CityLearn2023 PPO seeds finished under $RESULTS/"
echo "Logs: $RESULTS/logs/"
