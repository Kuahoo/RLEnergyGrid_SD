#!/usr/bin/env bash
# Parallel fine-tune of CityLearn 2023 PPO seeds (CPU by default).
#
#   bash tide/launch_ppo_citylearn2023_finetune_parallel.sh
#   bash tide/launch_ppo_citylearn2023_finetune_parallel.sh 0,1,2,3,4
#   DEVICE=cpu MAX_PARALLEL=4 TIMESTEPS=100000 bash tide/launch_ppo_citylearn2023_finetune_parallel.sh 0,1,2,3,4
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SEEDS_CSV="${1:-0,1,2,3,4}"
DEVICE="${DEVICE:-cpu}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
TIMESTEPS="${TIMESTEPS:-100000}"
RESULTS="${RESULTS_DIR:-results_ppo_citylearn2023_ft}"
RESUME_ROOT="${RESUME_RESULTS_DIR:-results_ppo_citylearn2023}"
SCHEMA="${CITYLEARN_SCHEMA:-data/citylearn_challenge_2023_phase_2_local_evaluation/schema.json}"

mkdir -p "$RESULTS/logs"
export PYTHONUNBUFFERED=1
export CITYLEARN_SCHEMA="$SCHEMA"
export RESUME_RESULTS_DIR="$RESUME_ROOT"
export RESULTS_DIR="$RESULTS"

IFS=',' read -r -a SEEDS <<< "$SEEDS_CSV"
echo "Parallel FT PPO CityLearn2023 seeds=(${SEEDS[*]}) device=$DEVICE max_parallel=$MAX_PARALLEL timesteps=$TIMESTEPS"

running=0
pids=()
seed_for_pid=()
failed=0
for SEED in "${SEEDS[@]}"; do
  SEED="$(echo "$SEED" | tr -d '[:space:]')"
  [[ -z "$SEED" ]] && continue
  log="$RESULTS/logs/ppo_citylearn2023_ft_seed_${SEED}.log"
  echo "→ launch FT seed=$SEED log=$log"
  nohup bash tide/launch_ppo_citylearn2023_finetune_seed.sh "$SEED" "$DEVICE" "$TIMESTEPS" >"$log" 2>&1 &
  pids+=("$!")
  seed_for_pid+=("$SEED")
  running=$((running + 1))
  if (( running >= MAX_PARALLEL )); then
    if ! wait "${pids[0]}"; then
      echo "WARNING: seed=${seed_for_pid[0]} pid=${pids[0]} failed — last 40 log lines:"
      tail -n 40 "$RESULTS/logs/ppo_citylearn2023_ft_seed_${seed_for_pid[0]}.log" || true
      failed=$((failed + 1))
    fi
    pids=("${pids[@]:1}")
    seed_for_pid=("${seed_for_pid[@]:1}")
    running=$((running - 1))
  fi
done

echo "Waiting for ${#pids[@]} remaining jobs…"
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "WARNING: seed=${seed_for_pid[$i]} pid=${pids[$i]} failed — last 40 log lines:"
    tail -n 40 "$RESULTS/logs/ppo_citylearn2023_ft_seed_${seed_for_pid[$i]}.log" || true
    failed=$((failed + 1))
  fi
done

echo "Finished under $RESULTS/ (failures=$failed)"
echo "Logs: $RESULTS/logs/"
echo "Evaluate: bash scripts/run_citylearn2023.sh scripts/evaluate_citylearn2023.py --results-dir $RESULTS"
if (( failed > 0 )); then
  exit 1
fi
