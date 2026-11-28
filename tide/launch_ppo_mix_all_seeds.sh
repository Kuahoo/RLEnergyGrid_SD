#!/usr/bin/env bash
# Fan-out PPO mix training for seeds 0..4 (prefer separate TIDE L40 jobs instead).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p results_ppo_mix/logs
for SEED in 0 1 2 3 4; do
  nohup bash tide/launch_ppo_mix_seed.sh "$SEED" 0 \
    >"results_ppo_mix/logs/ppo_mix_seed_${SEED}.log" 2>&1 &
  echo "queued PPO mix seed=$SEED pid=$!"
done
echo "Launched 5 PPO mix jobs into results_ppo_mix/. Prefer one L40 job per seed on TIDE."
wait
