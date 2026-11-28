#!/usr/bin/env bash
# Fan-out fine-tunes for PPO+SAC × seeds 0..4 (prefer separate TIDE batch jobs).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p results_finetune/logs
for SEED in 0 1 2 3 4; do
  nohup bash tide/launch_finetune_ppo_seed.sh "$SEED" 0 \
    >"results_finetune/logs/ppo_ft_seed_${SEED}.log" 2>&1 &
  echo "queued PPO fine-tune seed=$SEED pid=$!"
  nohup bash tide/launch_finetune_sac_seed.sh "$SEED" 0 \
    >"results_finetune/logs/sac_ft_seed_${SEED}.log" 2>&1 &
  echo "queued SAC fine-tune seed=$SEED pid=$!"
done
echo "Launched 10 fine-tunes into results_finetune/. Prefer one L40 job per seed on TIDE."
wait
