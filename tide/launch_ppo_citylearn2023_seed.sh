#!/usr/bin/env bash
# One PPO seed on CityLearn Challenge 2023 (SDG&E TOU + Challenge outages).
# Uses scripts/run_citylearn2023.sh → Python 3.10 + CityLearn==2.1b12 + SB3.
#
#   bash tide/launch_ppo_citylearn2023_seed.sh 0
#   bash tide/launch_ppo_citylearn2023_seed.sh 0 cpu 200000
set -euo pipefail
SEED="${1:?usage: launch_ppo_citylearn2023_seed.sh <seed> [device] [timesteps]}"
DEVICE="${2:-cpu}"
TIMESTEPS="${3:-200000}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SCHEMA="${CITYLEARN_SCHEMA:-data/citylearn_challenge_2023_phase_2_local_evaluation/schema.json}"
RESULTS="${RESULTS_DIR:-results_ppo_citylearn2023}"

if [[ ! -f "$SCHEMA" ]]; then
  echo "Preparing Challenge 2023 schema…"
  bash scripts/run_citylearn2023.sh scripts/prepare_citylearn_2023_sdge.py \
    --out data/raw/citylearn_challenge_2023_sdge --central-agent
  SCHEMA="data/raw/citylearn_challenge_2023_sdge/schema.json"
fi

mkdir -p "$RESULTS/logs"
export CUDA_VISIBLE_DEVICES=""
if [[ "$DEVICE" == "cuda" ]]; then
  unset CUDA_VISIBLE_DEVICES || true
fi

echo "PPO CityLearn2023 seed=$SEED device=$DEVICE timesteps=$TIMESTEPS"
bash scripts/run_citylearn2023.sh scripts/train_ppo_citylearn2023.py \
  --schema "$SCHEMA" \
  --seed "$SEED" \
  --device "$DEVICE" \
  --timesteps "$TIMESTEPS" \
  --results-dir "$RESULTS"
