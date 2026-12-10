#!/usr/bin/env bash
# Fine-tune one PPO seed on CityLearn 2023 with shaped SDG&E-proxy reward.
#
#   bash tide/launch_ppo_citylearn2023_finetune_seed.sh 0
#   bash tide/launch_ppo_citylearn2023_finetune_seed.sh 0 cpu 100000
set -euo pipefail
SEED="${1:?usage: launch_ppo_citylearn2023_finetune_seed.sh <seed> [device] [timesteps]}"
DEVICE="${2:-cpu}"
TIMESTEPS="${3:-100000}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SCHEMA="${CITYLEARN_SCHEMA:-data/citylearn_challenge_2023_phase_2_local_evaluation/schema.json}"
RESUME_ROOT="${RESUME_RESULTS_DIR:-results_ppo_citylearn2023}"
RESULTS="${RESULTS_DIR:-results_ppo_citylearn2023_ft}"
RESUME_CKPT="${RESUME_ROOT}/seed_${SEED}/ppo_citylearn2023.zip"
W_BILL="${W_BILL:-0.01}"
W_SURV="${W_SURV:-1.0}"
LR="${FT_LR:-1e-4}"
REWARD_MODE="${REWARD_MODE:-outage_gated}"
ISLAND_SHIELD="${ISLAND_SHIELD:-1}"
SHIELD_FLAG=""
if [[ "$ISLAND_SHIELD" == "1" ]]; then
  SHIELD_FLAG="--island-shield"
fi

if [[ ! -f "$RESUME_CKPT" ]]; then
  echo "Missing resume checkpoint: $RESUME_CKPT"
  exit 1
fi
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
export PYTHONUNBUFFERED=1

echo "FT PPO CityLearn2023 seed=$SEED device=$DEVICE timesteps=$TIMESTEPS reward_mode=$REWARD_MODE shield=$ISLAND_SHIELD resume=$RESUME_CKPT"
bash scripts/run_citylearn2023.sh scripts/train_ppo_citylearn2023.py \
  --schema "$SCHEMA" \
  --seed "$SEED" \
  --device "$DEVICE" \
  --timesteps "$TIMESTEPS" \
  --results-dir "$RESULTS" \
  --resume "$RESUME_CKPT" \
  --shaped-reward \
  --reward-mode "$REWARD_MODE" \
  --w-bill "$W_BILL" \
  --w-surv "$W_SURV" \
  --learning-rate "$LR" \
  $SHIELD_FLAG
