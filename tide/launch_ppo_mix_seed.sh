#!/usr/bin/env bash
# From-scratch PPO on mix curriculum (survival-focused). Writes results_ppo_mix/ppo/seed_K/
set -euo pipefail
SEED="${1:?usage: launch_ppo_mix_seed.sh <seed> [gpu_index]}"
GPU_INDEX="${2:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export SDGE_REQUIRE_CUDA=1
export SDGE_DEVICE=cuda
export PYTHONPATH=src
mkdir -p results_ppo_mix/logs
python tide/check_gpu.py
python scripts/train_ppo.py \
  --config-base configs/default.yaml \
  --config configs/tide_l40.yaml \
  --config configs/ppo_mix.yaml \
  --seed "$SEED" \
  --device cuda
