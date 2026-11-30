#!/usr/bin/env bash
# High-risk-only PPO (shed/survival specialist). Writes results_ppo_mix_hr/ppo/seed_K/
set -euo pipefail
SEED="${1:?usage: launch_ppo_mix_hr_seed.sh <seed> [gpu_index]}"
GPU_INDEX="${2:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
# PPO+Mlp prefers CPU; leave GPU visible unused unless you pass --device cuda
export SDGE_DEVICE=cpu
unset SDGE_REQUIRE_CUDA || true
export PYTHONPATH=src
mkdir -p results_ppo_mix_hr/logs
python scripts/train_ppo.py \
  --config-base configs/default.yaml \
  --config configs/ppo_mix_hr.yaml \
  --seed "$SEED" \
  --device cpu
