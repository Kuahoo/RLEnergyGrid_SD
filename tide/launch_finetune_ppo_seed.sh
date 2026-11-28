#!/usr/bin/env bash
# Fine-tune PPO from results/ppo/seed_K/best_model.zip on 1x L40.
# Writes to results_finetune/ppo/seed_K/
set -euo pipefail
SEED="${1:?usage: launch_finetune_ppo_seed.sh <seed> [gpu_index]}"
GPU_INDEX="${2:-0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export SDGE_REQUIRE_CUDA=1
export SDGE_DEVICE=cuda
export PYTHONPATH=src
mkdir -p results_finetune/logs results/logs
python tide/check_gpu.py
# Merge tide device overlay then finetune survival/resume knobs via two-step load:
# train script only accepts one --config, so finetune.yaml already sets device: cuda.
python scripts/train_ppo.py \
  --config-base configs/default.yaml \
  --config configs/finetune.yaml \
  --seed "$SEED" \
  --resume \
  --resume-dir results \
  --device cuda
