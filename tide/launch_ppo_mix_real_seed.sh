#!/usr/bin/env bash
# Single-seed PPO mix on real data. Default device=cpu (MLP-PPO; enables parallel seeds).
set -euo pipefail
SEED="${1:?usage: launch_ppo_mix_real_seed.sh <seed> [device]}"
DEVICE="${2:-cpu}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH=src
export SDGE_DEVICE="$DEVICE"
if [[ "$DEVICE" == "cuda" ]]; then
  export SDGE_REQUIRE_CUDA=1
  python tide/check_gpu.py
else
  unset SDGE_REQUIRE_CUDA || true
  export CUDA_VISIBLE_DEVICES=""
fi
mkdir -p results_ppo_mix_real/logs
python scripts/train_ppo.py \
  --config-base configs/default.yaml \
  --config configs/ppo_mix_real.yaml \
  --seed "$SEED" \
  --device "$DEVICE"
