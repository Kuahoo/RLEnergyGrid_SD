#!/usr/bin/env bash
# One SAC seed on real data (prefer 1x L40 per job — not parallel on one GPU).
set -euo pipefail
SEED="${1:?usage: launch_sac_real_seed.sh <seed> [device]}"
DEVICE="${2:-cuda}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH=src
export SDGE_DEVICE="$DEVICE"
mkdir -p results_sac_real/logs
if [[ "$DEVICE" == "cuda" ]]; then
  export SDGE_REQUIRE_CUDA=1
  python tide/check_gpu.py
fi
python scripts/train_sac.py \
  --config-base configs/default.yaml \
  --config configs/real_data.yaml \
  --config configs/sac_real.yaml \
  --seed "$SEED" \
  --device "$DEVICE"
