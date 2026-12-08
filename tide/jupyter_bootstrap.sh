#!/usr/bin/env bash
# Run inside TIDE JupyterHub pytorch-notebook (1x L40, 8 CPU, 32GB).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -U pip
python -m pip install -e ".[dev]"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "n/a")
PY
PYTHONPATH=src python scripts/generate_synthetic_data.py
# Real-data path (proxy OK without NREL_API_KEY; set key for true PVWatts)
PYTHONPATH=src python scripts/fetch_real_data.py --proxy || true
PYTHONPATH=src python scripts/build_real_processed.py || true
echo "PPO parallel real-data: DEVICE=cpu MAX_PARALLEL=4 bash tide/launch_ppo_mix_real_parallel.sh 0,2,3,6,7"
echo "Notebook: notebooks/tide_real_data_parallel_train.ipynb"
