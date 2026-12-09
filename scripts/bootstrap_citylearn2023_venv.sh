#!/usr/bin/env bash
# Create/repair .venv-citylearn2023 for Challenge 2023 + SB3 PPO.
# Fixes numpy.dtype / pandas binary incompatibility by force-pinning a matched pair.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENV="${ROOT}/.venv-citylearn2023"

if [[ ! -d "$VENV" ]]; then
  echo "Creating $VENV (need python3.10)…"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.10 "$VENV"
  else
    python3.10 -m venv "$VENV"
  fi
fi

# shellcheck disable=SC1091
source "${VENV}/bin/activate"
python -m pip install -U 'pip>=24' setuptools wheel

echo "==> Wiping broken numpy/pandas…"
python -m pip uninstall -y numpy pandas 2>/dev/null || true
python -m pip uninstall -y numpy pandas 2>/dev/null || true

echo "==> Installing matched numpy/pandas (1.26.4 / 2.0.3)…"
python -m pip install --force-reinstall --no-cache-dir \
  'numpy==1.26.4' 'pandas==2.0.3'

echo "==> Checking pandas import before continuing…"
python - <<'PY'
import numpy as np
import pandas as pd
print("numpy", np.__version__, "pandas", pd.__version__)
pd.DataFrame({"a": [1.0]})  # touches compiled paths
print("pandas/numpy OK")
PY

echo "==> CityLearn==2.1b12 (--no-deps so it cannot pin ancient pandas)…"
python -m pip install --no-deps --force-reinstall 'CityLearn==2.1b12'

echo "==> Gym / SB3 / utils under constraints…"
python -m pip install -c constraints-citylearn2023.txt \
  'gym==0.26.2' 'gymnasium==0.29.1' 'shimmy==1.3.0' \
  simplejson requests natsort pyyaml pillow \
  'stable-baselines3==2.3.2'

echo "==> Torch (CPU wheel if available), constrained…"
python -m pip install -c constraints-citylearn2023.txt \
  torch --index-url https://download.pytorch.org/whl/cpu \
  || python -m pip install -c constraints-citylearn2023.txt torch

# Re-assert pins in case a dependency tried to move them.
python -m pip install --force-reinstall --no-cache-dir \
  'numpy==1.26.4' 'pandas==2.0.3'

echo "==> Final verification…"
python - <<'PY'
import numpy as np
import pandas as pd
import citylearn
import gym
import gymnasium
import stable_baselines3
from citylearn.citylearn import CityLearnEnv
print("numpy", np.__version__)
print("pandas", pd.__version__)
print("citylearn", getattr(citylearn, "__version__", "?"))
print("sb3", stable_baselines3.__version__)
assert np.__version__ == "1.26.4", np.__version__
assert pd.__version__ == "2.0.3", pd.__version__
print("ALL IMPORTS OK")
PY

echo
echo "Bootstrap complete. Run:"
echo "  source .venv-citylearn2023/bin/activate"
echo "  DEVICE=cpu MAX_PARALLEL=4 bash tide/launch_ppo_citylearn2023_parallel.sh 0,1,2,3,4"
