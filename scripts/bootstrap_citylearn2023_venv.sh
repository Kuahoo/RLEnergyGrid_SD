#!/usr/bin/env bash
# Create/repair .venv-citylearn2023 with ABI-safe numpy/pandas for CityLearn==2.1b12.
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
python -m pip install -U pip setuptools wheel

echo "Forcing numpy/pandas pins (fixes dtype size changed)…"
python -m pip uninstall -y numpy pandas 2>/dev/null || true
python -m pip install --force-reinstall --no-cache-dir 'numpy==1.23.5' 'pandas==1.5.3'

echo "Installing CityLearn==2.1b12 without letting it change numpy/pandas…"
python -m pip install --no-deps 'CityLearn==2.1b12' || \
  python -m pip install --no-deps 'CityLearn==2.1b12'

python -m pip install -c constraints-citylearn2023.txt \
  'gym==0.26.2' 'gymnasium==0.29.1' 'shimmy==1.3.0' \
  simplejson requests natsort pyyaml pillow matplotlib scikit-learn scipy

# SB3 + torch under the same numpy constraint
python -m pip install -c constraints-citylearn2023.txt 'stable-baselines3==2.3.2'
python -m pip install -c constraints-citylearn2023.txt torch \
  --index-url https://download.pytorch.org/whl/cpu || \
  python -m pip install -c constraints-citylearn2023.txt torch

echo "Verifying imports…"
python - <<'PY'
import numpy, pandas, citylearn, gym, gymnasium, stable_baselines3
print("numpy", numpy.__version__)
print("pandas", pandas.__version__)
print("citylearn OK; sb3 OK")
assert numpy.__version__.startswith("1.23"), numpy.__version__
assert pandas.__version__.startswith("1.5"), pandas.__version__
PY

echo "Bootstrap complete. Next:"
echo "  DEVICE=cpu MAX_PARALLEL=4 bash tide/launch_ppo_citylearn2023_parallel.sh 0,1,2,3,4"
