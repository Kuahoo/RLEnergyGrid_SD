#!/usr/bin/env bash
# Run Challenge-2023 tooling with .venv-citylearn2023 (Python 3.10 + CityLearn==2.1b12).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${ROOT}/.venv-citylearn2023"

if [[ ! -d "$VENV" ]]; then
  echo "Missing $VENV"
  echo "On TIDE / local:"
  echo "  python3.10 -m venv .venv-citylearn2023   # or: uv venv --python 3.10 .venv-citylearn2023"
  echo "  source .venv-citylearn2023/bin/activate"
  echo "  pip install 'CityLearn==2.1b12' 'stable-baselines3==2.3.2' gymnasium shimmy torch --index-url https://download.pytorch.org/whl/cpu"
  echo "  # if CityLearn pin fails on pandas wheels: pip install --no-deps 'CityLearn==2.1b12' && pip install 'pandas==1.5.3' 'numpy<1.24' gym simplejson requests"
  exit 1
fi

# Resolve venv interpreter (prefer activated VIRTUAL_ENV if it is this project venv).
PY="${VENV}/bin/python"
if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  # Allow already-activated .venv-citylearn2023 on TIDE Jupyter
  if [[ "$(cd "${VIRTUAL_ENV}" && pwd)" == "$(cd "${VENV}" && pwd)" ]]; then
    PY="${VIRTUAL_ENV}/bin/python"
  fi
fi
if [[ ! -x "$PY" ]]; then
  echo "No python at $PY"
  exit 1
fi

# Put this repo's src first; let the venv python provide site-packages.
export VIRTUAL_ENV="$VENV"
export PATH="${VENV}/bin:${PATH}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
unset PYTHONHOME || true

# Fail fast if core imports break (missing SB3 or numpy/pandas ABI mismatch).
if ! "$PY" -c "import numpy, pandas, citylearn, stable_baselines3" 2>/tmp/cl2023_import_err; then
  echo "ERROR: CityLearn stack not importable in $PY"
  echo "---- import traceback (tail) ----"
  tail -n 20 /tmp/cl2023_import_err || true
  echo "----"
  if grep -q "numpy.dtype size changed" /tmp/cl2023_import_err 2>/dev/null; then
    echo "Detected numpy/pandas binary mismatch. Fix with:"
    echo "  pip uninstall -y numpy pandas"
    echo "  pip install 'numpy==1.23.5' 'pandas==1.5.3'"
    echo "  pip install -r requirements-citylearn2023.txt"
  else
    echo "Install/repair .venv-citylearn2023:"
    echo "  source .venv-citylearn2023/bin/activate"
    echo "  pip install -r requirements-citylearn2023.txt"
  fi
  exit 1
fi

exec "$PY" "$@"
