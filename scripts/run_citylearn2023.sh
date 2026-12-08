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

# Fail fast with a clear message if SB3 missing (common on fresh TIDE venvs).
if ! "$PY" -c "import citylearn, stable_baselines3" 2>/dev/null; then
  echo "ERROR: CityLearn and/or stable-baselines3 not importable in $PY"
  echo "Install into .venv-citylearn2023:"
  echo "  source .venv-citylearn2023/bin/activate"
  echo "  pip install 'stable-baselines3==2.3.2' gymnasium shimmy"
  echo "  pip install 'CityLearn==2.1b12' || pip install --no-deps 'CityLearn==2.1b12'"
  "$PY" -c "import citylearn, stable_baselines3" || true
  exit 1
fi

exec "$PY" "$@"
