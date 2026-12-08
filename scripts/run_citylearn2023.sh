#!/usr/bin/env bash
# Run Challenge-2023 tooling with the optional .venv-citylearn2023 (Python 3.10 + CityLearn==2.1b12).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${ROOT}/.venv-citylearn2023"
PY_UV="${HOME}/.local/share/uv/python/cpython-3.10.18-linux-x86_64-gnu/bin/python3.10"

if [[ ! -d "$VENV" ]]; then
  echo "Missing $VENV"
  echo "Create with:"
  echo "  uv venv --python 3.10 .venv-citylearn2023"
  echo "  uv pip install --python .venv-citylearn2023 --no-deps 'CityLearn==2.1b12'"
  echo "  uv pip install --python .venv-citylearn2023 'pandas==1.5.3' 'numpy<1.24' gym simplejson requests 'torch' --index-url https://download.pytorch.org/whl/cpu"
  exit 1
fi

# Avoid AppImage PYTHONHOME hijacks in some IDEs.
export VIRTUAL_ENV="$VENV"
export PYTHONPATH="${VENV}/lib/python3.10/site-packages:${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
unset PYTHONHOME || true

if [[ -x "$PY_UV" ]]; then
  exec env -u PYTHONHOME "$PY_UV" "$@"
fi
exec "$VENV/bin/python" "$@"
