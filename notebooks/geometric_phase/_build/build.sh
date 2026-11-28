#!/usr/bin/env bash
# Generate and execute from the percent-format source; inherit the caller's CPU affinity.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
project_root="$(cd "$here/../../.." && pwd)"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${PYTHON:-python}" -B "$here/build_nb.py" "$here/${1:-nb01}.py" \
  "$here/../${2:-01_polarization_loop}.ipynb"
