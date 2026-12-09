#!/usr/bin/env bash
# Rebuild from source with the invoking environment and inherited CPU affinity.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
project_root="$(cd "$here/../../.." && pwd)"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${PYTHON:-python}" -B "$here/build_nb.py" "$here/${1:-nb01}.py" \
  "$here/../${2:-01_evanescence_and_curvature}.ipynb"
