#!/bin/bash
# Rebuild and execute one notebook from its percent-format source.
#   notebooks/fourier_modal/_build/build.sh nb01 01_exact_and_fourier_modes
# Run with the photonics-dl environment active (needs nbformat, nbconvert, ipykernel, mpmath).
set -e
here="$(cd "$(dirname "$0")" && pwd)"
python "$here/build_nb.py" "$here/$1.py" "$here/../$2.ipynb"
cd "$here/.." && jupyter nbconvert --to notebook --execute --inplace "$2.ipynb" --ExecutePreprocessor.timeout=1800
