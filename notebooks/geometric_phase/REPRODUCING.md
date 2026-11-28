# Reproducing the geometric-phase notebooks

The executed notebooks contain their figures and numerical output. Their canonical sources are
the percent-format files under `_build/`; regenerate rather than editing an `.ipynb` directly.
The independent C++ source and its mathematical scope are documented in `cpp/README.md`.

## Python and C++ environments

The workstation uses `/home/mengren/anaconda3/envs/photonics-dl/bin/python`. Notebook generation
requires NumPy, Matplotlib, nbformat, nbclient, and ipykernel. SciPy is used by the existing modal
solver. Pytest runs the focused checks. These dependencies are installed in the project environment.

For a different machine, activate an environment containing these packages and set `PYTHON` to
that environment's interpreter. The builder explicitly launches that interpreter as its kernel;
an unrelated default Jupyter kernel is not used.

The C++ FEM needs a C++17 compiler and the standard library only. No system compiler was initially
present on this workstation. A separate Conda compiler environment was installed without changing
the Python scientific environment or using system administrator privileges:

```bash
conda create --yes --prefix "$HOME/anaconda3/envs/photonics-cpp" \
  --override-channels -c conda-forge gxx_linux-64
export CXX="$HOME/anaconda3/envs/photonics-cpp/bin/x86_64-conda-linux-gnu-g++"
```

On a machine with a system compiler, `CXX=g++` or `CXX=clang++` suffices. The wrapper records the
compiler version, flags, and source hash. Binaries live in the ignored `cpp/_build/` directory;
source, rather than a platform-specific executable, is the deliverable.

## Execution

Run from this worktree's repository root. Keep physical CPUs and competing workloads in mind;
the following affinity matches the small validation runs used for these notebooks:

```bash
export PYTHON="$HOME/anaconda3/envs/photonics-dl/bin/python"
export CXX="$HOME/anaconda3/envs/photonics-cpp/bin/x86_64-conda-linux-gnu-g++"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0,4,8,12 bash notebooks/geometric_phase/_build/build.sh nb01 01_polarization_loop
taskset -c 0,4,8,12 bash notebooks/geometric_phase/_build/build.sh nb02 02_rotated_waveplates
taskset -c 0,4,8,12 bash notebooks/geometric_phase/_build/build.sh nb03 03_fullwave_waveplates
taskset -c 0,4,8,12 bash notebooks/geometric_phase/_build/build.sh nb04 04_patterned_devices_fdtd
taskset -c 0,4,8,12 "$PYTHON" -B scripts/notebook_toc.py
taskset -c 0,4,8,12 "$PYTHON" -B -m pytest -q \
  tests/test_geometric_phase_waveplates.py tests/test_geometric_phase_fem.py \
  tests/test_geometric_phase_maxwell.py tests/test_notebook_toc.py
```

Each execution writes its own small JSON record under `results/` and embeds its figures in the
notebook. Notebook metadata contains the source digest and execution time. Stored numbers describe
the explicitly stated model and discretization; an assembled-system residual alone is not an
estimate of continuum error.

Notebook 04 analyzes the stored 3D simulation records and exports its figures. It does not launch
Meep. Recomputing the full-wave records requires the separate environment and resource controls in
[`FDTD_REPRODUCING.md`](FDTD_REPRODUCING.md). The optional Meep tests also run in that environment.

## Session authorization and shared resources

The user confirmed memory stability on November 29, 2026. The earlier hardware-fault warning is
retained as history in the main checkout's HANDOFF.md, whose standing rules were updated to record
that confirmation. Check live workload and `~/work/RUNNING.md` before any substantial campaign.

The user's latest authorization allows commits, PR creation, and merges, but requires approval
before each push to GitHub. Stage explicit paths. The restrictions on private references, deletion,
and unrelated uncommitted work continue to apply. No heavy simulation is required merely to read
or read the four notebooks. Rebuilding notebook 04's plots uses its saved numerical data.
