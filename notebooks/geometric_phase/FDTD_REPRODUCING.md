# Reproducing the patterned-device FDTD study

[`fdtd.py`](fdtd.py) controls **Meep's existing C++ FDTD engine** through its Python interface.
It constructs genuine three-dimensional periodic dielectric devices, advances all electromagnetic
field components, and measures their complex reflection and transmission matrices. It is not a
new in-house FDTD implementation. The independent C++ slab FEM remains documented separately in
[`cpp/README.md`](cpp/README.md).

## Environment and resource ownership

The installed interpreter is `/home/mengren/anaconda3/envs/photonics-meep/bin/python`. The checked
environment contains Meep 1.35.1, Python 3.12.16, and NumPy 2.5.5. Its Conda package is
`pymeep-1.35.1-nompi_py312h7a316d3_100`; `meep.is_single_precision()` returns `False`. This is a
serial, double-precision build. The Python controls do not require compiling another C++ binary.
The package also supplies `include/meep.hpp`, `lib/libmeep.so`, and `lib/pkgconfig/meep.pc` for
future native C++ experiments. No native driver is required to reproduce this study.

For a new installation, keep Meep separate from the main JAX environment. The official supported
route is [Conda installation](https://meep.readthedocs.io/en/latest/Installation/). An environment
with the same principal versions can be created with:

```bash
conda create --yes --name photonics-meep --override-channels -c conda-forge \
  'python=3.12.16' 'pymeep=1.35.1=nompi_py312h7a316d3_100' 'numpy=2.5.5' pytest
```

This pins the named packages, not every transitive dependency. The saved environment inventory is
[`results/fdtd_environment.json`](results/fdtd_environment.json). Do not run this installation command
over the existing environment merely to reproduce a result.

Read `~/work/RUNNING.md` and inspect current resource use before starting simulations. The user
confirmed RAM stability on November 29, 2026. The bounded campaign assigns one serial process to
each CPU in `0,4,12,16,20,24,28`; a separate unrotated-fin refinement uses CPU `8`. These are recorded
assignments for this campaign, not permanent ownership of those CPUs. Each process runs its four
source/reference simulations sequentially. Set BLAS and OpenMP thread counts to one. A job's JSON
records CPU affinity, elapsed time, and peak process RSS. Concurrent throughput must be measured;
independent jobs can still contend for cache and memory bandwidth.

## Lightweight checks and one new simulation

Run from the polarization-geometric-phase worktree root:

```bash
export PHOTONICS_MEEP_PYTHON="$HOME/anaconda3/envs/photonics-meep/bin/python"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 32 "$PHOTONICS_MEEP_PYTHON" -B -m pytest --noconftest -q \
  tests/test_geometric_phase_fdtd.py tests/test_geometric_phase_fdtd_reduced_reference.py
```

CPU `32` is an example for the lightweight checks; choose an available core. `--noconftest` avoids
the repository-wide `tests/conftest.py`, which imports JAX. JAX is not required by this isolated
Meep environment. The first module checks geometry, invalid inputs, and recovery of known
face-referenced Jones matrices from synthetic monitor fields without FDTD time stepping. The
second advances small one-dimensional vacuum references and compares their absolute fields and
area-scaled flux against preserved three-dimensional references. Neither establishes patterned-device
discretization accuracy. The main project environment skips these optional modules when Meep is
unavailable.
The recorded command, exit status, stdout, package versions, source hashes, and test count are in
[`results/fdtd_tests.json`](results/fdtd_tests.json).

For a new finite-fin result, select an unused output name and an available CPU:

```bash
taskset -c 0 "$PHOTONICS_MEEP_PYTHON" -B notebooks/geometric_phase/fdtd.py \
  --device fin --angle 30 --resolution 60 --wavelength 1 \
  --pml 0.6 --gap 0.4 --padding 0.4 --after-sources 40 --courant 0.5 \
  --frequency-width 0.5 \
  --output notebooks/geometric_phase/results/fdtd_followup/fin_a30_r60_repeat01.json
```

An existing destination is refused. The current driver serializes with nonfinite numbers forbidden
and creates the output exclusively, so a file created by another process during the simulation is
also preserved. Preserve original evidence and use a different filename for a repeated run; never
remove a result to make the command succeed. Assign only one writer to a destination. The device
choices are `vacuum`, `slab`, `fin`, `pair`, and `twisted`. `--angle` rotates
the single-fin preset; the pair and twisted presets have their own fixed orientations. Optional
`--shift-x` and `--shift-y` translate the objects for a grid-registration control. The validation
rejects objects crossing a periodic seam or the declared front/back bounding faces.

## Reduced vacuum references for expensive retries

[`fdtd_reduced_reference.py`](fdtd_reduced_reference.py) keeps both three-dimensional device
simulations and replaces the empty-cell calculations with one exact one-dimensional vacuum
reduction. Vacuum rotational symmetry supplies the second incident polarization. This optimization
is restricted to the driver's normal-incidence, transversely uniform vacuum reference; it is not
a dimensional reduction of the patterned device. The longitudinal grid, pulse, source and monitor
positions, time step, explicit zero Bloch vector, and observation time remain matched.

[`results/fdtd_reduced_reference_validation.json`](results/fdtd_reduced_reference_validation.json)
records absolute-field and area-scaled-flux checks for the slab, fin, pair, and twisted geometries.
Its full fin comparison retains identical device fields and complex Jones matrices within roundoff.
The scalar reflection-flux diagnostic changes: subtract incident flux from the total net front
flux instead of loading one-dimensional Fourier-flux data into a three-dimensional monitor.
That distinction produces a small finite-grid difference, which is recorded explicitly. The
electric-field subtraction used to extract the complex reflection matrix is unchanged.

The new driver captures its own and the frozen three-dimensional driver's hashes when imported,
before simulation begins, and exclusively creates a fresh output file. It imports the preserved
`a006f39` geometry, including its original cardinal-axis behavior. Halving the number of expensive
three-dimensional simulations is not a guarantee of half the wall time under concurrent load.
For a small repeat of the validation, use a new filename:

```bash
taskset -c 8 "$PHOTONICS_MEEP_PYTHON" -B notebooks/geometric_phase/fdtd_reduced_reference.py \
  --device fin --resolution 40 \
  --output notebooks/geometric_phase/results/fdtd_followup/fin_r40_reduced_reference_repeat01.json
```

## Campaign execution and evidence

[`campaigns/run_fdtd_devices.py`](campaigns/run_fdtd_devices.py) defines the bounded study. Its
saved manifest is [`results/fdtd/campaign.json`](results/fdtd/campaign.json). The plan includes
resolution refinement, a 90-degree square-lattice symmetry control, and changes to PML thickness,
duration, outer padding, Courant factor, grid registration, and source bandwidth. Pair and twisted
devices also receive duration and PML controls.

The original launch command, for a destination with no existing campaign manifest, is:

```bash
"$PHOTONICS_MEEP_PYTHON" -B notebooks/geometric_phase/campaigns/run_fdtd_devices.py \
  --python "$PHOTONICS_MEEP_PYTHON" --cpus 0,4,12,16,20,24,28 --run
```

This is the historical command shape, not a claim that today's `fdtd.py` has the historical source
hash. To replay a historical case with its original material initialization, invoke
`campaigns/snapshots/fdtd_a006f39.py` directly with the recorded case arguments and a fresh output
path. New runs using the maintained driver receive its new source hash.

The runner pins each child with `taskset`, limits concurrency to the number of CPU slots, gives
each child a 1,800-second wall-clock limit, and retains separate logs. It refuses an existing
campaign manifest and existing per-job output/log names. Omitting `--run` **writes the planned
manifest**; it is not a read-only preview, and that manifest prevents a subsequent launch with the
same destination. To repeat the supplied study without disturbing its evidence, execute its
recorded job commands with new output paths, or prepare a separately named follow-up runner and
manifest. Do not reuse an active campaign's CPU assignments.

The runner's `status: complete` means every child exited successfully. It does **not** mean the
scientific accuracy targets passed. Check each JSON's parameters and provenance, then assess the
complex reflection/transmission matrices and the separate scientific acceptance records. Failed
or timed-out jobs retain their logs; other submitted jobs may continue. A damaged campaign manifest
does not justify discarding intact per-job JSON and logs.

The outer tool-owned shell sessions for the original and retry dispatchers later reported exit
status 143, although their per-job manifests had finalized. The cause was not established.
[`results/fdtd_execution_notes.json`](results/fdtd_execution_notes.json) preserves this observation
and hashes both manifests. Successful numerical rows are verified from their own child exit
statuses, outputs, and source hashes; no clean parent-shell exit is claimed.

The original manifest deliberately remains `failed_jobs_retained`: the rotated-fin and pair
resolution-80 jobs reached their time limits. Their successful replacements are preserved under
[`results/fdtd_retry/manifest.json`](results/fdtd_retry/manifest.json), with separate logs, commands,
source checks, and outputs. The retry sequence also adds a pair control combining padding 0.8
with an 80-unit post-source window. [`campaigns/retry_fdtd_devices.py`](campaigns/retry_fdtd_devices.py)
runs these three jobs sequentially on CPU 8 with a 3,600-second limit per job and checks that the
reduced-reference source remains unchanged. All three saved retries completed and passed their
source-hash checks; this is process/provenance completion, not numerical convergence.

The original retry invocation was:

```bash
"$PHOTONICS_MEEP_PYTHON" -B notebooks/geometric_phase/campaigns/retry_fdtd_devices.py
```

It now refuses the existing retry manifest. For a repeat, use the exact per-job command recorded
in that manifest with a new output destination and an available CPU. Keep the original failed
attempts and the separate retry evidence; do not copy replacements over historical result paths.
The notebook reconciles the two manifests explicitly.

## Field maps, notebook figures, and animation

The near-field artifacts are compressed NumPy arrays with matching JSON metadata under
[`results/fdtd_fields/`](results/fdtd_fields/). The saved cases are `vacuum_r20`, `fin_a30_r60`,
`pair_r60`, and `twisted_r60`. Each metadata file records the NPZ digest, coordinate layout,
normalization, geometry, settings, and provenance. The NPZ includes the exact coordinate arrays,
raw and incident-normalized complex electric fields, and their squared norm. Load it with
`allow_pickle=False` and check its digest before analysis.
[`results/fdtd_fields/validation.json`](results/fdtd_fields/validation.json)
records artifact checks and comparisons between direct circular excitation and the Jones matrices
assembled from separate linear sources.

[`campaigns/fdtd_field_maps.py`](campaigns/fdtd_field_maps.py) launches actual three-dimensional
simulations to produce these arrays. It requires Meep and an unused output stem. For example:

```bash
taskset -c 8 "$PHOTONICS_MEEP_PYTHON" -B notebooks/geometric_phase/campaigns/fdtd_field_maps.py \
  --device fin --angle 30 --resolution 60 --after-sources 40 \
  --output-stem notebooks/geometric_phase/results/fdtd_followup/fin_fields_repeat01
```

This writes both `.json` and `.npz`; both names must be unused. Assign one writer per stem. Pair
maps use an 80-unit post-source window; fin and twisted maps use 40. The pair remains a temporally
unconverged illustration, even though its artifact and source-comparison checks pass. No map has
a pointwise interface-convergence certificate. The displayed squared electric-field norm is
neither Poynting flux nor electromagnetic energy density. Static notebook maps use one shared
color scale across the three devices. Pair capture timing includes a resource-admission pause;
[`pair_r60_resource_events.json`](results/fdtd_fields/pair_r60_resource_events.json) preserves the
pause and completion history, including elapsed time with and without that pause.

Rebuilding the notebook reads the saved simulations and launches no Meep jobs. Use the main Python
environment and the existing builder from the worktree root:

```bash
export PYTHON="$HOME/anaconda3/envs/photonics-dl/bin/python"
taskset -c 32 bash notebooks/geometric_phase/_build/build.sh nb04 04_patterned_devices_fdtd
```

This regenerates the executed notebook, derived PNG/SVG figures, and
[`results/patterned_devices_checks.json`](results/patterned_devices_checks.json), preserving the
simulation inputs. The analysis record keeps failed numerical gates visible. It is the source
for the notebook's final convergence assessment, not a certificate inferred from successful jobs.

[`_build/animate_fdtd_fields.py`](_build/animate_fdtd_fields.py) also reads saved arrays only. It
reconstructs `Re[(Ex/E_inc) exp(-i phi)]` on the recorded xz planes of the fin and twisted devices,
with a shared signed color scale. The animation is a harmonic phase cycle of single-frequency
phasors, not the original Gaussian-pulse transient. Its saved outputs are
[`04_field_phase_cycle.gif`](figures/04_field_phase_cycle.gif) and
[`04_field_phase_cycle_poster.png`](figures/04_field_phase_cycle_poster.png).
Matplotlib and Pillow are required, but Meep is not. To make a separate copy:

```bash
taskset -c 32 "$PYTHON" -B notebooks/geometric_phase/_build/animate_fdtd_fields.py \
  --output notebooks/geometric_phase/figures/04_field_phase_cycle_repeat01.gif \
  --poster notebooks/geometric_phase/figures/04_field_phase_cycle_poster_repeat01.png
```

Choose unused figure names: this animation writer can replace its requested outputs. Its printed
JSON records input hashes, script/output hashes, frame settings, scale, and CPU affinity. Rendering
the animation adds no numerical convergence evidence.

## Measurements and acceptance criteria

All lengths use the reference vacuum wavelength as the unit. The configured wavelength changes
the excitation frequency while the specified device dimensions remain fixed. The material model
is a real, nondispersive scalar relative permittivity of 6.25 inside the preset blocks, with vacuum
outside. General inputs are restricted to finite permittivity at least one and Courant factor at
most 0.5. The periodic directions are x/y; PML is confined to z. Each transverse period must be
strictly below the measured vacuum wavelength, and its product with resolution must be an integer.
For the supplied periods, resolutions 20, 40, 60, and 80 preserve the physical lattice.

In the full-reference driver, each Jones column has a separate empty-cell reference with the same
mesh, source, time origin, monitor positions, and pulse. The driver records weighted plane averages
of `Ex`, `Ey`, `Hx`, and `Hy` and separately accumulates flux. Reflection uses empty-field subtraction;
its flux monitor also subtracts the saved incident Fourier fields. Transmission divides by the empty
field at the same exit monitor. For time dependence `exp(-i omega t)`, the phase factors are:

```text
R_face = (E_front_device - E_front_empty) / E_front_empty_incident * exp(-2 i k gap)
T_face = E_back_device / E_back_empty_incident * exp(+i k height)
```

Matrix rows/columns are laboratory x/y electric-field components. Complex values are encoded as
`[real, imaginary]` pairs. Circular-channel amplitudes use `(x + i y)/sqrt(2)` as the incident vector.
Phase comparisons require nonvanishing converted amplitude; the campaign records its minimum
power threshold. Do not interpret a phase at a conversion zero.

Small energy defects or agreement between flux and amplitude powers are useful consistency checks,
not continuum error estimates. Compare complex matrices across mesh refinements and across the
independent boundary/time controls. The homogeneous control in
[`results/fdtd_slab_control.json`](results/fdtd_slab_control.json) compares Meep with analytic Fresnel
amplitudes; its finely resolved calculation uses the exact one-dimensional homogeneous reduction.
It does not replace three-dimensional patterned-device convergence. The independent Fourier-modal
reference is stored in [`results/patterned_fmm_reference.json`](results/patterned_fmm_reference.json).

The initialization-only diagnostics in
[`campaigns/fdtd_grid_diagnostics.py`](campaigns/fdtd_grid_diagnostics.py) read preserved scattering
records and inspect monitor quadrature, grid registration, and material coefficients without
advancing fields. Their evidence is stored in
[`results/fdtd_grid_diagnostics.json`](results/fdtd_grid_diagnostics.json), including input hashes.
They found an interface-edge material mismatch when a nominal 90-degree rotation uses tiny
floating-point axis components; exact cardinal axes remove the sampled mismatch. This is separate
from the unrotated fin's nonmonotonic resolution dependence, whose cause remains unresolved.
The checks support neither an ad hoc phase correction nor an assumption of monotonic convergence.
The maintained `fdtd.py` now represents cardinal rotations by exact axis components; a tight
`1e-12`-degree proximity check handles roundoff around quarter turns. Other rotations retain their
trigonometric axes. This fix applies to new simulations. The diagnostic's frozen source and the
original scattering outputs retain the earlier behavior, allowing the discrepancy to be reproduced.
The separate corrected 90-degree scattering run at resolution 40 is retained as
[`results/fdtd/fin_a90_r40_exact.json`](results/fdtd/fin_a90_r40_exact.json). Its comparison with the
aligned fin, including both input hashes and the exact rotation matrix, is recorded in
[`results/fdtd_cardinal_control.json`](results/fdtd_cardinal_control.json); it passes its recorded
`1e-10` covariance tolerance. This validates the cardinal fix at that setting and does not resolve
the unrotated fin's higher-resolution phase excursion or certify arbitrary orientations.
Repeat the diagnostics with a fresh output path:

```bash
taskset -c 8 "$PHOTONICS_MEEP_PYTHON" -B notebooks/geometric_phase/campaigns/fdtd_grid_diagnostics.py \
  --output notebooks/geometric_phase/results/fdtd_followup/grid_diagnostics_repeat01.json
```

Rotating an object inside a fixed square lattice does not rotate the entire Maxwell problem at an
arbitrary angle. The familiar two-angle geometric-phase law is therefore a comparison model for
these patterned cells. A 90-degree rotation preserves the square lattice and supplies a distinct
symmetry check. No finite-aperture device, substrate, material dispersion, oblique illumination, or
open higher diffraction order is covered by this driver.

## Source provenance and preserved pilots

The original bounded campaign used the driver committed as `a006f39`. Its preserved source snapshot is
[`campaigns/snapshots/fdtd_a006f39.py`](campaigns/snapshots/fdtd_a006f39.py). The manifest records the
driver commit/hash and each result records the source SHA-256, Meep/Python/NumPy versions, CPU
affinity, numerical settings, and geometry. Keep the driver frozen during an active campaign.

Earlier pilot files are retained. Their source hashes differ because input-validation guards and
explicit controls for previously fixed default settings were added during development. The pilot
defaults preserve the same field-update, monitor, and normalization formulas, but those files must
not be relabeled as byte-identical executions of the final committed driver. The initial driver
computed its source hash when writing the result, not when Python loaded the module. If the file
changed while a pilot was running, that hash identifies the ending file and cannot alone establish
the loaded source version. Preserve this limitation, including for the early independent fin
refinement. Numerical comparisons and settings readback provide separate evidence; they do not
repair a missing contemporaneous source snapshot.

The maintained driver captures its source SHA-256 at module import before any simulation begins,
uses exact cardinal axes, rejects nonfinite JSON results, and exclusively creates a fresh output.
The historical source snapshot and original outputs remain unchanged. The reduced-reference
driver also records hashes at import and preserves its frozen three-dimensional dependency; it
does not inherit later material-initialization changes from `fdtd.py`. A rerun with modified source
belongs under a new output name with its own recorded hash.

The field-map capture script imports `fdtd.py`. The saved map-validation receipt identifies the
executed historical driver snapshot separately from the maintained driver's hash at validation.
A new field capture therefore uses the currently installed helper and is new evidence; retain its
reported hashes instead of assigning it the old source identity. The saved pilot ending-hash
limitation remains a historical limitation even after the maintained driver was hardened.
