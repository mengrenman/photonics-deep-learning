# Geometric phase in polarization optics

This series starts with an observable interference experiment, develops its geometry from Jones
vectors, and tests rotated wave plates against Maxwell calculations. It separates polarization,
amplitude, geometric phase, and the total phase of an optical apparatus. The first two notebooks
use small NumPy arrays. The third compares analytic slab optics, the existing Berreman solver,
and an independent C++ finite-element discretization. The fourth notebook follows actual 3D FDTD
calculations of patterned cells, including their field maps and numerical limitations.

| # | Notebook | Question | Method | Run time |
|---|---|---|---|---|
| 01 | `01_polarization_loop` | How can a closed polarization loop shift interference fringes, and why is that shift a holonomy? | Ideal Jones projectors, Poincaré-sphere geometry, connection and curvature, independent algebraic checks | About 3 s on the workstation, one BLAS thread |
| 02 | `02_rotated_waveplates` | How does a rotated wave plate control phase, and why is phase control different from efficient polarization conversion? | Jones matrices, circular channels, interference, SU(2)/SO(3), and two-plate holonomy | About 2 s on the workstation, one BLAS thread |
| 03 | `03_fullwave_waveplates` | Which ideal wave-plate conclusions survive interfaces, loss, and Maxwell discretization? | Fresnel and Berreman references, independent C++ vector slab FEM, mesh refinement, and an oblique-incidence control | About 3 s with the compiled solver cached, one BLAS thread |
| 04 | `04_patterned_devices_fdtd` | How do rotated fins, paired fins, and twisted layers behave in a three-dimensional Maxwell calculation, and which phase changes are numerically resolved? | Meep C++ FDTD engine, independent FMM reference, field maps, phase animation, and separate mesh/time/boundary controls | Analysis reads saved simulations; FDTD runs separately |

## Reading order and scope

Notebook 01 introduces polarization ellipses and the Poincaré sphere before the geometric language.
Its central example is the sequence H → D → C+ → H. It derives the complex output amplitude,
simulates a calibrated interference scan, and obtains the same phase from a spherical triangle.
It then develops local parallel transport, gauge transformations, the connection and curvature,
the smooth projection limit, and the distinction from dynamical phase in unitary evolution.

The figures and calculation outputs are embedded. No reference PDFs, private notes, external data,
or network access are required to read the notebooks. The references point to primary literature
for context; the derivations used in each notebook are included. Notebook 03 requires a C++17
compiler when executed; reading its saved output does not require compiling anything.

Notebook 02 derives the converted-circular phase factor and distinguishes it from total transmitted
power and from analyzer-dependent interference. Two half-wave plates close the polarization path
and make the connection to notebook 01 explicit. General complex eigenchannel transmissions explain
why the orientation-phase factor can survive reflection or loss.

Notebook 03 uses laterally uniform slabs and stacks. Its full-wave calculations retain reflections,
polarization coupling, and interference; the C++ FEM is the exact normal-incidence transverse-vector
Maxwell reduction discretized along the stacking direction. It is not a three-dimensional patterned
device simulation. The notebook compares complex reflection and transmission over multiple conforming
mesh families, including layers whose tensors cannot be diagonalized by one common rotation.

Notebook 04 introduces real variation in all three coordinates. It studies a rotated rectangular
fin, a periodic array of fin pairs, and two twisted patterned layers, using Meep's C++ FDTD engine
through Python. The computational cell repeats in x/y and has PML only in z. It records the complete
zero-order reflection and transmission Jones matrices; the chosen periods allow no higher
propagating exterior orders at the measured wavelength. The fields and geometry are also shown
directly, with shared scales and fixed physical coordinates.

The phase-cycle animation reconstructs a monochromatic field from the saved complex DFT fields.
Static plots are embedded in the notebook and exported as PNG/SVG under `figures/`; the GIF is
linked separately. The paired-device field map is a finite-window illustration whose temporal
convergence has not been established. A clean-looking image or small energy defect is not an
accuracy certificate.

## Rebuilding

The canonical sources are `_build/nb01.py` through `_build/nb04.py`, in percent format. Do not edit a generated notebook
directly. The builder needs `numpy`, `matplotlib`, `nbformat`, `nbclient`, and `ipykernel`; HTML
export also needs `nbconvert`. It executes with the invoking Python interpreter, regardless of
the default kernelspec. Run from the repository root:

```bash
PYTHONPATH="$PWD/src" taskset -c 0,4,8,12 \
  /home/mengren/anaconda3/envs/photonics-dl/bin/python -B \
  notebooks/geometric_phase/_build/build_nb.py \
  notebooks/geometric_phase/_build/nb01.py \
  notebooks/geometric_phase/01_polarization_loop.ipynb
```

The portable wrapper is `bash notebooks/geometric_phase/_build/build.sh nb01 01_polarization_loop`,
with the desired environment's Python on PATH or supplied as `PYTHON`. The wrapper sets one BLAS
thread and the worktree's `src` on PYTHONPATH. CPU affinity should be set by the caller.

Execution writes a notebook-specific JSON record in `results/`, in addition to the embedded outputs.
It records computed values, versions, conventions, and PASS/FAIL checks. Randomized checks use fixed
seeds. [REPRODUCING.md](REPRODUCING.md) gives the complete Python/C++ setup and pinned commands.
Notebook 04 reads the stored JSON/NPZ records and needs no Meep installation for analysis.
[FDTD_REPRODUCING.md](FDTD_REPRODUCING.md) covers the separate simulation environment and commands.

## How the notebooks are checked

- Explicit projector multiplication versus overlap products and analytic amplitudes.
- A phase reconstructed from a simulated intensity scan, rather than read directly from the field.
- The oriented Stokes-vector solid-angle formula versus the phase of general triangles.
- Gauge rephasing and path reversal over several deterministic random seeds.
- A locally horizontal lift versus the phase of the physical projection sequence.
- The connection from a finite difference of Jones vectors and an endpoint-sensitive gauge check.
- Smooth-loop refinement against closed-form finite-step amplitudes and additional latitude cases.
- Explicit rejection of phase at zero amplitude, and a unitary example separating dynamical and
  geometric phase.

Notebook 01 executed successfully on November 29, 2026, using the `photonics-dl` environment,
pinned to cores 0,4,8,12 with one BLAS thread. All 50 checks passed, including 120 general triangles
over three fixed random seeds and smooth-loop comparisons at several latitudes. The seven embedded
figures were visually inspected. The executed notebook's `build_record` metadata holds its measured
execution time and source digest; the numerical record holds all measured values and tolerances.

An independent mathematical review found the conventions and derivations consistent. Its wording
corrections were applied: qualify Stokes' theorem across gauge patches, include the sense of traversal
when identifying a polarization ellipse, and distinguish an amplitude threshold from an exactly
undefined phase. These checks establish properties of the specified Jones model. They do not validate
a fabricated filter, establish full-wave spatial convergence, or reproduce an experimental measurement.

Notebook 02 passed 21 numerical checks and seven focused module tests. Its six figures were visually
inspected, and an independent review checked the Jones signs, basis conventions, analyzer dependence,
and the two-half-wave-plate minus sign. The final execution time is recorded in its metadata.

Notebook 03 passed 44 numerical checks, including six refinement sequences spanning lossless and
absorbing plates and a stack with different layer axes, each on uniform and graded meshes. All
finest-mesh complex-matrix errors are below the prescribed 0.001 target; the largest is about
0.000298. Its four figures were visually inspected, and an independent review checked the Maxwell
bases, phase references, radiation conditions, and FEM weak formulation.

In the specified nominal half-wave slab, the full-wave converted power is 0.864357 of incident
power, compared with 1 in the ideal model; reflected power is 0.134585. The converted-channel
phase differs from ideal propagation by about -0.039486 rad. These values are stored in
`results/fullwave_waveplates_checks.json`. The twice-angle orientation law still holds at normal
incidence under global material rotation. A fixed oblique incidence plane breaks that symmetry.

The C++ FEM has additional independent tests and a compiler/source validation record in
`cpp/validation.json`, plus two passing AddressSanitizer/UndefinedBehaviorSanitizer cases in
`cpp/sanitizer_validation.json`. The three helper modules have 31 focused tests. Complex-amplitude
agreement and mesh refinement are required: flux balance,
rotation covariance, and a small linear-system residual can all hold on an inaccurate coarse mesh.
The normal-incidence C++ comparison does not independently verify the oblique-incidence Berreman
calculation. Its isotropic oblique controls are checked against analytic admittance formulas.

The 3D FDTD study checks mesh refinement, recording duration, PML thickness, outer padding,
Courant factor, source bandwidth, and subpixel translation separately. Its FMM reference follows
both square and rectangular truncations. The exact homogeneous 1D reduction agrees with matching
3D slab runs and reaches the analytic Fresnel target on a finer longitudinal grid. Replacing the
empty 3D reference by its exact 1D reduction was independently checked before use in two retries.
The patterned device itself remains fully 3D in those retries.

Notebook 04 analyzes 28 stored scattering records and passes 287 analysis and provenance checks.
Its 40 numerical acceptance gates are separate: 31 pass and nine remain unmet. The eight embedded
figures are also exported as PNG/SVG, and the phase animation uses the saved complex fields.
The exact values and input hashes are in `results/patterned_devices_checks.json`. The optional
Meep modules pass 86 focused tests, recorded in `results/fdtd_tests.json`; those tests do not
establish three-dimensional device convergence. The existing polarization helpers and updated
notebook navigation pass 33 tests, recorded in `results/focused_tests_3d.json`.

Numerical precision gates are reported separately from code and record-integrity checks. Some
gates fail: the unrotated fin has nonmonotonic phase errors, and the pair remains sensitive to its
recording window. These observations prevent a resolved claim that the fixed-lattice device
violates the ideal twice-angle phase law. The initial 90-degree geometry also exposed a distinct
cardinal-axis input issue in interface averaging; exact cardinal vectors fix that control. Its
original records are retained, together with a separate corrected comparison.

## Following this notebook

The series now reaches full-wave slabs and an initial 3D patterned-cell study. Further quantitative
phase conclusions require the unresolved accuracy gates to pass, especially mesh registration and
the pair's recording window. The resource strategy is in `COMPUTE_PLAN.md`, with concrete
geometry stages and workload measurements in `COMPLEX_GEOMETRY_PLAN.md`. Planned geometries are
distinguished from supported solvers and from completed convergence studies.
