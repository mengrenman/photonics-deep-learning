# Geometric phase in polarization optics

This series starts with an observable interference experiment, develops its geometry from Jones
vectors, and tests rotated wave plates against Maxwell calculations. It separates polarization,
amplitude, geometric phase, and the total phase of an optical apparatus. The first two notebooks
use small NumPy arrays. The third compares analytic slab optics, the existing Berreman solver,
and an independent C++ finite-element discretization. The fourth notebook follows actual 3D FDTD
calculations of patterned cells, including their field maps and numerical limitations. The fifth
opens several diffraction orders and measures polarization-dependent beam routing from four-fin arrays.
The sixth asks whether those measured complex amplitudes are stable under changes in measurement
plane, recording duration, cell representation, and spatial resolution.

| # | Notebook | Question | Method | Run time |
|---|---|---|---|---|
| 01 | `01_polarization_loop` | How can a closed polarization loop shift interference fringes, and why is that shift a holonomy? | Ideal Jones projectors, Poincaré-sphere geometry, connection and curvature, independent algebraic checks | About 3 s on the workstation, one BLAS thread |
| 02 | `02_rotated_waveplates` | How does a rotated wave plate control phase, and why is phase control different from efficient polarization conversion? | Jones matrices, circular channels, interference, SU(2)/SO(3), and two-plate holonomy | About 2 s on the workstation, one BLAS thread |
| 03 | `03_fullwave_waveplates` | Which ideal wave-plate conclusions survive interfaces, loss, and Maxwell discretization? | Fresnel and Berreman references, independent C++ vector slab FEM, mesh refinement, and an oblique-incidence control | About 3 s with the compiled solver cached, one BLAS thread |
| 04 | `04_patterned_devices_fdtd` | How do rotated fins, paired fins, and twisted layers behave in a three-dimensional Maxwell calculation, and which phase changes are numerically resolved? | Meep C++ FDTD engine, independent FMM reference, field maps, phase animation, and separate mesh/time/boundary controls | Analysis reads saved simulations; FDTD runs separately |
| 05 | `05_polarization_beam_splitter` | How does a four-fin orientation ramp route polarization into diffraction orders, and how well does a local wave-plate model predict it? | Complex order measurements, independent FMM calibration, three full-wave configurations, polarization and field maps, and separate convergence controls | Analysis reads saved simulations; FDTD runs separately |
| 06 | `06_diffraction_convergence` | Which measurement errors can be isolated before judging whether the patterned devices have converged? | Fixed-layout multiple-plane measurements, analytic Yee phase transport, independent vacuum-order calibration, matched primitive cells, and explicitly pending refinement gates | Analysis reads saved simulations; long FDTD runs separately |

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

Notebook 05 connects the twice-angle polarization phase to a spatial Fourier component and
then to an outgoing beam angle. It compares forward and reversed four-fin orientation ramps
with an aligned control. Five exterior orders propagate at the chosen wavelength. Each has
its own transverse polarization basis and longitudinal flux factor; the notebook derives these
factors before applying them to the saved complex fields. It keeps total beam power, selected
helicity power, and conditional polarization purity separate. The local strip model uses the
aligned control at a matching grid and recording window and remains an approximation to the
coupled three-dimensional Maxwell problem.

Notebook 06 keeps Notebook 05's fifteen failed device-accuracy gates intact. It first compares
several monitor planes inside one unchanged simulation cell, then derives the discrete exterior
phase correction from the Yee dispersion relation. Independent vacuum waves test that correction
at every nonzero open order. The failed boundary controls remain visible: increasing PML thickness
alone did not meet the grazing-order transfer criterion; stronger specified attenuation reduced
the residual enough to pass that criterion.
No device phase is fitted and no amplitude correction is introduced.

The aligned four-fin array can also be described by one repeating fin. Notebook 06 checks the
native material coefficients and coordinates before comparing those two descriptions; the required
primitive-cell grid offset depends on resolution. Matching cells validates this reduction, while
agreement across recording planes validates the measurement. Neither establishes continuum device
accuracy. The subsequent refinement campaign tests separate grid families and numerical settings,
retains partial measurements, and distinguishes pending results from passing gates.

## Rebuilding

The canonical sources are `_build/nb01.py` through `_build/nb06.py`, in percent format. Do not edit a generated notebook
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
Notebook 05 also runs without Meep by reading saved fields and scattering records.
[DIFFRACTION_REPRODUCING.md](DIFFRACTION_REPRODUCING.md) covers its independent calibration,
serial and MPI environments, exact campaign plans, and recording-window checks.
Notebook 06 reads saved measurements without Meep. Its source and evidence requirements, failed
calibration attempts, discrete-phase derivation, and separate simulation workflow are documented in
[CONVERGENCE_REPRODUCING.md](CONVERGENCE_REPRODUCING.md). Rebuilding an analysis notebook does not
launch the FDTD campaign.
Re-execute Notebook 06 from the original topic worktree specified in that guide: its historical
provenance includes absolute producer paths. The merged notebook's embedded outputs remain readable;
rebuilding it from main or a relocated checkout has not been verified.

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

The diffraction measurement modules have 88 focused tests, including synthetic oblique waves,
Fourier signs, phase reference planes, flux normalization, actual empty-cell checks, and MPI
output ownership. The current-source receipt is `results/diffraction_tests_mpi.json`. A separate
full-array comparison verifies the serial and two-rank vacuum calculations. Independent grating
calibration uses both even and odd Fourier truncations and an alternative factorization family;
the failed intermediate comparisons are retained. These controls validate the measurement
procedure in their stated scope, while each patterned-device precision gate remains separate.

Notebook 05 executed successfully with 3,321 analysis and provenance checks and 11 inspected
figures, exported as PNG/SVG. Its 101 numerical acceptance gates are separate: 58 pass and
43 remain unmet, including coarse and historical controls. Fifteen main-campaign
gates remain unresolved. The complete values, input hashes, and retained attempts are in
`results/polarization_beam_splitter_checks.json`. Four additional launcher parsing tests pass
in `results/diffraction_launcher_tests.json`; the numerical driver is unchanged from its
88-test receipt.

At resolution 80 and recording window 80, the forward ramp sends about 3.4783% of incident
circularly polarized power into its intended first order, while 93.2991% remains undeflected.
Reversing the ramp or the input circular state reverses the favored direction. The local strip
model predicts about 2.7170% in that order. These are stored finite-grid results: the final
forward-grid complex-amplitude change is 0.0065393 against a 0.002 target, and the aligned-fin
FMM comparison also misses its amplitude and phase targets. The simpler lamellar calibration
passes its final amplitude, phase, and recording-window targets. A separate high-index
homogeneous slab reaches its analytic targets at resolution 240; this does not establish
convergence of the patterned fins.

An initialization-only diagnostic also identifies a material-grid issue at resolution 60:
sampled native inverse-permittivity entries near nominally repeated aligned-fin corners differ
after a one-pitch translation, before any time stepping or Fourier projection. The corresponding
resolution-40 and resolution-80 samples agree to roundoff. Uniform translations of only
`±1e-9` restore sampled periodicity at resolution 60. The values support a corner-mixing ambiguity,
but do not establish Meep's internal cause or the continuum error of the device.
The owned-grid results are in `results/diffraction_material_periodicity_owned/` and
`results/diffraction_material_translation/`; their independent review is
`results/diffraction_reference/native_material_review.json`. The earlier unmasked probe is retained
separately: zeros returned for unowned boundary queries are not physical material discrepancies.
The full-field tiny-translation followups also remove forbidden-order leakage to roundoff,
while leaving the larger zero-order FMM discrepancy almost unchanged. An eight-versus-sixteen
MPI-rank comparison gives identical scattering matrices and raw field arrays for the unshifted
aligned control. These diagnostics separate the sampled corner sensitivity from the broader
unresolved discretization error. Independent reconstruction and scientific review are recorded
in `results/diffraction_reference/device_scattering_review.json`.

Notebook 06's production-settings preflight completed all 13 simulations and passed all
13,299 identity/provenance checks and 275 numerical gates. The separate continuum-phase view
retains its 27 failed plane-consistency gates. Independent vacuum-order calibration supports the
analytic exterior Yee phase correction and the revised PML settings; no acceptance threshold was
relaxed. All 56 finer-grid native fin-pair comparisons pass under the explicitly reviewed reuse
conditions. The new measurement, dispatch, and analysis code passes 276 focused tests.
The executed notebook passes all 54,715 artifact-reconstruction and analysis checks across 22
code cells and includes eleven inspected figure pairs. These checks verify its saved evidence;
they are distinct from device-accuracy gates.

The persistent convergence workflow is recorded under `results/convergence_campaign_v1/` and
bound by `campaigns/convergence_stages_v1.json`. All 16/32/64/128-rank partition comparisons passed;
the measured fastest allocation, 16 ranks on CPUs `0,4,...,60`, started the 31 refinement cases
at 2026-11-29 20:10:23 UTC (November 30 Singapore time). The initial analysis snapshot has no
completed device case and all 168 analysis gates remain unfinished. The campaign may take several
days, potentially a week or longer; the
48-hour per-case ceiling is a technical stop, not an estimated runtime. Measurement admission and
workflow launch do not resolve the original 15 device-accuracy failures. The saved notebook is a
dated observation; the workflow produces separate terminal convergence figures from the actual
completed or stopped campaign.

The separate 15-case aligned-fin FMM truncation study is also running on CPU 127, outside the
FDTD allocation, with automatic independent validation. Its launch receipt and resource limits
are linked in [CONVERGENCE_REPRODUCING.md](CONVERGENCE_REPRODUCING.md); its unfinished outputs do
not yet establish a reference-accuracy result.

## Following this notebook

The series now reaches full-wave slabs, 3D patterned cells, and polarization-dependent diffraction.
Further quantitative phase conclusions require the relevant accuracy gates to pass; the earlier
single-fin registration and paired-device recording-window questions remain open. The resource
strategy is in `COMPUTE_PLAN.md`, with concrete
geometry stages and workload measurements in `COMPLEX_GEOMETRY_PLAN.md`. Planned geometries are
distinguished from supported solvers and from completed convergence studies.
