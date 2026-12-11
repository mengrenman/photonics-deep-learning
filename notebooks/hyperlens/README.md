# Evanescent fields, curvature, and hyperlens imaging

This series begins with a concrete question: does an evanescent field require a flat surface?
The first notebook follows exact fields and their energy flow, then relates their behavior to
the propagation quantities preserved by the geometry. The second develops angular momentum
from rotations and follows angular information through an exact vacuum propagation problem.
The third solves a finite ideal hyperlens, including its interfaces, source coupling, and power
budget. Notebooks 04–06 compare explicit concentric layers, map the limits of
homogenization, and define an actual collection and imaging measurement. Notebook 07 tests
controlled angular conversion against an independent C++ finite-element calculation.
Notebook 08 contains the completed 2D FEM comparison, material/FDTD controls, and
independently checked periodic and vacuum vector 3D FEM references; its
finite-height material-device accuracy remains unresolved, and simulation work is paused.
Notebooks 01–07 and Notebook 08 Part A are complete within their declared scope.
The [saved Notebook 08 status](results/nb08_progress_summary.json) distinguishes passing
reference controls from failed device-refinement and surface-position checks. The approved
[eight-notebook plan](PLAN.md) and [frozen experiment contract](EXPERIMENT_CONTRACT.md)
record the scope and the choices made before the device comparisons.
The [scientific synthesis and results index](SYNTHESIS.md) connects the notebooks
and separates completed findings from the unresolved finite-device calculation.

| # | Notebook | Question | Method | Run time |
|---|---|---|---|---|
| 01 | `01_evanescence_and_curvature` | When does a field near a curved boundary remain evanescent, and when does it radiate? | Exact planar and cylindrical Maxwell fields, a matched vector TE01 fiber mode, two flat-limit sequences, Wronskian power, and WKB leakage | Lightweight analytical evaluation; executed timing is saved in notebook metadata |
| 02 | `02_angular_momentum_and_information` | Why is the cylindrical index an angular-momentum label, and how does angular information propagate outward? | SO(2), vector rotations, Maxwell stress, two-feature boundary propagation, separate sampling/cutoff controls, and independent Green-function references | Analytical evaluation with eleven static figures and a rotation animation; executed timing is saved in notebook metadata |
| 03 | `03_ideal_hyperlens` | What does a finite hyperbolic shell transmit, and who supplies the power? | Anisotropic Maxwell equations, two drive conventions, both interfaces, coherent sources, positive Joule loss, high-precision Bessel references, and independent field convergence | Radial ODEs with ten figures; executed timing is saved in notebook metadata |
| 04 | `04_explicit_concentric_layers` | How closely does a finite layered device match the tensor derived from its actual constituents? | Renormalized radial integration, both terminations, independent Bessel matching, layer absorption, and source-work checks | Executed timing is saved in notebook metadata |
| 05 | `05_limits_of_homogenization` | Which spatial scales, terminations, and losses control local-medium accuracy? | Two interleaved layer-count families, complex channel errors, independent numerical refinement, and a controlled curvature comparison | Executed timing is saved in notebook metadata |
| 06 | `06_from_fields_to_images` | Does transmitted radiation distinguish two sources under a declared measurement? | Energy-normalized collection optics, pixel integration, coherence controls, source backaction, continuous single-source fits, and refined resolution criteria | Executed timing is saved in notebook metadata |
| 07 | `07_angular_symmetry_breaking` | Which angular channels couple when circular interfaces are gently corrugated? | Boundary shape derivatives, C_Nv selection rules, moving-interface power balance, and independent C++ FEM comparisons | Executed timing is saved in notebook metadata |
| 08 | `08_full_wave_and_finite_height` | Which conclusions survive independent full-wave calculations and finite axial extent? | Part A: conforming C++ FEM with Fourier-truncated outgoing boundary operators; Part B: material/FDTD controls, independently validated periodic and vacuum vector FEM, and paused finite-height device convergence | Reading-copy rebuilds use saved full-wave outputs; simulation timings are in the individual result files |

## Reading Notebook 01

Start with [the reading copy](01_evanescence_and_curvature.html) or
[the executed notebook with code](01_evanescence_and_curvature.ipynb). Their derivations, numerical
checks, and figures are embedded. The companion `evanescent.py` supplies the analytical functions
used by the code cells. No reference PDFs, private notes, external data, or network access are
required to run the calculation.

The three examples deliberately distinguish different boundary-value problems:

- A prescribed planar exterior wave decays exponentially and carries no normal power.
- A prescribed outgoing cylindrical harmonic decays rapidly near the surface but carries
  positive outward power through every circle. It is not a computed material-cylinder resonance.
- A fully matched TE01 mode of a straight dielectric fiber has a curved boundary, a decaying
  exterior, axial power transport, and zero radial power. TE01 is the first TE branch; HE11
  is the fundamental fiber mode.

The notebook then takes the flat limit at fixed surface wave number, using even and odd angular
orders. It compares complex fields on a fixed observation interval and tracks the receding
turning region. The leakage calculation uses a Bessel Wronskian; direct floating-point
subtraction cannot reliably measure exponentially small radial currents at high angular order.

Figures are exported as PNG and SVG under `figures/`. Sampled profiles and a machine-readable
execution summary are under `results/`. These are calculated fields, not illustrations drawn
to resemble a simulation. This notebook does not establish a resonator quality factor,
hyperlens accuracy, source coupling, or imaging resolution.

## Reading Notebook 02

[The illustrated reading copy](02_angular_momentum_and_information.html) and
[the executed second notebook](02_angular_momentum_and_information.ipynb) start with visible phase
winding and derive the SO(2) characters using an explicit active-rotation convention. They explain
why the integer angular label is distinct from a radial mode number and, in anisotropic media,
from the radial Bessel-function order.

The vector-field section shows why Cartesian combinations can have orders m + 1 and m − 1
while the complete electromagnetic field retains one total-angular-momentum label. Direct
Maxwell-stress integrals then distinguish positive and negative helical channels from an equal
opposite-order standing superposition. All three controls have the same outward power; the
standing case carries zero net axial angular momentum.

The propagation example prescribes two narrow coherent features on a circle. Absolute field
amplitudes, signed angular spectra, exterior field maps, and radial energy flow are shown with
one fixed boundary normalization. Separate angular-sampling and harmonic-cutoff refinements
demonstrate why converged total power does not certify the fine structure of the boundary
field. Two off-center scalar Green functions independently validate the complex vector fields.

The December 10 revision adds physical reflections, the axial-vector sign of the magnetic
field, and coordinate-only, polarization-only, and complete field rotations. It distinguishes
angular labels and spatial winding from geometric phases and topological band invariants.

The [rotation animation](figures/02_rotations.gif) varies an imposed spatial angle; it is not
time-domain propagation. The notebook embeds the animation and all eleven static figures.
The calculation requires neither reference files nor network access.

## Reading Notebook 03

[The third reading copy](03_ideal_hyperlens.html) and
[the executed notebook](03_ideal_hyperlens.ipynb) derive the radial Maxwell equation for a
cylindrically aligned anisotropic shell. The integer angular-momentum label stays distinct from
the possibly imaginary radial Bessel order. A continuous radial state matches both interfaces
to a vacuum core and an outgoing vacuum exterior.

Two drive conventions are compared explicitly: an imposed total inner field and a fixed source
coefficient. Reflections change the work done by a fixed source, so neither a large field transfer
nor enhanced emission relative to vacuum is labeled a transmission efficiency. The power budget
uses the actual source work, outgoing Wronskian current, and a separately integrated positive
Joule-loss density.

Five material controls share one geometry and the same coherent source pair: vacuum, elliptic,
hyperbolic, weakly lossy hyperbolic, and near-radial anisotropy. Common-scale field maps and
observation-circle plots show both complex-field consequences and energy flow. Angular cutoff,
sampling, radial integration, and loss quadrature are checked separately. These are finite-shell
effective-medium results, not an explicit layered device or a detector resolution demonstration.

## Rebuilding and validation

The canonical notebook sources are `_build/nb01.py` through `_build/nb08.py`; edit those sources
rather than the generated notebooks. Run from the root of this worktree, with the project's
Python environment:

```bash
PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh

PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh nb02 02_angular_momentum_and_information

PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh nb03 03_ideal_hyperlens

PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh nb08 08_full_wave_and_finite_height
```

The wrapper sets the worktree's `src` on `PYTHONPATH`, uses one BLAS thread, and executes with
the specified interpreter. Choose an available CPU on a different machine. The build requires
NumPy, SciPy, Matplotlib, nbformat, nbclient, and ipykernel. The second notebook also uses Pillow
for its GIF; the third uses mpmath for independent Bessel references. HTML export additionally
requires nbconvert. High-precision tests also use mpmath, declared in the development dependencies.

NB07 and NB08 read the saved FEM campaigns under `results/nb08_fem_part_a/`; rebuilding their
reading copies does not launch those simulations. NB08's material and FDTD sections also
require their saved JSON/NPZ results under `results/`. Keep these data beside the notebooks.
To repeat the independent 2D simulations, follow the [C++ solver instructions](cpp/README.md):
the compiler must support C++17 and have Eigen 3 headers. The wrapper accepts `CXX` and
`EIGEN_INCLUDE_DIR` overrides. The saved [main campaign runner](cpp/run_validation.py) and
[independent-control runner](cpp/run_controls.py) define the source vectors, case manifests,
and reference comparisons. They preserve existing case outputs; inspect their reuse/overwrite
guards before launching another campaign.

The separate time-domain calculations use Meep 1.35.1 in the workstation's `photonics-meep`
environment, with [versions recorded here](campaigns/fdtd/environment.json). The 3D FEM
investigation uses the isolated `~/.venvs/photonics-fem3d` environment;
its [package versions](campaigns/fem3d/environment.txt), case specifications, and source
snapshots are saved with the campaign. These engines are not dependencies of the radial
notebooks or of reading the exported HTML. Before launching new simulations, read
`~/work/RUNNING.md` and the [current execution record](EXECUTION.md), use the current shared
resource allocation, and keep each physical convergence control separate.

```bash
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 123 /home/mengren/anaconda3/envs/photonics-dl/bin/python -B -m pytest -q \
  tests/test_hyperlens_evanescent.py tests/test_hyperlens_angular.py \
  tests/test_hyperlens_shell.py tests/test_hyperlens_symmetry.py tests/test_notebook_toc.py
```

The later focused suites are `test_hyperlens_layers.py`, `test_hyperlens_imaging.py`,
`test_hyperlens_perturbation.py`, `test_hyperlens_fem.py`, `test_hyperlens_fdtd_reference.py`,
and `test_hyperlens_radiation.py`, all under `tests/`. The FEM suite compiles and runs the
independent C++ solver; the finite-source and radiation-transform tests require no Meep
or NGSolve run. Stored reports below distinguish the overlapping test selections rather
than adding their totals together.

The independent tests check differential-equation residuals with two finite-difference stencils,
radial power conservation across the turning region, 70-digit cylindrical current references,
numerical quadrature of the barrier action, two flat-limit sequences, and the fiber eigenvalue,
vector interface conditions, Maxwell curls, and 50-digit exterior profiles. These tests concern
the parameter ranges exercised here; they do not certify arbitrary angular orders or a future
device solver.

Notebook 02's independent tests additionally cover adaptive Fourier quadrature, Parseval's
identity, scalar and Cartesian-vector rotation, separate sampling/cutoff convergence at two
angular placements, two displaced Green functions with analytic electric fields, and direct
Poynting and Maxwell-stress integrals at several radii.

Notebook 03's independent tests add anisotropic Maxwell residuals, both material interfaces,
vacuum and displaced-source limits, core-source matching, passive loss, quadrature refinement,
and a separate physical-radius RK45 solution. Selected actual-geometry cases through angular
order 96 are compared with scaled Bessel bases evaluated independently at 150 and 190 digits.
High-order direct inner flux and a tiny reflected coefficient can be ill-conditioned even when
the complex field is accurate; these are not used as universal channel-accuracy certificates.

## Recorded results

### Notebook 01

The original executed notebook passed all 19 embedded checks. The December 10 revision
adds two checks and a vector-field figure, for 21 checks and eight figures. The stored
[validation report](results/nb01_validation.xml) records 20 independent physics tests and two
notebook-navigation tests passing. The
[numerical summary](results/nb01_summary.json) records the following values, together with the
parameters, software versions, and source hashes:

| Measurement | Recorded value | Meaning |
|---|---|---|
| Cylindrical radial current, m = 12 and R = 1 | 5.095014594 × 10⁻⁴ | Positive outward current for unit surface magnetic amplitude |
| Maximum relative error in direct cylindrical current | 2.644 × 10⁻¹² | Agreement with the exact Wronskian across the sampled turning region |
| Largest fiber interface residual | 2.895 × 10⁻¹⁴ | Matching of the vector Maxwell fields, with a unit absolute scale floor |
| Final even-family flat-limit error, m = 128 | 0.00544617 | Maximum absolute complex-field error over two planar decay lengths |
| Final odd-family flat-limit error, m = 129 | 0.00540320 | Same error definition on a distinct integer sequence |
| Leading WKB current error, m = 8 → 160 | 0.100765 → 0.00351699 | Relative error against the exact current at fixed surface wave number |

The planar and fiber radial fluxes are zero in these exact solutions. The cylindrical result
is a boundary-normalized exterior current, not a device transmission efficiency or a measured
resonator lifetime. The flat-limit errors are absolute errors with surface amplitude one;
they are not pointwise relative errors in the decaying tail.

### Notebook 02

All 29 original embedded checks passed. The December 10 revision has 38 checks and eleven
static figures, retaining the original animation. The stored [focused test report](results/nb02_validation.xml)
records 41 passing tests: 20 earlier exact-field tests, 19 new angular-field tests, and two
navigation tests. The [numerical summary](results/nb02_summary.json) and
[complex field arrays](results/nb02_fields.npz) preserve the calculation.

| Measurement | Recorded value | Meaning |
|---|---|---|
| Final boundary reconstruction error, placement 0 | 2.509 × 10⁻¹⁴ | Maximum absolute error at M = 128 on an independent angular grid |
| Final boundary reconstruction error, placement 0.317 rad | 2.831 × 10⁻¹⁴ | The same check after rotating the prescribed field |
| Worst final Green-function field error | 2.254 × 10⁻¹⁴ | Maximum discrepancy divided by maximum reference magnitude, over both source offsets and all three field components |
| Two-feature radial-power conservation error | 6.661 × 10⁻¹⁶ | Maximum relative difference from the Wronskian sum over six observation circles |
| Boundary error at M = 24, placement 0 | 0.166646 | Substantial missing boundary detail despite a relative total-power error of 2.887 × 10⁻¹⁵ |

The last row is an observable-specific convergence result for the prescribed boundary example.
It does not establish a detector's resolution or a material device's accuracy. For the helical
controls, multiplying the physical angular-flux-to-power ratio by angular frequency gives +3
and −3. Their equal standing superposition has zero net angular flux to numerical precision.
These are total angular-momentum fluxes measured from Maxwell stress.

### Notebook 03

All 38 embedded checks passed. The December 10 revision adds a matched-problem diagram,
bringing the figure count to ten. The [focused validation report](results/nb03_validation.xml)
records 78 passing tests: 39 earlier exact/angular-field tests, 37 finite-shell tests, and two
navigation tests. The [numerical summary](results/nb03_summary.json)
and [complex field arrays](results/nb03_fields.npz) preserve the parameters, measurements,
convergence controls, software versions, and source hashes.

| Measurement | Recorded value | Meaning |
|---|---|---|
| Worst final angular-cutoff difference | 4.461 × 10⁻⁸ | Largest component-normalized complex-field discrepancy for M = 112 versus M = 120, over five controls and two angular grid offsets |
| Worst radial-method comparison | 2.394 × 10⁻⁸ | Matched h/q state against tighter DOP853, including independent RK45 and selected orders through 120 |
| Worst 120-digit Bessel-basis discrepancy | 3.588 × 10⁻¹⁰ | Relative complex-state error in four independently evaluated hyperbolic/lossy controls |
| Direct two-source vacuum Green-function error | 1.296 × 10⁻¹⁰ | Maximum magnetic-field discrepancy divided by maximum direct reference magnitude |
| Worst total source-work budget error | 4.948 × 10⁻¹¹ | Matched-core source work versus outgoing power plus independent Joule loss |
| Lossy-shell radiative fraction | 0.70673915 | Outgoing power divided by the actual source work for the declared monochromatic toy tensor |

The cutoff comparison uses a finite M = 120 reference; it is not a rigorous infinite-tail
bound. The prescribed source gap and material parameters are part of that result. Tiny
individual high-order direct source currents are not claimed accurate. The hyperbolic and
near-radial examples produce a central exterior peak, so this benchmark does not demonstrate
two resolved images. Explicit layers and the published dispersive constituent models are
introduced in Notebook 04; the separate detector experiment is Notebook 06.

### December 10 foundation revision

[The revision audit](results/nb01_03_revision_validation.json) verifies that all original
NB01–03 numerical arrays remain bitwise unchanged and all original checks retain their
recorded values. [The focused report](results/nb01_03_symmetry_validation.xml) records
80 passing tests, including four new independent vector-symmetry checks.

### Notebook 04

[Reading copy](04_explicit_concentric_layers.html) · [Executed notebook](04_explicit_concentric_layers.ipynb)

The [stored summary](results/nb04_summary.json) records 64 passing embedded checks, nine
figures, high-precision Bessel references, independent radial integration, and positive
layer-by-layer Joule loss. The reusable `layers.py` renormalizes its radial state at each
interface and preserves both material traces. Both layer terminations use the same radial
fill fraction. Published material coefficients are reused; no new sample fit is claimed.

### Notebook 05

[Reading copy](05_limits_of_homogenization.html) · [Executed notebook](05_limits_of_homogenization.ipynb)

The [stored comparison](results/nb05_summary.json) records six embedded checks and five
figures. It uses period sequences 4/8/16/32 and 6/12/24/48, both terminations, two damping
levels, and a separate curvature control. Selected independent numerical refinements differ
by at most 2.813e-10 in the declared complex observable; that quantity is separate from
discrepancy against the effective medium.
The phase floor uses physically source-weighted channels, avoiding the enormous scale
variation of unit Hankel coefficients. The displayed 5% contour is an operational threshold.

### Notebook 06

[Reading copy](06_from_fields_to_images.html) · [Executed notebook](06_from_fields_to_images.ipynb)

The [stored measurement study](results/nb06_summary.json) records 90 embedded checks, six
figures, 72 declared pair cases, and 54 local separation-refinement cases. It checks the pupil,
pixels, angular cutoff, full-circle continuous single-source fitting, and visual classification
independently. Four primary cases meet the declared noise-free operational criteria; near
the transition, pixel-sensitive classifications are treated conservatively. Fixed source amplitudes and
fixed total source work are separate experiments. Every physical conclusion is limited to
the specified noise-free optics and constituent model; a central interference null does not
by itself establish resolution. [Independent imaging tests](results/nb06_validation.xml)
include exact displaced-source radiation, Parseval collection, coherent source work, and
off-grid single-source fitting, and a minimum crossing the periodic angular seam. The
[combined NB01–06 report](results/nb01_06_validation.xml) records 116 passing tests.

### Notebook 07

[Reading copy](07_angular_symmetry_breaking.html) · [Executed notebook](07_angular_symmetry_breaking.ipynb)

The [stored study](results/nb07_summary.json) has 71 embedded checks, ten figures, and 216
detector comparisons; [seven independent tests](results/nb07_validation.xml) pass. The reusable
`perturbation.py` derives the first-order response to displaced interfaces, including the
moving-interface terms in source work and absorption. The notebook distinguishes approximation
error from the independent finite-amplitude FEM calculation. It makes no resolution-improvement
claim. Its calculated conversion follows the rotational subgroup of C_Nv; mirror symmetry
is retained by the cosine deformation.

### Notebook 08: completed controls and pending finite-height results

[Reading copy](08_full_wave_and_finite_height.html) · [Executed notebook](08_full_wave_and_finite_height.ipynb)

Part A has [89 embedded checks](results/nb08_fem_part_a_summary.json),
[fourteen independent tests](results/nb08_fem_validation.xml), five figures, and 28 saved
simulation/control cases. It compares a conforming C++ FEM against radial references,
refines selected circular and corrugated cases, and separately changes integration quadrature,
outgoing-boundary cutoff, vacuum buffers, source cutoff, and joint device/source rotation.
The largest selected corrugated refinement differences are 9.66e-5 in exterior vector fields
and 2.89e-5 in powers, below the declared 1e-3 target. These controls validate the selected
cases, not every geometry or intermediate-amplitude mesh.

Part B's [planar material report](results/fdtd_material_control_reproduced.json) records a passing
Meep implementation of the same causal constituent models: two materials, two slab
thicknesses, a resolution ladder, and independent duration, absorbing-boundary, and time-step
controls. The worst final complex-amplitude error is 2.334e-4 and the largest final
volume-loss energy residual is 4.941e-7. The declared interface placement matters; separate
boundary-on-node controls retain their unmodified continuum references.

The [periodic FDTD extrusion control](results/fdtd/extrusion_validation.json) reproduces
the discrete 2D solution and its powers per unit length. This validates the dimensional/source
normalization. It does not certify the continuum accuracy of the curved material interfaces.
The exact bounded-source [resolution-128 comparison](results/fdtd/radial_comparison_r128_finite_source.json)
still has a device-field discrepancy of 8.156e-2, while its energy residual is 2.036e-4.
The accompanying material and convergence plots retain this failed accuracy gate.
[Independent finite-source tests](results/fdtd_source_validation.xml) and
[radiation-transform tests](results/radiation_validation.xml) pass without rerunning a
full-wave solver. They test reference formulas and measurement operations, not device accuracy.

The [periodic vector FEM report](results/fem3d_extruded/REPORT.md) independently
matches the explicit-layer radial solution and the C++ 2D solver. Its accepted
controls vary mesh, periodic height, geometry order, integration, and absorbing
boundary. The full cylindrical-surface error, including axial variation, passes
the declared target; averaging over the axial direction is not substituted for
that check. Earlier failing formulations and refinements remain in the record.

The [localized-source vacuum controls](results/fem3d_controls.md) separately
validate finite 3D electric and magnetic fields against a bounded-source Green
integral, then check the complex radiation against its known Fourier transform.
The worst accepted sampled vector-field error is 9.164e-4. These controls also
define total finite-device power, both physical mirror parities, and the positive
far-field collection measurement. They do not establish material-device accuracy.
The [saved-solution archive](results/fem3d_solution_archive.md) permits new field
slices and surface measurements without repeating a matrix factorization.

## Remaining approved work

Notebooks 01–07 and Notebook 08 Part A are implemented. The finite-height comparison remains
pending: the independent vacuum and invariant-extrusion references now pass, while
each material device still requires its own field, power, source, mesh, absorbing-boundary,
and measurement convergence checks. The declared family is a circular baseline and
one perturbed device at three heights. A fixed localized 3D source does not become an infinite line source
when the device grows taller. Numerical uncertainty must accompany the finite-height fields,
closed-surface power, and collection measurements. See [the execution record](EXECUTION.md)
for current controls and unresolved gates.

The stored 3D pilots are diagnostic calculations until those gates pass. No finite-height
device-accuracy or imaging-improvement claim is established here.
