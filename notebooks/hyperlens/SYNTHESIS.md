# Scientific synthesis and results index

Status: December 10, 2026. Notebooks 01–07 and Notebook 08 Part A are complete
within their declared scope. Notebook 08 Part B has validated reference problems,
but **finite material-device accuracy remains unresolved**. The planned comparison
across finite heights is incomplete; no height trend is inferred here. The
[approved plan](PLAN.md), [measurement contract](EXPERIMENT_CONTRACT.md), and
[execution record](EXECUTION.md) define the scope and retain the unsuccessful
calculations alongside the successful controls.

The original question has a definite answer: evanescence does not require a flat
surface. What happens outside a curved boundary depends on the complete Maxwell
problem, including its preserved propagation quantities and radiation condition.
Turning that observation into an imaging device requires further steps: matching
a source to the material, resolving its interfaces and loss, and specifying what
an optical measurement actually collects. This series follows those steps without
treating success at one as proof of the next.

## Reading and evidence index

The reading copies contain the derivations and calculated figures. Each numerical
summary records the parameters, checks, and provenance for its own experiment;
For Notebooks 01–07, the corresponding `nbNN_fields.npz` files retain complex
numerical arrays. Notebook 08 preserves its separate full-wave campaign arrays.

| Notebook | Reading copy | Principal result and boundary of the claim | Numerical evidence |
| --- | --- | --- | --- |
| 01. Evanescence and curvature | [Read](01_evanescence_and_curvature.html) | Curved interfaces support both a radiating near-surface barrier and a genuinely confined exterior, under different boundary conditions. | [Summary](results/nb01_summary.json), [tests](results/nb01_validation.xml) |
| 02. Angular momentum and information | [Read](02_angular_momentum_and_information.html) | The signed integer angular label follows from rotations; vector components and angular-momentum flux must be treated consistently. Propagation of prescribed boundary detail is not a detector test. | [Summary](results/nb02_summary.json), [fields](results/nb02_fields.npz) |
| 03. A finite ideal hyperlens | [Read](03_ideal_hyperlens.html) | Both interfaces, reflected fields, source work, and loss determine a finite shell's response. Mathematical tensor controls do not yet validate a layered material. | [Summary](results/nb03_summary.json), [fields](results/nb03_fields.npz) |
| 04. Explicit concentric layers | [Read](04_explicit_concentric_layers.html) | A matched layered solver resolves termination effects and positive layer absorption using the same constituents as its effective-medium comparison. | [Summary](results/nb04_summary.json), [fields](results/nb04_fields.npz) |
| 05. Limits of homogenization | [Read](05_limits_of_homogenization.html) | Effective-medium accuracy depends on angular order, termination, loss, and geometric scales. A numerically converged stack can disagree strongly with its local average. | [Summary](results/nb05_summary.json), [maps and arrays](results/nb05_fields.npz) |
| 06. From fields to images | [Read](06_from_fields_to_images.html) | A declared, noise-free measurement separates collection, interference, calibrated peak resolution, and distinction from a single source. | [Summary](results/nb06_summary.json), [detector arrays](results/nb06_fields.npz) |
| 07. Angular symmetry breaking | [Read](07_angular_symmetry_breaking.html) | Controlled corrugation mixes the predicted sectors; independent FEM resolves where the first-order approximation fails. No resolution improvement is claimed. | [Summary](results/nb07_summary.json), [fields](results/nb07_fields.npz) |
| 08. Full-wave checks and finite height | [Read](08_full_wave_and_finite_height.html) | Independent 2D agreement and 3D reference controls pass. Finite-device convergence remains incomplete. | [Part A](results/nb08_fem_part_a_summary.json), [current Part B status](results/nb08_progress_summary.json) |

The [foundation revision audit](results/nb01_03_revision_validation.json) records
that the notation and vector-symmetry revisions preserved the original NB01–03
numerical arrays. The [focused test report](results/nb01_08_validation.xml) is a
cross-notebook implementation check; it does not replace the separate full-wave
convergence receipts.

## From geometry to a matched source and device

Notebook 01 compares three exact problems. A planar exterior field can decay
without normal power flow. An outgoing cylindrical harmonic can decay strongly
near its inner circle while carrying positive radial power; its local tangential
wave number decreases with radius. A straight dielectric fiber provides the
counterexample to a flat-surface requirement: its matched TE01 mode has a curved
boundary and an exterior that remains radially evanescent, while power travels
along the axis. Conserved axial propagation and fixed angular order lead to
different exterior equations. The outgoing cylindrical example is not a computed
material resonance or a quality-factor measurement.

Notebook 02 supplies the representation-theoretic connection. The functions
`exp(i m phi)` carry the integer rotation label `m`. The radial Bessel order is a
different quantity and can become imaginary in an anisotropic medium without
changing the integer angular label. Cartesian electromagnetic components can
contain shifted angular factors while the complete vector field transforms in
one angular sector. Reflections additionally distinguish polar electric fields
from axial magnetic fields. Direct Maxwell-stress measurements establish the
signed angular-momentum flux; neither phase winding nor this representation label
is automatically a Berry phase or a band-topological invariant.

Notebook 03 then replaces prescribed boundary data with a finite matched shell.
An imposed total field at the inner radius and a fixed source coefficient are
different experiments. In the latter, the reflected field changes the work done
by the source. Both material interfaces and independently integrated Joule loss
enter the balance between source work, outgoing power, and absorption. A large
field-transfer amplitude therefore cannot be read directly as an efficiency.
The ideal hyperbolic and near-radial examples are useful Maxwell benchmarks;
their exterior peaks do not demonstrate two resolved images.

## Explicit layers change the model, not the meaning of convergence

Notebooks 04–06 use published dispersive silver and alumina models, with provenance
in [materials.py](materials.py). Their local effective tensor is derived from the
same constituent values and radial filling fractions used in the explicit stack.
These are published constitutive fits, not measurements of a fabricated sample.
Film roughness, microscopic nonlocal response, and sample-specific uncertainty
are outside the comparison.

The layered calculation retains the interfaces suppressed by local averaging.
Reversing the termination changes source coupling and radiation even though the
local tensor is unchanged. Equal radial filling also does not mean equal annular
material volumes after reversal. These distinctions survive independent numerical
checks and belong to the finite-device model.

Notebook 05 tests two interleaved period families, both terminations, and a damping
sensitivity control. The relevant scales include the radial period relative to
wavelength and curvature radius, angular variation `|m|/r`, and radial variation.
Its selected independent numerical discrepancy is at most `2.813e-10`, whereas
many explicit-layer responses remain outside the declared 5% effective-medium
criterion. The [saved maps](results/nb05_fields.npz) concern source-weighted complex
channels and a specified amplitude floor. They do not supply a universal period
threshold for every source, material, or observable.

## A measured image and its power cost

Notebook 06 applies a fixed collection aperture, polarization response, focusing
phase, and pixel-integrated square-law detector to outgoing radiation. Its
single-source alternative searches the full source circle and refines the fit
continuously. A visual two-peak condition, calibrated peak positions, and a
single-source discrepancy exceeding numerical uncertainty are separate tests.
Unstable coarse/fine pixel classifications are not accepted as resolved cases.

The [recorded comparison matrix](results/nb06_summary.json) contains a specific
positive result, with a substantial cost. For the in-phase pair at half-angle
`0.45` radians, the effective medium and the 48-period, silver-first stack pass
the operational criterion at both tested placements. Vacuum does not pass that
same visual criterion. At half-angles `0.13` and `0.25`, none of these three models
passes the primary in-phase criterion. This outcome concerns the declared optics
and calibration; it is not a universal diffraction limit or a noise-limited
camera result.

For the centered, widest in-phase pair, the stored collection efficiencies are
approximately `0.002113` for the explicit stack and `0.329342` for vacuum. These
are collected power divided by each experiment's actual source work. The image
classification and the power cost must both be retained. Comparisons at fixed
source strength and after rescaling the entire coherent source vector to fixed
work answer different questions; independently normalizing the emitters would
change the experiment. Coherence, aperture, placement, and local separation
controls are preserved in the notebook rather than reduced to one favorable image.

## Controlled mixing and independent full-wave checks

Notebooks 07–08 use a separately declared compact device for full-wave work:
`a=0.6`, `b=1.4`, source radius `0.45`, and four silver/alumina layers. The main
radial imaging comparison used `a=1`, `b=3`, and source radius `0.85`. Results from
these geometries are not interchangeable.

A cosine deformation with `N` folds permits angular changes by multiples of `N`;
its first-order response couples `m` to `m+N` and `m-N`. Notebook 07 derives the
interface jumps and includes the moving-boundary contribution to absorption.
Independent C++ FEM confirms the coupling mechanism, rotation covariance, and
the finite-amplitude departure from the derivative approximation. That departure
is kept separate from the FEM mesh uncertainty. The compact device's primary
in-phase images remain dominated by a central feature; the
[summary explicitly records that no resolution improvement is claimed](results/nb07_summary.json).

Notebook 08 Part A solves the spatial 2D problem directly with curved finite
elements rather than radial channel propagation. Circular references and selected
corrugations pass independent field, power, boundary, integration, and rotation
controls at the declared full-wave target. The
[Part A summary](results/nb08_fem_part_a_summary.json) identifies the selected
refined cases; intermediate-amplitude campaign members do not all have individual
finer-mesh controls. Excellent discrete power closure is a consistency check,
not a substitute for this independent evidence.

## Finite-height status: references pass; devices remain unresolved

The [causal-material slab gate](results/fdtd_material_control_reproduced.json)
passes, while the [curved-device FDTD comparison](results/fdtd/radial_comparison_r128_finite_source.json)
does not meet the field target. This distinction motivated conforming vector FEM
using the existing NGSolve C++ engine. Its
[finite-source vacuum gate](results/fem3d_vacuum_acceptance.json) and
[periodic layered-cylinder gate](results/fem3d_extruded/acceptance.json) pass their
declared controls. The [periodic report](results/fem3d_extruded/REPORT.md) preserves
the failed alternatives as well as the accepted refinements.

The periodic source is uniform along the axis and matches an independent 2D
source spectrum. The finite experiment instead holds a localized, bounded
magnetic current fixed. Increasing device height around that emitter does not
produce an infinite line source. Finite powers and 2D powers per axial length
also require different dimensional units.

The first finite material-device order comparison fails the target. The
[acceptance receipt](results/fem3d_device_h1_circular_p6_p7_attempt1_acceptance.json)
therefore leaves complete device acceptance false. A subsequent
[fixed-coefficient surface audit](results/fem3d_p6_surface_audit_attempt1/summary.json)
passes its quadrature comparisons but still fails surface-position invariance.
The [spatial diagnostic](results/fem3d_stage1_spatial_diagnostic.json) records
localized end-region differences and their sensitivity to a few samples; it does
not establish a unique error mechanism or a physical height effect.

What remains is actual-device convergence, the independent material-end, mesh,
operator-integration, source, and outgoing-boundary controls needed to resolve
the observed failures, and then the
[six-device finite-height comparison](campaigns/fem3d/finite_device_plan.md).
Every reported field, radiated power, collection quantity, and energy-flow
partition needs its own uncertainty. Three-dimensional cone collection is a
power measurement, not Notebook 06's image-forming operator. No finite-height
resolution or corrugation advantage is established by the current pilots.

## Reproducibility entry points

- Open the HTML reading copies above for the derivations and executed plots.
  Their `.ipynb` companions contain the executed code. Canonical editable sources
  are `_build/nb01.py` through `_build/nb08.py`.
- Follow [README.md](README.md#rebuilding-and-validation) for the project Python
  environment, explicit worktree `PYTHONPATH`, one-thread library settings, and
  the [notebook build wrapper](_build/build.sh). NB07 and NB08 reading-copy
  rebuilds consume stored full-wave results; they do not launch the campaigns.
- The [2D C++ solver guide](cpp/README.md), [main runner](cpp/run_validation.py),
  and [independent controls](cpp/run_controls.py) describe the reusable spatial
  solver. The [periodic 3D guide](cpp/EXTRUDED.md) and finite campaign manifests
  record separate environments, source snapshots, and resource receipts.
- Numerical summaries and campaign receipts identify source hashes, settings,
  and acceptance scope. Preserve original failures and use fresh output stems
  for new attempts. Check the [execution record](EXECUTION.md) and the shared
  workstation's `~/work/RUNNING.md` before new computation; the latest user limit
  is 64 combined threads, subject to available memory and shared allocation.

