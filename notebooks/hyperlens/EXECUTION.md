# Execution record: approved NB01–08 program

The user approved `PLAN.md` on December 10, 2026. Work is in the dedicated
`codex/evanescent-hyperlens` worktree. This record distinguishes completed
calculations, numerical failures, and implementation still in progress.

## Completed foundation and radial measurements

- NB01–03 have been revised and executed. All original numerical arrays are
  bitwise unchanged; the revision adds notation, polar/axial vector transformations,
  physical reflections, and a diagram of the matched source/device problem.
  Evidence: `results/nb01_03_revision_validation.json`.
- NB04 implements renormalized layered radial propagation, both terminations,
  published constituent models, positive layer absorption, and independent
  high-precision references. Its summary records 64 embedded checks.
- NB05 executes the frozen two-family layer-count comparison, two losses,
  terminations, and controlled curvature experiment. Selected independent radial
  integrations differ by at most 2.813e-10 in the declared complex observable.
- NB06 executes the collection and detector model, 72 source/coherence/placement
  comparisons, and 54 local separation refinements. It refines pixel classification
  and continuous single-source angle fits. Its claims are noise-free and restricted
  to the declared collection model.
- `results/nb01_06_validation.xml` records 116 passing independent tests. Main
  testbed samplers and Bayesian inference modules were not changed.
- The subsequent `results/nb01_08_validation.xml` records 145 passing focused
  tests, including periodic source fitting, the C++ FEM, finite-source Green
  reconstruction, and an independently checked three-dimensional radiation
  transform. The finite-height FEM accuracy controls are separate saved campaigns.

## Corrections made during review

The NB05 amplitude floor originally used unweighted unit-Hankel source responses.
Those responses have an enormous variation of scale across angular order, masking
important low-order errors. The final floor is applied after weighting by the
physical single-source spectrum J_|m|(k0*rho). The final maps and summaries were
rebuilt after this correction.

NB06 originally compared only discrete single-source templates and refined image
values without reclassifying the visual criterion. The final version refines every
bracketed angular minimum continuously, includes fitting-grid changes in its
conservative distinguishability uncertainty, rechecks classifications on finer
pixels, and refines the observed separation-transition interval. The two-peak
criterion and single-source discrepancy remain distinct measurements.

A second independent review found that the alternative-source fit must search the
entire source circle, rather than only the interval occupied by the proposed pair.
NB06 now searches 721 endpoint-excluded angles and continuously refines every
periodic bracket, including the seam. A separate 1,024-angle review of all 72 cases
found no better fit. The four primary operational passes remain. NB07 was rebuilt
with the same periodic fitting API; its fit residuals changed only at roundoff.
The seven imaging tests include a regression for a minimum crossing the seam.
NB05's prose also now distinguishes radial thickness fractions from annular volumes.

## Current resource limit

The user's latest instruction reduces the combined ceiling for our jobs to 64
threads. It supersedes the initial 128-thread resource allowance recorded in the
frozen comparison contract; the physical and measurement definitions are unchanged.
The current 3D FEM pilots use eight threads plus a separate two-thread extrusion
control, with explicit memory ceilings. Other projects' processes remain untouched.

## Full-wave work in progress

The independent C++ 2D FEM uses conforming curved elements and exact circular
vacuum Dirichlet-to-Neumann boundaries. A frozen 22-case campaign includes circular
refinements, two angular symmetries, signed displacements, and finer selected meshes.
Evidence is under `results/nb08_fem_part_a/`. NB07 cross-checks its first-order
shape derivative against those finite-amplitude solutions.

The causal FDTD material gate is complete. `results/fdtd_material_control.json`
records published-library agreement, two slab thicknesses, two materials, a mesh
ladder, and separate duration/PML/Courant controls. The worst final complex slab
discrepancy is 2.334e-4 and the largest volume-loss budget residual is 4.941e-7.
The complete small campaign was reproduced from the final saved driver into
`results/fdtd_material_control_reproduced.json`; all nine gates pass, source hashes
match, and the three reported worst-error metrics are identical to the original.
The original receipt remains available.

Two FDTD pilot errors were corrected before device interpretation:

1. Meep's spatial source callback receives source-relative coordinates; the first
   vacuum attempt mistakenly applied the source offset a second time. Its tiny
   fields are retained as an invalid attempt, not calibration data.
2. Centered electric fields multiplied by a scalar averaged dielectric value give
   incorrect loss at metal boundaries. Colocated Yee-grid E and D instead give
   loss through 2*pi*f*Im(conj(E) dot D), consistent with Meep's native flux
   normalization. The independent planar gate verifies that normalization.

The corrected extruded 3D FDTD control agrees with the corresponding 2D discrete
solution to 1.16e-15 in the sampled complex field; per-length powers agree to
floating-point precision. This tests dimensional/source normalization, not continuum
accuracy of the metal interface.

Curved-interface FDTD accuracy remains unresolved: radial-reference field errors
are 0.1570, 0.1034, and 0.08156 at resolutions 64, 96, and 128. The resolution-128
energy residual is only 2.04e-4, illustrating why a closed discrete energy budget
does not certify continuum field accuracy. See `results/fdtd/radial_comparison_r*.json`.
No quantitative finite-height conclusion may be based on those unresolved fields.

A single finite-height Meep case is a resource/visualization pilot. A conforming
3D FEM route using the existing C++ NGSolve/Netgen engine is being investigated
to avoid staircased metal interfaces. Its environment is isolated at
`/home/mengren/.venvs/photonics-fem3d`. The proposed finite-source formulation is
curl(eps^-1 curl H) - k0^2 H = i*k0*M, with E=i*curl(H)/(k0*eps). It must pass
independent vacuum, material-interface, outgoing-boundary, and power checks before
device conclusions. This is an existing engine, not a new general-purpose 3D solver.

The periodic full-vector FEM control is complete. Its final receipt is
`results/fem3d_extruded/acceptance.json`. All six accepted physical controls pass:
primary, PML, refined period height, independent mesh, integration, and curved
geometry. The primary full-surface vector-component error is at most 6.384e-4;
the refined longer-period result is at most 1.791e-4. The direct matched C++ 2D
comparison differs by at most 4.017e-4. Two narrowly failing fifth-order height
cases and the unsuccessful mapped-PML implementation remain in the evidence.
The production driver and dependencies are preserved in an immutable snapshot.
Zero Bloch phase alone does not force a discrete tetrahedral solution to be
independent of z, so full-surface and forbidden-component checks were required.

The three-dimensional radiation helper has independent dipole and source-Fourier
checks. Its complex error norm now uses physical solid-angle weights. Collection
means polarization-summed power within a 60-degree cone about +x, with its own
quadrature refinement; it is not NB06's image operator. A fourth independent
radiation test verifies the weighted norm. Finite-radius probes retain their
explicitly declared sampled-vector norm.

A bounded p4 solver benchmark found no demonstrated speedup from four-thread
OpenBLAS or the already installed Pardiso runtime. Pardiso used less memory, and
all tested backends reproduced the reference fields within 6.2e-15. The earlier
baseline was measured under a different workstation workload, so no universal
scaling claim is made. Details: `results/fem3d_performance/README.md`.

The localized-source vacuum gate now passes at p7. Its worst sampled vector-field
error is 9.164e-4, source-work error 8.582e-5, and radiation error 9.430e-5 against
the independent bounded-source Green/Fourier reference. The solid-angle-weighted
complex far-field error is 1.340e-4; the doubled-sampling and displaced-surface
radiation controls also pass. These are vacuum checks, not material-device
acceptance. Details and the distinct norm definitions are indexed in
`results/fem3d_controls.md`.

The first finite material-device pair completed under an immutable manifest.
It fails the declared target: the largest sampled p6/p7 vector difference is
2.915%, and the complex far-field difference is 2.479%. The p7 calculation used
47.79 GiB and 941.03 seconds. Expansion to other heights remains gated by the
device's own convergence. Subsequent driver revisions preserve the curved mesh
and full complex solution for inexpensive denser sampling; a separate multi-material
round-trip control checks that storage operation below 1e-6. Resampling improves
the pictures and measurements, not the underlying Maxwell discretization.

An archive-enabled p6 replay reproduced the original fields/powers within
5.69e-15/4.70e-15. Composite surface integration with fixed coefficients then
passed independent axial, radial, angular, joint, and shifted-node controls
on two cylinders. Their residual complex-radiation difference is 3.740e-3,
so the Maxwell discretization still needs refinement. The measurement helpers,
source snapshots, and complete receipts are saved. Dense 201-point field views
and pilot radiation plots carry explicit unvalidated labels.

The smallest end-edge mesh guard is a candidate for one bounded refinement;
the tighter high-order guards exceed practical direct-factorization memory.
Before a large solve, a separate operator-integration diagnostic and small
iterative/direct equivalence controls are being checked. These investigations
do not relax the 1e-3 device target or authorize expansion through a failed gate.

## Remaining work

NB07 is now complete: 71 embedded checks, seven independent tests, ten figures,
and 216 detector cases. NB08 Part A is complete: 89 embedded checks, fourteen
independent tests, five figures, and 28 saved physical/control cases. Selected
corrugated FEM refinements differ by at most 9.655e-5 in exterior vector fields
and 2.889e-5 in powers; these pass the declared 1e-3 target.

Assemble NB08's independently validated parts, complete the
bounded finite-height comparisons with numerical uncertainty, inspect all figures,
update navigation and the results synthesis, then make local commits. Private
references remain ignored and are not copied into artifacts. No GitHub push is
authorized without another check with the user.
