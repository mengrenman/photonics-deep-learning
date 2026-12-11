# Evanescent fields, curvature, and hyperlens imaging: NB01–08

Status: approved by the user for execution, December 10, 2026. Implementation and validation
are in progress. NB01–03 are the existing validated foundation. The frozen comparison and
measurement choices are recorded in `EXPERIMENT_CONTRACT.md`.

## Aim and scope

Determine how curvature, symmetry, material layering, and the measurement determine which
fine spatial features can be recovered outside a cylindrical device. Compare a local
effective medium with explicit layers, then test controlled angular conversion and finite
axial length.

Three questions remain separate throughout:

1. Did the numerical calculation converge to the specified Maxwell problem?
2. Does the effective-medium model approximate the explicit material structure?
3. Does the specified measurement distinguish the source features?

A validated finding of poor homogenization or no imaging improvement is a useful result.
A failed numerical accuracy check is an unresolved calculation, not a physical conclusion.

The approved scope would include eight self-contained executed notebooks, HTML reading copies,
reusable solvers, independent tests, stored numerical outputs, explanatory figures, convergence
reports, and updated navigation. The program uses one declared two-dimensional polarization
until the selected full-vector three-dimensional studies in NB08. A separate topological-band
or SSH series, broad material optimization, and a new general-purpose 3D FEM package are
outside this scope.

## Overview

| Notebook | Main question | Status and proposed work |
|---|---|---|
| 01. Evanescence and curvature | Does an evanescent exterior require a flat boundary? | Revise the existing exact-field notebook. |
| 02. Angular momentum, rotations, and reflections | What does the angular label mean, and what does symmetry preserve? | Expand the existing representation-theory explanation. |
| 03. A finite effective-medium hyperlens | Which angular fields reach the exterior, and what work does the source supply? | Clarify the existing finite-shell benchmark and its role. |
| 04. Explicit concentric layers | What changes when the ideal tensor is replaced by actual interfaces? | Implement and independently validate a stable layered radial solver. |
| 05. Where homogenization succeeds and fails | Which length scales and losses control effective-medium accuracy? | Produce an observable-specific validity map. |
| 06. From source to measured image | Does improved field transfer lead to distinguishable source features? | Introduce a declared collection and detector model. |
| 07. Controlled angular symmetry breaking | Can predictable angular conversion improve measured information? | Test one weak corrugation family and its selection rules. |
| 08. Independent full-wave checks and finite axial length | Which conclusions survive an independent solver and a finite-height device? | New C++ 2D FEM plus selected 3D calculations using an existing C++ engine. |

## Shared conventions and measurement contract

- Retain exp(-i omega t), float64/complex128, explicit field components, and the existing
  source and power units. Use m for the signed angular label, p for a separate radial branch
  index, nu for the radial Bessel order, and beta for axial propagation.
- Explain active rotations consistently. Treat electric fields as polar vectors and magnetic
  fields as axial vectors when reflections are introduced.
- Preserve NB03's mathematical tensor controls. For the new physical comparisons, select one
  documented metal–dielectric material family and derive the effective tensor from the same
  constituent values, fill fraction, and frequency used in the explicit layers.
- Establish a passive causal material representation early enough to use its values consistently
  in NB04–08. Validate a Drude–Lorentz fit and planar-slab response before time-domain work.
  State clearly whether a parameter set is a mathematical benchmark or a fit to published data.
- Carry two distinct source budgets: fixed complex source strengths, and a separate experiment
  in which the entire source vector is rescaled to fixed total source work. Include mutual
  interference and device backaction. Do not normalize the emitters independently.
- Define the NB06 collection operator, pixels, source coherence, and discrimination criterion
  before selecting the NB04–05 production comparisons. Record the choices before examining
  device performance.

## NB01 — Evanescence and curvature

**Retain:** the exact planar exterior, outgoing cylindrical harmonic, matched TE01 fiber mode,
controlled flat limit, stable Wronskian current, and existing numerical controls.

**Add:** a shared notation guide, a TE01 vector-field illustration, and a direct explanation of
why transverse decay can coexist with axial transport. Use the vector illustration to prepare
NB02's distinction between moving a scalar pattern and rotating a complete field. State that
localization alone is not evidence of a topological boundary state.

**Figures:** retain amplitude, phase, flux, and flat-limit plots; add a vector view of the fiber
field with a clearly labeled physical rotation.

**Completion:** revised prose and illustration agree with the existing exact mode; rebuild the
notebook and rerun the relevant controls. No new large simulation is required.

## NB02 — Angular momentum, rotations, and reflections

**Retain:** the active SO(2) derivation, integer angular characters, J=L+S construction,
Cartesian component orders m±1, Maxwell-stress measurement, and vacuum propagation controls.

**Add:**

- Compare coordinate-only, polarization-only, and joint physical rotations using a concrete
  vector field. A polarization-only rotation need not produce another exact mode.
- Introduce O(2), which includes reflections. SO(2) alone does not force equal responses for
  opposite angular labels; the mirror symmetry of our present media supplies that relation.
- For a vertical mirror, explicitly transform H_z as -H_z(r,-phi). Distinguish an even scalar
  profile from the physical electromagnetic mirror parity.
- Distinguish angular representation labels, spatial phase winding, Berry/Zak phases, and
  topological band invariants. For one pure scalar harmonic its spatial winding equals m;
  this fact does not establish a topological band or protected transport.

**Figures and controls:** compare the three rotations, mirror-related fields, and the appropriate
opposite-order responses. Check representation composition and reconstructed vector fields,
including the axial-vector sign.

## NB03 — A finite effective-medium hyperlens

**Retain:** the anisotropic Maxwell derivation, independent radial channels, both interface
conditions, fixed-boundary and fixed-source experiments, coherent source pair, passive loss,
source-work budget, independent Bessel references, and truncation controls.

**Add:** a diagram connecting source excitation, radial propagation, exterior extraction, and
the chosen observation. These stages belong to one matched boundary-value problem; the diagram
must not imply independent transmission factors that neglect reflections.

Explain that both a cylindrically aligned tensor and concentric isotropic layers preserve the
same angular sectors. An off-axis source can excite many sectors without the device mixing them.
State how the new constituent-based benchmarks connect to the existing mathematical tensors.

**Completion:** preserve the current result that the displayed controls do not demonstrate two
resolved images. The revision changes the explanation and comparison framework, not that result.

## NB04 — Explicit concentric layers

**Question:** How accurately does a homogeneous tensor reproduce a finite stack of circular
material interfaces under the same excitation?

Implement stable radial scattering or admittance propagation. Avoid multiplying an unscaled
transfer-matrix chain through strongly evanescent layers. Derive the leading radial harmonic
average and tangential arithmetic average from the actual constituents.

**Minimum controls:** vacuum and equal-material limits; a homogeneous shell split into
artificial sublayers; one positive-permittivity pair; one hyperbolic pair; both inner-layer
terminations. Preserve radii, source geometry, fill fraction, and constituent parameters in
each effective-versus-explicit comparison.

**Figures:** layer geometry, complex angular transfer, amplitude and phase within the stack,
layer-resolved absorption, interface residuals, and common-scale fields.

**Completion:** independently match selected cases with high-precision Bessel solutions;
verify H_z and tangential E at every interface; recover subdivision invariance; and close
source work = outgoing radiation + summed positive material absorption.

## NB05 — Where homogenization succeeds and fails

**Question:** Is a small layer period relative to the vacuum wavelength sufficient, and which
additional scales predict failure?

Refine layer count along two interleaved sequences, using both terminations. Cover propagating,
inner-barrier, and exterior-barrier angular regimes; at least two nonzero loss levels; and a
small separate curvature comparison. When changing curvature, control shell thickness and
the local tangential wave number so the effects are not inadvertently mixed.

Compare errors against d/r, |m|d/r, and |k_r|d as well as d/lambda0, where d is the local period.
Keep radial-solver and angular-truncation errors below the model discrepancies being interpreted.

**Figures:** complex-transfer error maps, termination comparisons, two-family convergence
curves, phase errors in sufficiently bright channels, and error versus local length scales.

**Completion:** an accuracy map with both successful and failed effective-medium regimes.
A provisional 5% discrepancy contour in declared observables may summarize practical agreement;
it is an operational threshold, not a universal homogenization theorem.

## NB06 — From source to measured image

**Question:** Do the fields provide useful separation information under a specified measurement?

Retain the exterior-circle fields as diagnostics. Add a declared ideal collection/polarization
operator, finite aperture, and pixel-integrated square-law signal. Distinguish a near-field
probe from an image formed using propagating radiation. Signed local radial flux must not be
clipped and relabeled detector intensity.

**Minimum comparison:** vacuum, effective medium, and one numerically converged layered device;
three source separations with local refinement around a transition; relative phases 0, pi/2,
and pi; and mutually incoherent averaging. Use the in-phase pair as the primary continuation
of NB03. Check more than one source placement relative to the collection aperture.

**Measurements:** peak positions, valley contrast, absolute collected power, collection
efficiency relative to actual source work, and discrepancy from a best-fitting single-source
image. Repeat under fixed source strengths and fixed total source work.

A proposed visual criterion is a valley at least 20% below the weaker peak, with both peaks
within one-quarter of the intended separation of their calibrated expected positions.
Require numerical margins smaller than these thresholds and distinguishability from the
single-source alternative. These are declared operational criteria, not a universal Rayleigh
limit. An out-of-phase interference null alone is insufficient.

If a noise-limited result is reported, declare the noise model and calibrate the single-source
comparison over independent noise realizations. Keep noise-free numerical distinguishability
separate from a claim about a real camera.

**Figures:** single-source responses, detector images, separation/phase/aperture comparisons,
power costs, and numerical uncertainty on any claimed improvement.

## NB07 — Controlled angular symmetry breaking

**Question:** Can a controlled angular conversion improve measured source distinguishability,
and what mixing or phase distortion accompanies it?

Use one nonintersecting interface-corrugation family, proportional to cos(N phi), applied
consistently to the layered interfaces. Bound the deformation to keep a positive source gap
and positive layer thicknesses. Compare N=2 and N=4, the circular reference, and three small
amplitudes with selected sign reversals. This is a controlled experiment, not a geometry search.

The full cosine geometry retains mirrors (C_Nv); its rotation subgroup already gives the exact
selection rule m'-m=jN. Leading conversion from the single-harmonic weak perturbation is
m to m±N. Symmetry allows a coupling without guaranteeing that it is large.

**Method:** derive a coupled-angular-channel or perturbative model around the validated radial
solution, then cross-check selected cases with the independent solver developed for NB08.

**Figures:** complex channel-conversion matrices, allowed and forbidden amplitudes versus
perturbation strength, phase/field maps, and the same detector measurements used in NB06.

**Completion:** recover the circular limit; verify rotation covariance, selection rules, and
resolved perturbation scaling; converge forbidden-channel leakage; and retain energy accounting.
Allow angular momentum transfer to the device after continuous rotation symmetry is broken.

## NB08 — Independent full-wave checks and finite axial length

**Question:** Which conclusions survive an independent discretization and a genuinely
finite-height device? NB03 already has finite radial thickness; axial extent is the new issue.

**Part A: independent 2D calculation.** Implement an appropriate C++ finite-element solver for
the z-invariant H_z problem, including its anisotropic weak form where needed, material
interfaces, sources, and outgoing boundaries. The existing C++ slab solver is a useful
engineering precedent, not an annular or general 3D solver.

Validate vacuum/cylinder references, the homogeneous annulus, one explicit layered shell,
and one weak angular perturbation. Refine mesh/order, interface geometry, outgoing boundary,
angular measurements, and linear-solver residual independently. Cross-check complex fields
and the complete power budget against NB04 and NB07.

**Part B: selected 3D devices.** Use an existing C++ full-vector engine, with Meep as the
current practical choice, and a new annular-device driver. Its existing periodic-fin driver
does not already support this geometry. First establish a z-invariant/periodic extrusion
that reproduces the 2D solution.

Then compare one baseline layered device and one selected perturbed device at three finite
heights, with targeted mesh, time-window, PML, source, and detector refinements. Start from
the least expensive informative design selected from the earlier notebooks, not the largest
possible layer count.

Specify the finite 3D source orientation, physical regularization, axial extent, and work.
A localized 3D emitter does not approach an infinite line source merely because the device
gets taller. Use a separate matched source-extension control for the 2D limit.

**Figures:** finite-device geometry, field slices, selected phase animations, closed-surface
energy flow, collection patterns, finite-height trends, and independent convergence panels.
Identify monochromatic phase animations separately from actual FDTD transients.

**Completion:** independent agreement for the reference geometry before interpreting
finite-height changes; source work balanced against absorption and radiation through a
closed surface, including end faces; uncertainty recorded for each reported device observable.

## Numerical targets and computing strategy

These are proposed acceptance targets, not measured results:

- Reduced radial/analytical comparisons: approximately 1e-6 or better in declared normalized
  complex observables, with tighter selected high-precision controls.
- Primary full-wave complex observables and integrated powers: approximately 1e-3.
- Phase errors are meaningful only above a declared amplitude floor. Near dark channels,
  use absolute complex errors rather than unstable relative phase.
- A claimed physical improvement must exceed the estimated numerical uncertainty comfortably;
  target an uncertainty below one-fifth of the reported effect.

Set the precise observable norms, amplitude floors, and individual error budgets before each
production batch. Do not relax a target because a favored device fails it. Numerical failure,
effective-medium disagreement, and lack of imaging improvement receive separate statuses.

NB01–03 require lightweight rebuilds. NB04–07 use analytical, radial, and reduced calculations,
with bounded parallel sweeps where useful. NB08 can justify hours-long and overnight batches.
Wall-clock estimates will come from pilots on the actual dispersive geometry; no unmeasured
128-thread speedup or fixed completion time is promised.

Before a heavy batch, reread the shared-workstation running log, measure peak memory and
parallel scaling, select explicit CPU affinity, and preserve headroom for the other project.
Use up to the currently authorized 64 threads across all our jobs, where shared allocation and measured scaling support
it. Compare concurrent independent cases with more ranks per case. Never stop another
project's processes.

Each production batch has a finite case manifest, saved checkpoints, a declared resource
ceiling, and restartable outputs. Expand only to resolve a stated uncertainty. If a numerical
gate remains unresolved at the feasible resource limit, preserve the evidence and identify the
blocker; do not label that device validated.

## Execution order and delivery

1. Revise NB02's notation/reflection treatment, propagate the conventions into NB01 and NB03,
   update the series map, and rebuild the completed notebooks.
2. Freeze the NB06 measurement contract and the shared constituent-material model.
3. Implement and validate NB04, then conduct NB05's bounded comparisons.
4. Complete NB06 with the selected converged models.
5. Develop NB07 and the independent 2D solver for NB08 together, closing their cross-checks.
6. Run selected finite-height NB08 campaigns after the 2D and extruded controls pass.
7. Assemble the final cross-notebook synthesis, reproducibility instructions, and results index.

Every notebook will include original derivations, clear scope, attractive scientific figures,
executed checks, an HTML reading copy, saved data, parameters, source hashes, and explicit
verified/unverified statements. Static plots will be exported as PNG and SVG; animations
will be added where they explain a physical distinction.

Work stays in the existing dedicated worktree with local commits and explicit staging.
Preserve unrelated worktrees and uncommitted work. The books, extracts, and private reading
notes remain under ignored references/ and are not copied into public artifacts. GitHub
pushing still requires a separate check with the user.

## Public technical anchors

- Jacob, Alekseyev, and Narimanov, *Optical Hyperlens: Far-field imaging beyond the diffraction
  limit* (2006), [original paper](https://arxiv.org/html/physics/0607277v1): angular channels
  and explicit concentric-layer realization.
- [Meep material documentation](https://meep.readthedocs.io/en/latest/Materials/): causal
  dispersive constitutive models, sign conventions, and time-domain stability considerations.
- The three newly added books inform the notation, vector symmetry, selection rules, and
  distinction between geometric phase and band topology. Their formulas will be checked
  independently before implementation; no book example is treated as an existing testbed result.
