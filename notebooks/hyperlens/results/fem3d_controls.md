# Three-dimensional controls and their scope

The declared primary full-wave target is 1e-3. Passing an energy balance alone
does not certify field accuracy. Finite-radius fields, far-field amplitudes,
individual powers, and measurement refinements remain separate observables.

## Independent reference checks

| Evidence | What it checks |
| --- | --- |
| [Vector reference](fem3d_reference_validation.json) | Maxwell identities, physical mirror parity, and the small-source dipole limit. |
| [Green/surface power](fem3d_green_validation.json) | Independent bounded-source fields integrated over a complete cylinder versus the known radiation. |
| [Condensation](fem3d_condensation_validation.json) | Full and statically condensed linear systems give the same physical solution. |
| [Vacuum acceptance](fem3d_vacuum_acceptance.json) | Exact-reference vector fields, source work, radiation, energy, and numerical integration at the saved p7 settings. |
| [Vacuum radiation](fem3d_vacuum_p7_curve5_radiation.json) | Complex outgoing amplitude, sphere/cone integration, doubled surface sampling, and a second enclosing surface. |
| [Periodic extrusion](fem3d_extruded/REPORT.md) | Independently recover the layered radial and C++ 2D solutions with a uniform periodic source and actual vector 3D elements. |
| [Solution storage](fem3d_solution_archive.md) | Reload the curved mesh and full complex coefficients; this is a serialization test, not another Maxwell solution. |

The p7 vacuum case has maximum sampled vector-field error
`9.163760591166292e-4`, source-work relative error `8.582002875046069e-5`, and
radiation relative error `9.430124292242326e-5`. Its energy residual is
`8.481942092483715e-6`. All 15 gates in its acceptance receipt pass. The primary
circle and sphere use an unweighted Euclidean norm over all sampled vector
components; they are diagnostic sets, not complete angular integrations.

For radiation, the norm is the physical solid-angle-weighted vector L2 norm.
The vacuum p7 amplitude error is `1.339677135e-4` (rounded from its receipt).
Changing the enclosing surface changes that amplitude by `2.45751607e-4`.
The collection measurement sums both polarizations within the 60-degree cone
about +x. It is a power measurement, not the two-dimensional image operator of
Notebook 06. Its sphere and cone quadrature are refined separately.

The vacuum ladder is not a pure element-order experiment: geometry and
integration orders also change at p6, and surface sampling increases. Separate
controls isolate source-region refinement, geometry, volume integration, and
measurement surfaces. The p6/p7 difference on one sampled exterior vector set
can exceed 1e-3 even when the p7 error against the exact reference is below 1e-3.
An observed refinement difference is an estimate, not an exact error bound.

## Finite material devices

The [staged plan](../campaigns/fem3d/finite_device_plan.md) fixes a circular and
an N=2 corrugated four-layer device at heights 1, 2, and 3. Every device contains the
same finite Gaussian magnetic source. Increasing device height does not turn
that emitter into an infinite line; the separately matched periodic control
establishes the two-dimensional comparison.

The first height-1 circular p6 result is preserved as
`fem3d_device_h1_circular_p6_attempt1`. It is **not accepted**: although its
energy residual is `1.022957783710671e-4`, doubled surface sampling changes the
complex far field by `1.7704353003160905e-3`, and the second enclosing surface
changes it by `4.769211794928092e-3`. The finer calculation and independent
device controls must resolve those discrepancies before physical height trends
are interpreted. Pilot figures are explicitly labeled as unvalidated.

The completed p7 calculation does not resolve the device gate. The
[adjacent-order comparison](fem3d_device_h1_circular_p6_p7_attempt1_refinement.json)
records a largest sampled vector difference of `2.91471849502626e-2`, complex
far-field difference of `2.4789142195707388e-2`, and closed-surface power
difference of `1.8843024223303036e-2`. Its stable absorption and small energy
residual do not substitute for those failed observables. The same far-field
discrepancy persists on independently sampled surfaces.

The [fixed-coefficient composite audit](fem3d_p6_surface_audit_attempt1/summary.json)
separately resolves the measurement-integration issue. Axial, radial, angular,
joint, and shifted-node refinements pass the target; both cylinders receive
their own quadrature controls. Moving between them still changes the complex
radiation by `3.7404076653788504e-3`. Thus the remaining device discrepancy
cannot be attributed solely to the original sparse surface sampling.
The [spatial diagnostic](fem3d_stage1_spatial_diagnostic.json) localizes much of
the sampled difference near the material ends, with an explicit outlier check.
This motivates an end-region mesh control without claiming an exact error bound.

The final acceptance must include near-field vector differences, individual
source/radiation/absorption powers, complex far-field amplitude, cone power,
collection efficiency, and their independent controls. Missing observables do
not pass by omission. End-face/side-face power is tied to a specified enclosing
cylinder; it is not an intrinsic far-field directional split.

## Replay and resources

Use the isolated NGSolve environment recorded in the campaign manifests. Every
attempt preserves its exact source snapshot, physical specification, explicit
CPU allocation, memory ceiling, and start/finish/failure receipts. Existing
results are never silently replaced. At present the user's combined CPU ceiling
is 64 threads; measured memory and shared-workstation headroom usually constrain
the direct solver before that CPU ceiling.

The [solver benchmark](fem3d_performance/README.md) established no speedup from
the tested four-thread alternatives. It measured lower memory with the already
installed Pardiso backend; that is a possible separately verified fallback,
not an assumption of universal acceleration. The reference and production
calculations currently retain the checked UMFPACK route.
