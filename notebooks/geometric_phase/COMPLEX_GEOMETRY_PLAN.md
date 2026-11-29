# From wave plates to interacting geometric-phase cells

The next substantial calculation should ask: **when does rotating a patterned optical element
inside a fixed array preserve the converted-channel phase, and when do coupling and diffraction
change it?** This differs from rigidly rotating the entire uniform slab. The slab's exact
rotation law does not automatically apply when the lattice and neighboring elements remain fixed.

The user has confirmed memory stability and authorized exploring C++ FDTD or FEM. This staged plan
has since been followed by the initial 3D Meep study in notebook 04: a rotated fin, a periodic pair,
and twisted layers, with stored fields and separate convergence controls. Several precision gates
remain unmet, so this is not a converged patterned-device claim. The proposed 90-case screening
grid in `campaigns/patterned_cells_plan.json` remains unlaunched. Reproduction instructions and
the actual bounded run records are linked from `FDTD_REPRODUCING.md`.

Notebook 05 now covers a four-fin forward orientation ramp, its reverse, and an aligned control,
with five open exterior orders. It implements complex diffraction measurements, validates them
against a separate lamellar FMM calculation, and compares the full-wave devices with a local
wave-plate model. Its mesh and boundary limits remain explicit. The aligned control also exposes
a sampled material-grid periodicity issue that changes under tiny translations; removing that
leakage does not resolve the larger cross-method discrepancy. See `DIFFRACTION_REPRODUCING.md`
and `results/polarization_beam_splitter_checks.json` for the completed runs and their limits.

## What exists, and what needs implementation

`../fourier_modal/crossed.py` supports a centered, axis-aligned rectangular inclusion with scalar
permittivity in a rectangular periodic cell. The patterned layer is uniform through its depth.
The cover and substrate must be lossless dielectrics; the inclusion and background may absorb.
It returns the complex scattering matrix as well as order-resolved power. Its Li factorization
uses discontinuity normals parallel to x and y. Arbitrarily rotated fins, offset or multiple
inclusions, tensor-valued patterns, and arbitrary three-dimensional profiles are not supported.

Its lower-level layer modes and `fmm.block_S` can assemble several supported layers. That permits
a stack of aligned patterned layers after adding and checking an assembly wrapper. It does not
by itself supply the geometry and Fourier-factorization treatment for a twisted layer.

The C++ slab FEM implementation in this topic is a useful independent Maxwell control. It is
one-dimensional in its spatial dependence and does not yet model a patterned periodic cell.

## Stage A: supported rectangular pillars

Begin with a lossless dielectric rectangle in a square vacuum cell at normal incidence. Use a
fixed physical period and a small wavelength band whose exterior has only the zero propagating
order. Vary rectangle aspect ratio and height to obtain structural birefringence. Extract both
complex eigenchannel transmissions and ask whether a useful retardance is accompanied by useful
transmission, rather than choosing a design from phase difference alone.

The initial screening grid is **90 physical cases**: three x widths, two y widths, three heights,
and five wavelengths, all in the manifest. These are proposed inputs, not verified operating
points. Use cheap truncations to screen and larger orders only for representative cases and
promising candidates. Retain failures and rejected candidates. Constant material permittivity
across this band is a controlled model assumption, not measured material data.

Controls precede interpretation: a homogeneous slab, a square inclusion with the appropriate
symmetry, and a lamellar limit checked against the existing exact scalar modal method. Follow
complex amplitudes across square and rectangular truncations, independently refining x and y.
Lossless energy balance is necessary but cannot establish Fourier convergence.

## Stage B: rotated fins inside a fixed lattice

Extend geometry to a rotated rectangle, and later a rounded rectangle, while holding the lattice,
illumination, substrate, and reference planes fixed. Translating or rotating an inclusion changes
its Fourier coefficients, but coefficients alone are not a validation of the factorization rule:
the existing axis-aligned Li construction must not simply be reused for oblique boundaries.

Compare the measured converted amplitude with the uniform-element prediction
`t_cross(theta) / t_cross(0) = exp(2 i sigma theta)` where both amplitudes are observable. Sweep
orientation over one physical period of the fin axis. Repeat at several gaps to neighboring cells
and at several wavelengths. Distinguish a common orientation-independent phase offset from a
failure of the orientation law. At transmission zeros report power and undefined or unstable
phase, rather than forcing a phase-error statistic.

This is the first stage requiring an independently validated arbitrary-geometry solver or a
substantial FMM extension. A rotated Jones matrix supplied as input is not a full-wave test of
the rotated cell.

## Stage C: coupled pairs and supercells

Place two fins in a periodic supercell. Vary their separation and relative orientation, using
isolated or widely separated controls and reciprocal illumination checks. Compare full-wave
response with the prediction obtained from independent local Jones elements. The discrepancy
tests near-field coupling, collective resonances, and additional diffraction channels. Enlarging
the supercell can open orders even when the original cell was subwavelength; record every
propagating channel and avoid reporting zero-order power as total transmission.

## Stage D: twisted two-layer cells

Stack patterned layers with controlled spacer thickness, lateral shift, and relative angle.
Use the large-separation limit and an aligned-stack calculation as controls. Compare an independent
element model, a scattering-matrix composition including propagation, and a full-field solver
with the same periodic geometry. This separates repeated reflections from effects omitted by a
local transmission-only model. Identify whether the phase response is controlled primarily by
individual-element orientation or by the coupled stack.

## Independent C++ solver for the complex geometry

The first rotated-fin comparison now uses Meep's existing C++ FDTD engine, through Python.
For an independent patterned-device check, evaluate a **three-dimensional vector frequency-domain
FEM** implementation using curl-conforming edge elements, periodic side conditions, and validated
outgoing boundaries or Floquet ports. This is a useful candidate because the question concerns
complex amplitudes at selected frequencies and rotated or rounded boundaries. A mature C++ mesh
and sparse-solver library may be preferable to implementing those components from scratch; select
it after confirming licensing, supported elements, and actual benchmark behavior.

The current **FDTD** path can also support later broadband studies. Its vector Yee formulation,
stable time stepping, and absorbing boundaries still require problem-specific convergence of
mesh, source bandwidth, and observation window.
High-Q resonances can require long time records. Geometry staircasing or subpixel averaging must
be tested for rotated fins. C++ alone does not imply GPU support; CUDA or another supported backend
would be a separate implementation and validation decision.

An independent FEM implementation should begin with a small benchmark comparison. Validate against
the slab and lamellar controls, then against converged FMM for supported rectangular cells, before
interpreting rotated-cell results. The current FDTD study's unmet precision gates remain explicit;
adding another solver does not resolve them by itself.

## Observables, normalization, and convergence gates

- Extract the zero-order laboratory electric-field Jones matrix from the complex scattering
  response with fixed reference planes. In `crossed.py`, the exterior amplitudes are already
  Cartesian tangential electric components. At normal incidence the zero-order indices are
  `[N//2, N + N//2]` for `N = (2 Mx + 1)(2 My + 1)` orders.
- For equal vacuum exterior media, circular-channel powers are squared amplitudes. With unequal
  lossless exterior indices at normal incidence, the transmitted Jones matrix acquires the
  factor `sqrt(n_out/n_in)` for power normalization. At oblique incidence or for multiple orders,
  use the actual modal flux metric; do not transplant the normal-incidence scalar factor.
- Record converted and unconverted transmission, reflection into each propagating order,
  absorption where applicable, and phase only above a stated amplitude threshold. Compare
  complex amplitudes before comparing wrapped phases.
- The manifest's initial acceptance targets are proposed tolerances, not observed accuracy.
  Require agreement across more than one truncation family and independent numerical methods
  for the main conclusions. Adjusting targets after inspecting a desired result requires a
  documented reason and a fresh held-out check.
- Reserve cell shapes, angles, and wavelengths not used to tune the method. Symmetry and
  reciprocity are useful diagnostics but do not replace convergence.

## Measured resource probe and scheduling

`campaigns/benchmark_crossed_small.py` executed five tiny supported cases, each in a fresh process,
with one BLAS thread and affinity restricted to cores 0,4,8,12. The stored source of the following
numbers is `results/crossed_small_benchmark.json`. Peak RSS includes the Python process and its
imports, not only matrix storage.

| Mx, My | Fourier orders N | Eigenproblem dimension | Solve wall time (s) | Peak process RSS (MiB) |
|---|---:|---:|---:|---:|
| 2, 2 | 25 | 50 | 0.0062 | 34.5 |
| 3, 3 | 49 | 98 | 0.0293 | 40.9 |
| 4, 4 | 81 | 162 | 0.0860 | 54.5 |
| 4, 2 | 45 | 90 | 0.0234 | 39.2 |
| 2, 4 | 45 | 90 | 0.0239 | 39.3 |

The snapshot before the probe recorded 176,143,052,800 available bytes and a one-minute load
average of 1.388671875. That is a historical snapshot, not a reservation. The latest shared-work
log said the earlier trading campaign had completed; recheck the live system and
`~/work/RUNNING.md` before dispatch.

These small cases demonstrate that a bounded pilot is inexpensive. They do **not** determine
runtime or memory for the converged high-order problem, the best BLAS thread count, a safe number
of concurrent large solves, or GPU speedup. Dense FMM eigensolves scale roughly cubically in the
matrix dimension, with many simultaneously live quadratic arrays; extrapolation from these tiny
cases is not a production scheduler.

Next measure representative larger validated cases with one, two, and four BLAS threads, then
measure independent-case throughput under bounded concurrent pools. Record peak memory and
reserve host headroom before increasing the pool. Pin CPU groups explicitly. Use all available
capacity only when it increases verified throughput without starving another user's processes.
Spend that capacity on distinct geometry cases and convergence/independent-solver checks, not on
duplicated unconverged samples. No campaign-duration estimate or full-load launch is justified by
the current microbenchmark alone.
