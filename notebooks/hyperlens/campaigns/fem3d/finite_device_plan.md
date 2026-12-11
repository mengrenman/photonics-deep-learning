# Staged finite-height device campaign

This is a finite execution plan, not a claim that any finite device has passed
the accuracy gates. The vacuum dyadic and periodic-extrusion controls must pass
before the first device solve. The recorded target remains `1e-3` for primary
complex fields and integrated powers. A completed solve is evidence, not an
automatic acceptance decision.

## Fixed physical experiment

- Length unit: `L0 = 0.365 micrometers`; frequency `1`, so `k0 = 2 pi`.
- Four concentric layers between `a = 0.6` and `b = 1.4`, silver first, using the
  same published causal constituent models as the independently checked slab.
- Heights: `1`, `2`, and `3`.
- Geometries: circular, and `r_j(phi) = R_j + 0.02 cos(2 phi)` at all five radial
  interfaces. The shared spline interfaces preserve the four material layers.
- The bounded Gaussian magnetic current is fixed in every case: `Mz`, centered
  at `(0.45, 0, 0)`, transverse standard deviation `0.025`, axial standard
  deviation `0.08`, support half-widths `(0.1, 0.1, 0.32)`, peak amplitude `1`.
  The exact current integral is recorded by the driver. Neither geometry nor
  height renormalizes the source.
- Powers are total finite-device powers in `Z0 H_star^2 L0^2`. The source work is
  measured separately in each environment. A longer device containing this
  fixed localized emitter does not become a uniform infinite line source.

## Stage 1: actual device accuracy and cost

Start with the height-1 circular device at adjacent finite-element orders 6 and
7, retaining the same mesh, geometry order 5, source resolution, PML, and source.
Use independent immutable result stems. Compare the complex vector electric and
magnetic fields on the common equatorial circle and exterior sphere, source
work, radiation, and material absorption. Record both the separate electric and
magnetic norm errors and the errors in every reported integrated power.

Every solve also computes doubled closed-surface quadrature, a second enclosing
vacuum cylinder, and source/loss volume integrals at two integration orders.
The power budget must close independently. Phase is never removed by a fitted
complex rescaling. No comparison of intensities alone can substitute for the
complex-field gate.

If the adjacent-order comparison fails, the campaign stops before expansion.
The saved discrepancy and measured memory determine one bounded next refinement;
the order or tolerance is not silently changed. The height-1 device can be
harder than the smooth vacuum control because its material end faces introduce
edges.

## Stage 2: independent numerical controls

After Stage 1, use the accepted height-1 circular case for separately varied
curved-geometry order, mesh size, and PML placement/thickness controls. Run a
mesh-only resource guard before each larger factorization. Keep the physical
source fixed. Also refine the mesh inside the actual material-device source
region independently, initially from `source_h = 0.045` to `0.035`. Source width,
support, location, amplitude, and integral are unchanged. A source integral or
volume-quadrature check does not replace this source-region discretization
control. Test the perturbed geometry with 128 versus 256 spline knots,
including a field comparison; the already recorded radial-shape and material-
volume tests are geometry checks, not replacements for field convergence.

The same internal surface and volume controls are retained for every finite
device. At least one height-3 case receives independent mesh/PML controls so
the height-1 numerical environment is not assumed to validate the larger domain.
Any changes to the accepted numerical settings create a new, explicit manifest
revision; prior attempts remain unchanged.

## Stage 3: six finite devices

The frozen physical family is:

| Identifier | Height | Radial geometry |
| --- | ---: | --- |
| h1_circular | 1 | Circular |
| h1_n2 | 1 | N=2, amplitude 0.02 |
| h2_circular | 2 | Circular |
| h2_n2 | 2 | N=2, amplitude 0.02 |
| h3_circular | 3 | Circular |
| h3_n2 | 3 | N=2, amplitude 0.02 |

Each has an adjacent-order field/power comparison. Stage-1 height-1 results are
reused if their immutable settings equal the accepted settings. The other five
are not launched merely because the vacuum or periodic gate passes. Height-2
and height-3 memory allocations require the measured height-1 factorization
cost and a fresh shared-workstation headroom check.

## Measured mesh sizes before factorization

At order 7, geometry order 5, maximum mesh size `0.65`, layer mesh size `0.3`,
source mesh size `0.045`, and 128 spline knots:

| Device | Total degrees of freedom | Coupled free degrees of freedom |
| --- | ---: | ---: |
| h1_circular | 701936 | 317784 |
| h1_n2 | 687856 | 311504 |
| h2_circular | 779464 | 353664 |
| h2_n2 | 764816 | 346816 |
| h3_circular | 1061888 | 483672 |
| h3_n2 | 1066200 | 485400 |

These are stored mesh-only outputs; they do not predict factorization memory
with sufficient certainty to authorize an automatic larger run. The order-4
backend comparison found no speed improvement from four-thread UMFPACK or the
available Pardiso adapter. The validated single-BLAS-thread UMFPACK backend
therefore remains the default. Pardiso is a possible separately checked memory
fallback, not an assumed acceleration.

## Execution and evidence rules

- Freeze the exact driver and material source files before dispatch; record their
  hashes at process start. Never include private references in a snapshot.
- Use explicit per-attempt case specifications, output stems, resource ceilings,
  CPU affinity, and start/finish/failure receipts. Never overwrite an earlier
  result or restart a failed factorization automatically.
- A resume may skip an already completed case only after checking its recorded
  specification, source hashes, and complete output pair. A partial or failed
  case requires a new attempt stem and an explicit reason.
- Stop the current finite batch on an unexpected failure or failed acceptance
  gate. Preserve completed outputs. Do not terminate another project's jobs.
- The user currently limits all of our combined work to 64 threads. Actual
  allocations may be much smaller because direct-solver memory is the limiting
  resource. Read the shared running-jobs record and current available memory
  before each larger launch.
- Preserve complex field slices, exterior probes, and closed-surface fields for
  independent near-to-far measurements and plots. Finite-radius sphere probes
  are not called a far field. Cylinder end-face power is a diagnostic on the
  stated collection surface, not an intrinsic far-field angular partition.
