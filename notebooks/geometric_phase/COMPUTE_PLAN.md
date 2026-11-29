# A later full-wave study of geometric-phase optical elements

The introductory notebook needs only tiny matrices. A substantial computation should address a
separate physical question: which imperfections preserve a geometric-phase element's intended
phase while degrading its efficiency, and which change both?

The user confirmed on November 29, 2026 that workstation memory stability has been verified, and
authorized exploring FDTD or FEM, with C++ considered for their implementation. The baseline now
includes a C++17 finite-element solver for the exact normal-incidence vector Maxwell reduction of
uniform slabs and stacks, with independent validation. It is not yet a patterned-device solver.
The subsequent study now uses Meep's existing C++ FDTD engine for actual 3D patterned cells.
Notebook 04 and `FDTD_REPRODUCING.md` record the executed comparisons and their unresolved
precision gates. The planned 90-case screening grid remains a separate, unlaunched campaign.

## Models and independent comparisons

1. Establish Jones conventions and observables with rotated retarders. Track converted power,
   unconverted leakage, transmission phase relative to fixed reference planes, and visibility.
   Do not assign a reliable phase to a vanishing amplitude.
2. Reuse the existing four-component Berreman solver in `../omega_d/multilayer.py` for rotated
   uniaxial slabs and short stacks. Compare against analytic homogeneous layers, and include
   interfaces and multiple reflections before considering patterned structures.
3. Use `../fourier_modal/crossed.py` for its supported centered, axis-aligned rectangular
   scalar-permittivity inclusions. It supplies complex scattering matrices and power efficiencies.
   Arbitrarily rotated shapes, tensor-valued patterned materials, and complete q-plates are not
   existing capabilities. A rotated single-cell response does not validate a spatially patterned
   device, where coupling and diffraction matter.
4. Use the new 3D Meep setup for rotated fins, paired cells, and twisted layers. It drives an existing
   C++ vector FDTD engine through Python; no new in-house 3D time-stepper is claimed. A future
   independent patterned-device FEM should use the appropriate curl-conforming vector formulation,
   with validated periodic and outgoing boundaries. The earlier one-dimensional slab FEM remains
   a control for its exact reduction. A scalar two-dimensional calculation does not cover general
   polarization conversion in these devices.

Any C++ path should first pass vacuum propagation, homogeneous-slab Fresnel/Jones comparisons,
polarization conventions, and boundary-treatment checks. For FDTD, independently refine mesh,
time step, observation window, and absorbing boundaries; for FEM, refine mesh/order and absorbing
boundaries and check solver residuals. Compare complex amplitudes, not only power. Include cases
held out from parameter tuning. The exact checks depend on the selected formulation.

## Making useful use of the workstation

The recorded hardware is a Threadripper 3990X (64 cores, 128 hardware threads) and an RTX 3090 with
24 GB of device memory. Recheck live memory availability and competing services before dispatch;
the hardware description is not a resource reservation. Read `~/work/RUNNING.md` again before a run.

The current Berreman and FMM implementations use NumPy CPU linear algebra and have no GPU path.
The original Meep environment is serial CPU code. Independent pinned processes supplied concurrency in
the initial FDTD study; larger concurrent batches had substantially longer per-case elapsed times.
Two finest-grid attempts reached their wall-time limits, and retained-state scheduling pauses
were recorded before retries. Those timings include contention and pauses and are not standalone
solver benchmarks. An independently checked 1D vacuum reference now avoids two redundant 3D empty
simulations per Jones matrix while retaining both fully 3D device runs.
Notebook 05 adds a separate `photonics-meep-mpi` environment, leaving the serial and JAX environments
unchanged. In the stored r40 lamellar benchmark, one, four, and eight MPI ranks took 59.07, 10.04,
and 6.40 seconds inside the driver, respectively; process-launch overhead is recorded separately.
Their complex scattering matrices and Fourier coefficients were identical, and native fluxes
differed by at most 4.28e-15. These measurements initially selected eight ranks for the bounded campaign;
they do not establish scaling on every grid or under concurrent workloads. Each rank is pinned to
one physical core, BLAS/OpenMP threads are limited to one, and the main device runner dispatches
one MPI case at a time. See `results/diffraction_mpi_benchmark/validation.json` and
`DIFFRACTION_REPRODUCING.md` for the actual commands and provenance.

A subsequent resolution-60 grating allocation probe took 393.98 seconds on 32 ranks, compared
with 176.62 seconds in the earlier eight-rank run of the same case. The probe ran on CPUs 32–63
while the original eight-rank resolution-80 grating occupied separate cores. This is a negative
allocation result under concurrent load, not an isolated strong-scaling comparison; the original
resolution-80 timing also includes that contention. Complex matrices, Fourier coefficients, and
raw arrays were identical, with native-flux differences at most 1.38e-14. At that point the original
eight-rank campaign was retained without retirement or a plan change. The completed probe, exact
timings, input hashes, and decision are preserved in
[`results/diffraction_mpi_large/resource_decision.json`](results/diffraction_mpi_large/resource_decision.json)
and its linked comparison records.

The later isolated allocation check used sixteen ranks on CPUs `0,4,8,...,60`, one physical core in
each of the sixteen L3 groups. It took 37.67 seconds on the resolution-60 grating; a fresh isolated
eight-rank confirmation took 164.60 seconds with the same settings. Their raw fields and complex
matrices were identical, with native-flux differences at most 1.38e-14. The
[new decision](results/diffraction_mpi_cache/allocation_decision.json) selects sixteen ranks for
the remaining fifteen cases. This practical result changes rank count, MPI decomposition, and
cache coverage together; it does not identify a unique cause or promise universal scaling.

The original two grating cases remain in `results/diffraction_devices/manifest.json`, whose status
is `continued_after_allocation_probe`. After the current child exited successfully, only the owned
held dispatcher was retired; its before/after manifests and hold/retirement records are preserved.
The fifteen continued physical cases, with unchanged settings and acceptance targets, all completed
successfully according to [the continuation manifest](results/diffraction_devices_continuation/manifest.json),
which ended at 2026-11-29 15:09:54 UTC. Together with the two preserved grating cases, they cover
the original 17 tags exactly. Successful process completion is separate from scientific acceptance;
the additional field-diagnostic plans are outside those 17 cases.
The [execution notes](results/diffraction_execution_notes.json) also preserve an outer-tool caveat:
the completed continuation's tool parent returned 143 when polled, with cause unestablished,
although all fifteen MPI children returned zero and their manifest was complete. That observation
is distinct from the deliberately retired original dispatcher and is not a clean parent-exit claim.
The original resolution-80 grating records 1631.50 seconds inside the driver, including overlap
with the 32-rank probe; its unrecorded wrapper wall time remains `null`. See
`DIFFRACTION_REPRODUCING.md` for the final sixteen-core command and exact two-manifest coverage.

The fin-material homogeneous calibration separates a longitudinal numerical limitation from
the patterned geometry. A slab with epsilon 6.25 and height 0.43 was simulated through its exact
normal-incidence 1D Maxwell reduction, with analytic Fresnel comparison, bandwidth 0.2, and
post-source windows 40/80. The [original bounded receipt](results/diffraction_fin_slab_control/receipt.json)
retains r40/60/80/160 and the r80 padding controls; a separate
[extension receipt](results/diffraction_fin_slab_extension/receipt.json) adds r240. Amplitude errors
at r80/r160 were 0.01026573/0.00291110, both above the 0.002 target. At r240 the amplitude error
0.00128426 and phase error 0.00156912 rad meet the unchanged targets. Window changes were at most
8.41e-12. This is homogeneous calibration evidence, not a patterned-fin convergence result or a
decomposition of the fin's numerical error. No new full 3D slab run was needed or claimed.

At r80, padding 0.40625/0.4125 versus 0.4 changes amplitudes by at most 2.03e-8. Native-coordinate
inspection found that these layouts share exactly the same 49 sampled interior Ex coordinates
and inverse-permittivity values in `z=[-0.3,0.3]`. Their coordinates remain integer multiples of
`1/80`; changing boundary origin or nominal cell-size parity did not change interior grid
registration. Treat these as padding controls, not demonstrated registration controls. The
coordinate inspections performed zero time steps. All homogeneous controls used one pinned core,
CPU 63, with a 2 GiB child address-space cap and a 120-second per-case timeout; prior source and
result files were preserved. The reproduction guide links both sources and fresh-output commands.

The completed [aligned-r60 partition control](results/diffraction_partition_check/equivalence.json)
compares eight MPI ranks with the sixteen-rank main case, including captured fields. Complex
scattering matrices, Fourier coefficients, raw fields, and coordinate/weight arrays are identical;
native flux differs by at most 1.29e-14. This controls the tested rank-count change, not every
possible decomposition. The tiny-translation field plan is a separate diagnostic of the material
discrepancy and preserves the main campaign.

Its first launch failed before initialization because negative scientific notation was serialized
as a separate option token. The [failed manifest](results/diffraction_corner_fields/manifest.json)
and log remain, with no numerical result. The old dispatcher source is preserved at
[`campaigns/snapshots/diffraction_mpi_runner_v1.py`](campaigns/snapshots/diffraction_mpi_runner_v1.py),
matching the runner hash in earlier MPI manifests. The maintained launcher now uses
`--option=value`; four [argument-parsing tests](results/diffraction_launcher_tests.json) passed.
The unchanged physical plan and frozen numerical driver completed the separate retry in
[`results/diffraction_corner_fields_retry/manifest.json`](results/diffraction_corner_fields_retry/manifest.json).
Both MPI children returned zero; scattering conclusions are separate from that process status.

The [independent scattering review](results/diffraction_reference/device_scattering_review.json)
finds that either tiny translation restores the aligned-r60 primitive-period symmetry: forbidden-order
power norm falls from 1.23135e-6 to below 4.89e-31, and normalized raw-field pitch differences are
below 3.83e-15. The maximum phase-corrected complex R/T change is 0.000764966. The zero-order FMM
discrepancy still measures 0.00513050, above the 0.002 target; this targeted diagnostic does not
establish amplitude convergence. The unshifted aligned-r80 reference discrepancy is 0.01093087,
with converted-phase discrepancy 0.01135687 rad. These remaining errors support further independent
discretization checks rather than a blanket claim that symmetry restoration solves the numerical
accuracy problem. The [artifact audit](results/diffraction_artifact_audit.json) and review identity
checks verify stored evidence separately from scientific acceptance.

For a crossed truncation with N Fourier orders, the eigenproblem has dimension 2N; dense storage
and eigensolve costs grow rapidly. The JAX scattering testbed's CPU/MPS settings are not a scheduler
configuration for these routines.

First benchmark representative small, medium, and large cases, recording wall time and peak resident
memory for pinned single-thread and small multithread BLAS configurations. Then compare concurrent
throughput and admit cases by measured memory requirements, with explicit headroom for other users.
Use the GPU only after a supported implementation has an independent correctness and throughput
comparison. C++ by itself does not provide GPU execution.

Spend capacity on independent wavelength, angle, geometry, and fabrication-perturbation cases, with
convergence checks across Fourier orders and different truncation aspect ratios. Energy balance
alone cannot establish convergence. Refine where the phase or conversion changes rapidly; preserve
both failures and successful checkpoints. Report performance and scientific conclusions only from
stored outputs. Full utilization is useful only when it improves verified throughput.

`COMPLEX_GEOMETRY_PLAN.md` turns this strategy into stages for rectangular pillars, rotated fins,
coupled inclusions, and stacked cells, and separates benchmark measurements from proposed runs.
