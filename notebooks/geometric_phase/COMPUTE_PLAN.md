# A later full-wave study of geometric-phase optical elements

The introductory notebook needs only tiny matrices. A substantial computation should address a
separate physical question: which imperfections preserve a geometric-phase element's intended
phase while degrading its efficiency, and which change both?

The user confirmed on November 29, 2026 that workstation memory stability has been verified, and
authorized exploring FDTD or FEM, with C++ considered for their implementation. The baseline now
includes a C++17 finite-element solver for the exact normal-incidence vector Maxwell reduction of
uniform slabs and stacks, with independent validation. It is not yet a patterned-device solver.
No large campaign has been launched merely to keep the workstation busy.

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
4. Extend the independent C++ work once the first patterned geometry is specified.
   FDTD is attractive for broadband response from a pulse; FEM is attractive for curved boundaries
   and frequency-domain anisotropic problems. Select one on the basis of the required geometry,
   constitutive model, validation references, and a measured representative workload. Implementing
   both at once is not required. The current slab FEM is an independently validated starting point,
   not a substitute for a vector solver in the patterned geometry. A 2-D scalar implementation
   cannot validate general polarization conversion: that comparison needs the appropriate vector
   formulation.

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
