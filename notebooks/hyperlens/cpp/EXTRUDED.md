# Periodic three-dimensional Maxwell control

`../fem3d_extruded.py` uses NGSolve's C++ HCurl assembly and sparse direct solver.
It retains all three magnetic-field components and gradient basis functions on a
three-dimensional tetrahedral mesh. A zero-Bloch-phase periodic cell, an axially
uniform source, and concentric isotropic layers supply an independent invariant
limit for the two-dimensional calculation. This is not a finite-height device.

The physical comparison keeps a=0.6, b=1.4, four silver/alumina layers, and the
shared causal constituent values at frequency one. The magnetic current is a
Gaussian in x and y, centered at x=0.45, with sigma=0.025 and a square support of
half-width of 0.1. It is constant in z. No amplitude is fitted to a measured field.

For exp(-i omega t), the magnetic equation is

    curl(eps^-1 curl H) - k^2 H = i k M,
    E/Z0 = i curl H/(k eps).

The independently integrated source spectrum is

    S_m = -k/4 integral M_z(x,y) J_|m|(k rho) exp(-i m phi) dx dy.

These coefficients multiply the unnormalized outgoing core Hankel functions in
the radial and C++ two-dimensional solvers. The factor -k/4 follows from multiplying
the scalar two-dimensional Green function (i/4)H0 by i k. Power is divided by the
period height; the source work is -Re integral(M dot H*)/2. The y mirror is an
exact symmetry of this source, with H parity (+,-,+) and E parity (-,+,-).

The preferred PML uses an explicit transformation-optics constitutive tensor.
For s_r=1+i alpha and s_phi=1+i alpha(1-R_pml/r), its relative tensor in the
cylindrical basis is diag(s_phi/s_r,s_r/s_phi,s_r*s_phi), for both epsilon and mu.
The physical epsilon multiplies that tensor. The coordinate in z is unchanged.
The alternative native Compound mapped-PML route produced a persistent large
vacuum discrepancy in this implementation; those results remain excluded from
acceptance. This is a scoped diagnostic, not a claim that every NGSolve PML fails.

Periodic faces are paired individually after material assembly. OCC selectors
require a margin larger than their geometric comparison tolerance; a too-small
margin selected no cap faces in an early rejected attempt. Actual mesh node
identifications must exist before assembly. A CSG fallback exceeded the degree
cap and also had a separate meshing crash; neither attempt supplied field evidence.

The production source snapshot and its helper dependencies are under
`../campaigns/fem3d_extruded/source_snapshots/`, keyed by the recorded driver hash.
To replay a case, use the isolated `~/.venvs/photonics-fem3d/bin/python`, the
snapshot driver, the corresponding case JSON, and a new output stem. Preserve
previous receipts. The CLI records an address-space ceiling and refuses an
existing result. Read the shared running log and use the recorded CPU/thread
allocation before launching a new case.

`audit_extruded.py` compares stored full-surface complex fields, source/output/
absorption powers, axial invariance, numerical controls, source quadrature and
angular cutoff, and a separately assembled C++ two-dimensional reference.
`../results/fem3d_extruded/acceptance.json` is the final acceptance record. Raw case
receipts deliberately retain their provisional status; acceptance is assigned
only by the independent audit. Failed and superseded controls remain visible.
