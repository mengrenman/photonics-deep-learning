# Independent C++ vector slab FEM

`vector_slab_fem.cpp` solves normal-incidence scattering by a laterally uniform, nonmagnetic
anisotropic slab stack. It uses the exact one-dimensional reduction of Maxwell's equations for
the two transverse electric-field components. It is a full-wave slab calculation, not a ray model,
but it is **not** a three-dimensional patterned-device solver or an FDTD implementation.

The tensor has a symmetric transverse block and no transverse-longitudinal coupling. The material
is piecewise constant in the propagation direction. Air occupies both exterior half-spaces.
The accepted tensor need not be passive; for a passive material with the `exp(-i omega t)`
convention, its Hermitian imaginary part must be positive semidefinite. The examples use passive
or lossless tensors. Physical dispersion must be supplied by the caller at each frequency.

## Maxwell equation and variational formulation

For the transverse laboratory field E = (Ex, Ey),

```
E'' + k0^2 eps E = 0,
E'(0) + i k0 E(0) = 2 i k0 a,
E'(L) - i k0 E(L) = 0.
```

Here a is the incident laboratory Jones vector. The two boundary conditions are exact outgoing-wave
conditions for homogeneous air at normal incidence, with a prescribed incoming wave on the left.
There is no absorbing-boundary approximation to refine for this geometry. References are at the
physical slab faces: r = E(0) - a, t = E(L), and a vacuum slab has t = exp(i k0 L) a.

Linear finite elements with consistent mass give each element of width h the diagonal block
`I/h - k0^2 h eps/3` and off-diagonal block `-I/h - k0^2 h eps/6`. The weak boundary terms add
`-i k0 I` to both exterior endpoint blocks, and the load is `-2 i k0 a` at the left endpoint.
Interfaces coincide with mesh nodes; both E and E' are continuous because permeability is constant.

The implementation uses a block-tridiagonal solve, with partial pivoting inside each complex 2×2
solve, for the two incident polarizations simultaneously. It then recomputes the relative residual
against the original assembled system. This residual measures algebraic error, not discretization
error. The block elimination has no inter-block pivoting; a near-singular block causes an explicit
failure, and particularly difficult resonant/gain cases may require a globally pivoted solver.

## Building and calling

A C++17 compiler is the only native dependency. Python's `fem.build_solver()` honors `CXX` or an
explicit compiler argument and otherwise searches for g++, clang++, or c++. For the compiler
installed on this workstation:

```bash
export CXX=/home/mengren/anaconda3/envs/photonics-cpp/bin/x86_64-conda-linux-gnu-g++
```

The build is content-addressed by source, compiler, and flags. Binaries and their manifests live
under ignored `_build/`; old builds are preserved. Compile once before dispatching parallel cases,
and pass the resulting binary to each call. In a notebook in the parent topic folder:

```python
import numpy as np
import fem

binary, build = fem.build_solver()
layers = [fem.Layer(np.diag([2.89, 1.69]), thickness=0.53, elements=256)]
result = fem.run_fem(layers, wavelength=1.0, binary=binary)
J_R, J_T = result["r"], result["t"]
```

The mesh in each layer uses `z/d = x + grading*(x*x-x)`, with `x=j/elements` and grading restricted
to [-0.8, 0.8]. Zero gives uniform spacing. Nonzero grading supplies another conforming mesh family;
it does not change layer thicknesses or interface locations. The implementation caps the total
element count at 200,000 to reject accidental oversized requests.

The executable's standard-input protocol is whitespace-delimited: wavelength, number of layers,
then for each layer thickness, element count, grading, and four row-major epsilon entries as
real/imaginary pairs. Output is JSON; complex matrices are arrays of `[real, imaginary]` pairs.
The Python wrapper reconstructs complex128 matrices and attaches build provenance.

## Verification

`tests/test_geometric_phase_fem.py` compares complex reflection and transmission against analytic
vacuum/isotropic slab results, analytic rotated anisotropic slabs, and the existing Berreman solver
for a two-layer stack whose transverse tensors do not commute. Uniform and graded mesh families
are refined separately. Lossless flux balance and passive absorption are additional checks; flux
balance alone can hold on a coarse mesh and is not used as evidence of spatial convergence.

Tests that need a compiler are explicitly skipped if none can be found. Set CXX to the installed
compiler to require the numerical validation. No GPU execution is implemented.

The recorded workstation validation completed with all 17 tests passing and no skips.
`validation.json` stores the compiler/source provenance and the complex-amplitude error and
assembled-system residual at every refinement level for eight uniform/graded reference cases.
Those data concern the specified geometries and do not establish accuracy for arbitrary resonances.
