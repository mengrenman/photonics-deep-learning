# Independent two-dimensional annular Maxwell FEM

`annular_fem.cpp` assembles and solves the z-invariant H_z Maxwell problem using
conforming Q1 or Q2 finite elements on an analytically curved quadrilateral mesh.
It is a two-dimensional spatial discretization: it does not solve the device by
separating radial channels. Its circular vacuum boundary operators use exact
special-function symbols with an explicitly truncated Fourier-Galerkin expansion.
Material interfaces can be concentric or weakly corrugated.

The C++17 implementation uses Eigen SparseLU with global sparse pivoting. The
Python wrapper `../fem.py` prepares vacuum boundary symbols, invokes the executable,
evaluates fields, and records build provenance. Both assembly and factorization
are implemented in C++; no radial ODE solution enters either operation.

## Maxwell equation and weak form

Use exp(-i omega t), relative permeability one, lengths in L0, magnetic amplitude
H_ref, and electric amplitude Z0 H_ref. For a cylindrical tensor with components
eps_r and eps_phi, the scalar equation is

```
div(A grad h) + k0^2 h = 0,
A = (1/eps_phi) e_r e_r + (1/eps_r) e_phi e_phi.
```

The exchange of the radial/tangential permittivities in A follows from eliminating
the electric field; A is not simply the inverse permittivity tensor. The electric
components are

```
e_r   =  i (partial_phi h)/(k0 eps_r r),
e_phi = -i (partial_r h)/(k0 eps_phi).
```

The volume sesquilinear form is

```
integral [(partial_r v*) (partial_r h)/eps_phi
        + (partial_phi v*) (partial_phi h)/(eps_r r^2)
        - k0^2 v* h] r dr dphi.
```

There is one scalar field degree of freedom at each conforming node. Continuity
of h is strong. Continuity of the normal A-grad-h flux, equivalently tangential
electric field, follows weakly. Its pointwise one-sided derivative jump is a
separate mesh-convergence measurement and is not exactly zero on a finite mesh.

For anisotropic regions, the tensor remains aligned with e_r and e_phi even when
an interface is corrugated. The isotropic-layer case has no such axis convention.
The interface family is

```
r_j(phi) = R_j + delta_j cos[N(phi-alpha)].
```

The displacements delta_j have length units, not fractional-radius units. Their
differences must be smaller than adjacent mean-radius gaps. Vacuum buffers join
the device to circular inner and outer computational boundaries. The analytic
coordinate map interpolates adjacent interface functions in the radial element
coordinate and uses the exact sine/cosine angular dependence. It introduces no
polygonal staircasing approximation. Quadrature and angular/radial approximation
errors still require refinement.

## Sources and circular exterior conditions

All sources lie inside the excluded vacuum circle r0. In the source-free core,

```
h_m(r) = S_m H_|m|^(1)(k0 r) + B_m J_|m|(k0 r).
```

The input S_m has the same meaning as in the radial notebooks. Define

```
T_J,m = k0 J'_m(k0 r0)/J_m(k0 r0),
g_m   = S_m [k0 H'_m(k0 r0) - T_J,m H_m(k0 r0)].
```

At the inner circle, partial_r h = T_J h + g. At the outer vacuum circle R,
partial_r h = T_H h, where T_H,m = k0 H'_m(k0 R)/H_m(k0 R).
The domain's inner outward normal points toward decreasing r, giving

```
matrix = volume + integral_inner(v* T_J h) - integral_outer(v* T_H h),
load   = -integral_inner(v* g).
```

The regular DtN map has poles at zeros of J_m(k0 r0). These are coordinate-map
singularities of this elimination, not device resonances. The wrapper rejects
severely ill-conditioned symbols; move r0 and verify invariance. Source support
must remain inside r0. High-order regular symbols use continued fractions;
outgoing symbols use a rescaled recurrence and their positive imaginary part
uses the Wronskian. Their tested scope is recorded by the tests.

Boundary Fourier coefficients are integrated from the finite-element trace, not
obtained by collocation. A finite `dtn_cutoff` retains |m| <= cutoff. The symbols
are exact for those channels; the entire boundary operator is still truncated.
Refine cutoff and boundary quadrature separately. The defaults are not a proof
of convergence for an arbitrary incident spectrum.

`result.outer_coefficients[m, rhs]` means the field trace h_m(R). It is not the
coefficient multiplying an unnormalized Hankel function and is not h_m(b) at
the device's outer mean radius. Exterior fields use H_m(k0 r)/H_m(k0 R).

## Power measurements

Powers are per unit axial length in Z0 H_ref^2 L0. With inner trace a_m and outer
trace c_m,

```
P_source = (pi r0/k0) Im sum_m conj(a_m) g_m,
P_out    = (pi R /k0) sum_m Im(T_H,m) |c_m|^2,
P_abs,j  = (k0/2) integral_region_j
           [Im(eps_r)|e_r|^2 + Im(eps_phi)|e_phi|^2] dA.
```

The inner formula uses real T_J for real-frequency vacuum. It includes source
backaction and interference; it is not fixed by S_m alone. Positive loss is
integrated from the actual FE derivatives, region by region. The reported budget
does not define absorption by subtracting two powers.

The Galerkin system has a discrete energy identity. Consequently, excellent
power closure can coexist with substantial mesh error in fields and transfer.
Independent complex-field comparisons and refinements supply the accuracy
evidence; an algebraic residual or a power budget alone does not.

## Build and use

Dependencies: C++17, Eigen 3 headers, and the existing Python NumPy/SciPy environment.
The workstation uses the compiler in the `photonics-cpp` Conda environment, with
Eigen 3.4.0 installed from conda-forge. The wrapper also accepts `CXX` and
`EIGEN_INCLUDE_DIR` overrides. Content-addressed binaries and compiler manifests
remain under ignored `../_build/cpp_fem/`; previous builds are preserved.

```python
from fem import Region, build_solver, solve_fem
binary, provenance = build_solver()
solution = solve_fem(
    interfaces=[0.6, 1.4],
    regions=[Region(2.4 + 0.15j, elements=32)],
    source_orders=[0, 3],
    source_coefficients=[[1, 0], [0, 1]],
    inner_radius=0.5, outer_radius=1.6,
    angular_elements=72, order=2, binary=binary,
)
```

Each column is a separate source experiment solved with one shared factorization.
`fields(r, phi, rhs=0)` broadcasts polar coordinates and returns h, e_r, e_phi.
Within the mesh these are local FE values and derivatives. Beyond the outer
circle they are exact outgoing reconstructions of the computed boundary trace.
Use `side='inner'` or `side='outer'` for one-sided interface/element derivatives.

No evaluation inside the excluded source circle is implemented. No nonlinear,
magnetic, gain, axial propagation, finite-height, or time-domain problem is solved.
Constitutive values are monochromatic; the shared causal model supplies them for
physical comparisons. The finite-height FDTD work is a separate validation stage.

## Validation record

`tests/test_hyperlens_fem.py` tests vacuum Bessel identities, Q1/Q2 refinement,
signed orders and exterior vector fields, displaced Green-function derivatives
with two inner circles, a direct homogeneous-shell Bessel matching system,
anisotropic radial references, the shared physical multilayer, independent
quadrature/DtN changes, artificial layer subdivision, corrugation selection rules,
deformation reversal, and one-sided curved-interface electric traces.

The initial test report is preserved separately: two derivative tests needed
finer meshes; their tolerances were retained and the refined checks passed.
The final report and the finite reference/corrugation campaign are recorded in
`../results/nb08_fem_validation.xml` and `../results/nb08_fem_part_a/`.
Only cases with saved passing gates are validated; these tests do not establish
arbitrary angular order, layer count, resonance, or thin-film accuracy.
