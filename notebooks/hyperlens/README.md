# Evanescent fields, curvature, and hyperlens imaging

This series begins with a concrete question: does an evanescent field require a flat surface?
The first notebook follows exact fields and their energy flow, then relates their behavior to
the propagation quantities preserved by the geometry. The second develops angular momentum
from rotations and follows angular information through an exact vacuum propagation problem.
Later notebooks will use that foundation
to study angular momentum and compare hyperlens effective media with explicit concentric layers.

| # | Notebook | Question | Method | Run time |
|---|---|---|---|---|
| 01 | `01_evanescence_and_curvature` | When does a field near a curved boundary remain evanescent, and when does it radiate? | Exact planar and cylindrical Maxwell fields, a matched vector TE01 fiber mode, two flat-limit sequences, Wronskian power, and WKB leakage | Lightweight analytical evaluation; executed timing is saved in notebook metadata |
| 02 | `02_angular_momentum_and_information` | Why is the cylindrical index an angular-momentum label, and how does angular information propagate outward? | SO(2), vector rotations, Maxwell stress, two-feature boundary propagation, separate sampling/cutoff controls, and independent Green-function references | Analytical evaluation with nine figures and a rotation animation; executed timing is saved in notebook metadata |

## Reading Notebook 01

Start with [the reading copy](01_evanescence_and_curvature.html) or
[the executed notebook with code](01_evanescence_and_curvature.ipynb). Their derivations, numerical
checks, and figures are embedded. The companion `evanescent.py` supplies the analytical functions
used by the code cells. No reference PDFs, private notes, external data, or network access are
required to run the calculation.

The three examples deliberately distinguish different boundary-value problems:

- A prescribed planar exterior wave decays exponentially and carries no normal power.
- A prescribed outgoing cylindrical harmonic decays rapidly near the surface but carries
  positive outward power through every circle. It is not a computed material-cylinder resonance.
- A fully matched TE01 mode of a straight dielectric fiber has a curved boundary, a decaying
  exterior, axial power transport, and zero radial power. TE01 is the first TE branch; HE11
  is the fundamental fiber mode.

The notebook then takes the flat limit at fixed surface wave number, using even and odd angular
orders. It compares complex fields on a fixed observation interval and tracks the receding
turning region. The leakage calculation uses a Bessel Wronskian; direct floating-point
subtraction cannot reliably measure exponentially small radial currents at high angular order.

Figures are exported as PNG and SVG under `figures/`. Sampled profiles and a machine-readable
execution summary are under `results/`. These are calculated fields, not illustrations drawn
to resemble a simulation. This notebook does not establish a resonator quality factor,
hyperlens accuracy, source coupling, or imaging resolution.

## Reading Notebook 02

[The illustrated reading copy](02_angular_momentum_and_information.html) and
[the executed second notebook](02_angular_momentum_and_information.ipynb) start with visible phase
winding and derives the SO(2) characters using an explicit active-rotation convention. It explains
why the integer angular label is distinct from a radial mode number and, in anisotropic media,
from the radial Bessel-function order.

The vector-field section shows why Cartesian combinations can have orders m + 1 and m − 1
while the complete electromagnetic field retains one total-angular-momentum label. Direct
Maxwell-stress integrals then distinguish positive and negative helical channels from an equal
opposite-order standing superposition. All three controls have the same outward power; the
standing case carries zero net axial angular momentum.

The propagation example prescribes two narrow coherent features on a circle. Absolute field
amplitudes, signed angular spectra, exterior field maps, and radial energy flow are shown with
one fixed boundary normalization. Separate angular-sampling and harmonic-cutoff refinements
demonstrate why converged total power does not certify the fine structure of the boundary
field. Two off-center scalar Green functions independently validate the complex vector fields.

The [rotation animation](figures/02_rotations.gif) varies an imposed spatial angle; it is not
time-domain propagation. The notebook embeds the animation and all nine static figures.
The calculation requires neither reference files nor network access.

## Rebuilding and validation

The canonical notebook sources are `_build/nb01.py` and `_build/nb02.py`; edit those sources
rather than the generated notebooks. Run from the root of this worktree, with the project's
Python environment:

```bash
PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh

PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh nb02 02_angular_momentum_and_information
```

The wrapper sets the worktree's `src` on `PYTHONPATH`, uses one BLAS thread, and executes with
the specified interpreter. Choose an available CPU on a different machine. The build requires
NumPy, SciPy, Matplotlib, nbformat, nbclient, and ipykernel. The second notebook also uses Pillow
for its GIF. HTML export additionally requires nbconvert. High-precision validation requires
mpmath, declared in the development dependencies.

```bash
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 123 /home/mengren/anaconda3/envs/photonics-dl/bin/python -B -m pytest -q \
  tests/test_hyperlens_evanescent.py tests/test_hyperlens_angular.py tests/test_notebook_toc.py
```

The independent tests check differential-equation residuals with two finite-difference stencils,
radial power conservation across the turning region, 70-digit cylindrical current references,
numerical quadrature of the barrier action, two flat-limit sequences, and the fiber eigenvalue,
vector interface conditions, Maxwell curls, and 50-digit exterior profiles. These tests concern
the parameter ranges exercised here; they do not certify arbitrary angular orders or a future
device solver.

Notebook 02's independent tests additionally cover adaptive Fourier quadrature, Parseval's
identity, scalar and Cartesian-vector rotation, separate sampling/cutoff convergence at two
angular placements, two displaced Green functions with analytic electric fields, and direct
Poynting and Maxwell-stress integrals at several radii.

## Recorded results

### Notebook 01

The executed notebook passed all 19 embedded checks. The stored
[validation report](results/nb01_validation.xml) records 20 independent physics tests and two
notebook-navigation tests passing. All seven figures were inspected after rendering. The
[numerical summary](results/nb01_summary.json) records the following values, together with the
parameters, software versions, and source hashes:

| Measurement | Recorded value | Meaning |
|---|---|---|
| Cylindrical radial current, m = 12 and R = 1 | 5.095014594 × 10⁻⁴ | Positive outward current for unit surface magnetic amplitude |
| Maximum relative error in direct cylindrical current | 2.644 × 10⁻¹² | Agreement with the exact Wronskian across the sampled turning region |
| Largest fiber interface residual | 2.895 × 10⁻¹⁴ | Matching of the vector Maxwell fields, with a unit absolute scale floor |
| Final even-family flat-limit error, m = 128 | 0.00544617 | Maximum absolute complex-field error over two planar decay lengths |
| Final odd-family flat-limit error, m = 129 | 0.00540320 | Same error definition on a distinct integer sequence |
| Leading WKB current error, m = 8 → 160 | 0.100765 → 0.00351699 | Relative error against the exact current at fixed surface wave number |

The planar and fiber radial fluxes are zero in these exact solutions. The cylindrical result
is a boundary-normalized exterior current, not a device transmission efficiency or a measured
resonator lifetime. The flat-limit errors are absolute errors with surface amplitude one;
they are not pointwise relative errors in the decaying tail.

### Notebook 02

All 29 embedded checks passed. The stored [focused test report](results/nb02_validation.xml)
records 41 passing tests: 20 earlier exact-field tests, 19 new angular-field tests, and two
navigation tests. The nine figures and representative animation frames were inspected after
rendering. The [numerical summary](results/nb02_summary.json) and
[complex field arrays](results/nb02_fields.npz) preserve the calculation.

| Measurement | Recorded value | Meaning |
|---|---|---|
| Final boundary reconstruction error, placement 0 | 2.509 × 10⁻¹⁴ | Maximum absolute error at M = 128 on an independent angular grid |
| Final boundary reconstruction error, placement 0.317 rad | 2.831 × 10⁻¹⁴ | The same check after rotating the prescribed field |
| Worst final Green-function field error | 2.254 × 10⁻¹⁴ | Maximum discrepancy divided by maximum reference magnitude, over both source offsets and all three field components |
| Two-feature radial-power conservation error | 6.661 × 10⁻¹⁶ | Maximum relative difference from the Wronskian sum over six observation circles |
| Boundary error at M = 24, placement 0 | 0.166646 | Substantial missing boundary detail despite a relative total-power error of 2.887 × 10⁻¹⁵ |

The last row is an observable-specific convergence result for the prescribed boundary example.
It does not establish a detector's resolution or a material device's accuracy. For the helical
controls, multiplying the physical angular-flux-to-power ratio by angular frequency gives +3
and −3. Their equal standing superposition has zero net angular flux to numerical precision.
These are total angular-momentum fluxes measured from Maxwell stress.

## Planned continuation

Notebooks 01 and 02 are implemented in this folder. The intended continuation is:

3. **The ideal hyperlens:** anisotropic radial dispersion, magnification, flux normalization,
   and the angular channels an effective medium predicts.
4. **Explicit concentric layers:** stable radial scattering calculations and independent
   interface and power checks before comparison with the effective medium.
5. **Limits of homogenization:** layer period, angular order, loss, and curvature, with complex
   transmission errors and convergence across more than one layer-count sequence.
6. **From source to measured image:** controlled illumination, source backaction, transfer of
   angular information, and a stated detector and resolution criterion.
7. **Finite devices:** independently converged full-wave calculations, exploring C++ FEM where
   the geometry requires it.

The reference calculations in these first two notebooks provide conventions and controls for that
work. More expensive calculations will be useful only after their measurement and convergence
checks are in place.
