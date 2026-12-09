# Evanescent fields, curvature, and hyperlens imaging

This series begins with a concrete question: does an evanescent field require a flat surface?
The first notebook follows exact fields and their energy flow, then relates their behavior to
the propagation quantities preserved by the geometry. The second develops angular momentum
from rotations and follows angular information through an exact vacuum propagation problem.
The third solves a finite ideal hyperlens, including its interfaces, source coupling, and power
budget. Later notebooks will compare this effective medium with explicit concentric layers.

| # | Notebook | Question | Method | Run time |
|---|---|---|---|---|
| 01 | `01_evanescence_and_curvature` | When does a field near a curved boundary remain evanescent, and when does it radiate? | Exact planar and cylindrical Maxwell fields, a matched vector TE01 fiber mode, two flat-limit sequences, Wronskian power, and WKB leakage | Lightweight analytical evaluation; executed timing is saved in notebook metadata |
| 02 | `02_angular_momentum_and_information` | Why is the cylindrical index an angular-momentum label, and how does angular information propagate outward? | SO(2), vector rotations, Maxwell stress, two-feature boundary propagation, separate sampling/cutoff controls, and independent Green-function references | Analytical evaluation with nine figures and a rotation animation; executed timing is saved in notebook metadata |
| 03 | `03_ideal_hyperlens` | What does a finite hyperbolic shell transmit, and who supplies the power? | Anisotropic Maxwell equations, two drive conventions, both interfaces, coherent sources, positive Joule loss, high-precision Bessel references, and independent field convergence | Radial ODEs with nine figures; executed timing is saved in notebook metadata |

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
winding and derive the SO(2) characters using an explicit active-rotation convention. They explain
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

## Reading Notebook 03

[The third reading copy](03_ideal_hyperlens.html) and
[the executed notebook](03_ideal_hyperlens.ipynb) derive the radial Maxwell equation for a
cylindrically aligned anisotropic shell. The integer angular-momentum label stays distinct from
the possibly imaginary radial Bessel order. A continuous radial state matches both interfaces
to a vacuum core and an outgoing vacuum exterior.

Two drive conventions are compared explicitly: an imposed total inner field and a fixed source
coefficient. Reflections change the work done by a fixed source, so neither a large field transfer
nor enhanced emission relative to vacuum is labeled a transmission efficiency. The power budget
uses the actual source work, outgoing Wronskian current, and a separately integrated positive
Joule-loss density.

Five material controls share one geometry and the same coherent source pair: vacuum, elliptic,
hyperbolic, weakly lossy hyperbolic, and near-radial anisotropy. Common-scale field maps and
observation-circle plots show both complex-field consequences and energy flow. Angular cutoff,
sampling, radial integration, and loss quadrature are checked separately. These are finite-shell
effective-medium results, not an explicit layered device or a detector resolution demonstration.

## Rebuilding and validation

The canonical notebook sources are `_build/nb01.py`, `_build/nb02.py`, and `_build/nb03.py`; edit those sources
rather than the generated notebooks. Run from the root of this worktree, with the project's
Python environment:

```bash
PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh

PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh nb02 02_angular_momentum_and_information

PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh nb03 03_ideal_hyperlens
```

The wrapper sets the worktree's `src` on `PYTHONPATH`, uses one BLAS thread, and executes with
the specified interpreter. Choose an available CPU on a different machine. The build requires
NumPy, SciPy, Matplotlib, nbformat, nbclient, and ipykernel. The second notebook also uses Pillow
for its GIF; the third uses mpmath for independent Bessel references. HTML export additionally
requires nbconvert. High-precision tests also use mpmath, declared in the development dependencies.

```bash
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 123 /home/mengren/anaconda3/envs/photonics-dl/bin/python -B -m pytest -q \
  tests/test_hyperlens_evanescent.py tests/test_hyperlens_angular.py \
  tests/test_hyperlens_shell.py tests/test_notebook_toc.py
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

Notebook 03's independent tests add anisotropic Maxwell residuals, both material interfaces,
vacuum and displaced-source limits, core-source matching, passive loss, quadrature refinement,
and a separate physical-radius RK45 solution. Selected actual-geometry cases through angular
order 96 are compared with scaled Bessel bases evaluated independently at 150 and 190 digits.
High-order direct inner flux and a tiny reflected coefficient can be ill-conditioned even when
the complex field is accurate; these are not used as universal channel-accuracy certificates.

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

### Notebook 03

All 38 embedded checks passed. The [focused validation report](results/nb03_validation.xml)
records 78 passing tests: 39 earlier exact/angular-field tests, 37 finite-shell tests, and two
navigation tests. All nine figures were inspected. The [numerical summary](results/nb03_summary.json)
and [complex field arrays](results/nb03_fields.npz) preserve the parameters, measurements,
convergence controls, software versions, and source hashes.

| Measurement | Recorded value | Meaning |
|---|---|---|
| Worst final angular-cutoff difference | 4.461 × 10⁻⁸ | Largest component-normalized complex-field discrepancy for M = 112 versus M = 120, over five controls and two angular grid offsets |
| Worst radial-method comparison | 2.394 × 10⁻⁸ | Matched h/q state against tighter DOP853, including independent RK45 and selected orders through 120 |
| Worst 120-digit Bessel-basis discrepancy | 3.588 × 10⁻¹⁰ | Relative complex-state error in four independently evaluated hyperbolic/lossy controls |
| Direct two-source vacuum Green-function error | 1.296 × 10⁻¹⁰ | Maximum magnetic-field discrepancy divided by maximum direct reference magnitude |
| Worst total source-work budget error | 4.948 × 10⁻¹¹ | Matched-core source work versus outgoing power plus independent Joule loss |
| Lossy-shell radiative fraction | 0.70673915 | Outgoing power divided by the actual source work for the declared monochromatic toy tensor |

The cutoff comparison uses a finite M = 120 reference; it is not a rigorous infinite-tail
bound. The prescribed source gap and material parameters are part of that result. Tiny
individual high-order direct source currents are not claimed accurate. The hyperbolic and
near-radial examples produce a central exterior peak, so this benchmark does not demonstrate
two resolved images. Explicit layers, a realizable dispersive material model, and a stated
detector criterion remain future work.

## Planned continuation

Notebooks 01 through 03 are implemented in this folder. The intended continuation is:

4. **Explicit concentric layers:** stable radial scattering calculations and independent
   interface and power checks before comparison with the effective medium.
5. **Limits of homogenization:** layer period, angular order, loss, and curvature, with complex
   transmission errors and convergence across more than one layer-count sequence.
6. **From source to measured image:** controlled illumination, source backaction, transfer of
   angular information, and a stated detector and resolution criterion.
7. **Finite devices:** independently converged full-wave calculations, exploring C++ FEM where
   the geometry requires it.

The reference calculations in these first three notebooks provide conventions and controls for that
work. More expensive calculations will be useful only after their measurement and convergence
checks are in place.
