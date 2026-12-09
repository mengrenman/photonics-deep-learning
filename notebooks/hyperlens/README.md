# Evanescent fields, curvature, and hyperlens imaging

This series begins with a concrete question: does an evanescent field require a flat surface?
The first notebook follows exact fields and their energy flow, then relates their behavior to
the propagation quantities preserved by the geometry. Later notebooks will use that foundation
to study angular momentum and compare hyperlens effective media with explicit concentric layers.

| # | Notebook | Question | Method | Run time |
|---|---|---|---|---|
| 01 | `01_evanescence_and_curvature` | When does a field near a curved boundary remain evanescent, and when does it radiate? | Exact planar and cylindrical Maxwell fields, a matched vector TE01 fiber mode, two flat-limit sequences, Wronskian power, and WKB leakage | Lightweight analytical evaluation; executed timing is saved in notebook metadata |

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

## Rebuilding and validation

The canonical notebook source is `_build/nb01.py`; edit that source rather than the generated
notebook. Run from the root of this worktree, with the project's Python environment:

```bash
PYTHON=/home/mengren/anaconda3/envs/photonics-dl/bin/python \
  taskset -c 123 bash notebooks/hyperlens/_build/build.sh
```

The wrapper sets the worktree's `src` on `PYTHONPATH`, uses one BLAS thread, and executes with
the specified interpreter. Choose an available CPU on a different machine. The build requires
NumPy, SciPy, Matplotlib, nbformat, nbclient, and ipykernel. HTML export additionally requires
nbconvert. High-precision validation requires mpmath, declared in the development dependencies.

```bash
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 123 /home/mengren/anaconda3/envs/photonics-dl/bin/python -B -m pytest -q \
  tests/test_hyperlens_evanescent.py tests/test_notebook_toc.py
```

The independent tests check differential-equation residuals with two finite-difference stencils,
radial power conservation across the turning region, 70-digit cylindrical current references,
numerical quadrature of the barrier action, two flat-limit sequences, and the fiber eigenvalue,
vector interface conditions, Maxwell curls, and 50-digit exterior profiles. These tests concern
the parameter ranges exercised here; they do not certify arbitrary angular orders or a future
device solver.

## Recorded results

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

## Planned continuation

Only Notebook 01 is implemented in this folder. The intended continuation is:

1. **Angular momentum and cylindrical waves:** the rotation group SO(2), its integer labels,
   angular Fourier projections, Bessel order versus radial mode number, and the meaning of
   angular momentum for scalar and vector electromagnetic fields.
2. **The ideal hyperlens:** anisotropic radial dispersion, magnification, flux normalization,
   and the angular channels an effective medium predicts.
3. **Explicit concentric layers:** stable radial scattering calculations and independent
   interface and power checks before comparison with the effective medium.
4. **Limits of homogenization:** layer period, angular order, loss, and curvature, with complex
   transmission errors and convergence across more than one layer-count sequence.
5. **From source to measured image:** controlled illumination, source backaction, transfer of
   angular information, and a stated detector and resolution criterion.
6. **Finite devices:** independently converged full-wave calculations, exploring C++ FEM where
   the geometry requires it.

The reference calculations in this first notebook provide conventions and controls for that
work. More expensive calculations will be useful only after their measurement and convergence
checks are in place.
