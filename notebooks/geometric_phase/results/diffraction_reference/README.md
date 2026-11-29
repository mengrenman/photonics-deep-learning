# Independent lamellar diffraction reference

These saved calculations calibrate order-resolved scattering for a centered
binary grating: periods `(2.2, 0.55)`, ridge width `0.7`, height `0.2`, ridge
permittivity `2.25`, vacuum groove and exteriors, and vacuum wavelength `1`.
The ridge spans the full y period. The invariant-y Maxwell reduction is exact
for this geometry; it does not model the later four-fin beam splitter.

`reference.json` contains four analytic controls and 19 patterned cases.
`extension.json` retains two additional cases of the slower alternative
factorization, run because its original cross-family comparison failed.
Each case also has its own JSON file. Nothing in the initial record was
overwritten when the alternative was extended.

The selected reference is `none_II_M65_My0`, in `reference.json`. Complex arrays
store real and imaginary parts in their last dimension:

- `reflection` and `transmission`: `(order, output Ex/Ey, input Ex/Ey, real/imag)`.
- `fields[port][E/H]`: `(order, Cartesian x/y/z, input Ex/Ey, real/imag)`.
- `power_grams[port]`: `(order, input, input, real/imag)`, with order power
  `a.conj().T @ G @ a` for incident Jones vector `a`.
- `power_per_incident[port]`: `(order, input Ex/Ey)`.

The five propagating orders are `mx=-2,-1,0,1,2`, all with `my=0`. Time dependence
is `exp(-i omega t)` and spatial Fourier synthesis is `exp(+i kx x)`. Electric
fields are relative to unit incident electric amplitude at the entrance;
magnetic fields are multiplied by vacuum impedance. Reflection is recorded at
the physical entrance `z=0` and transmission at the physical exit `z=0.2`.
Using centered faces at `z=-0.1,+0.1` gives the same scattering coefficients
when the incident reference is at the entrance. Tangential electric amplitudes
are not power-normalized; the outgoing transverse basis and its `sqrt(kz/k0)`
flux factor must be applied before comparison with the FDTD order amplitudes.

The largest vacuum/slab analytic-control error is `4.58e-16`. Scalar and crossed
FMM agree within `5.66e-15` for the same x truncation, including y truncations
0, 1, and 2. These verify normalization and the invariant-y reduction; the two
implementations share scattering algebra.

For the preferred Li formulation, the final even `48 -> 64` and odd `49 -> 65`
changes are `6.91e-6` and `5.87e-6`; `64 -> 65` changes by `7.87e-7`. These pass
the predeclared `2e-5` maximum complex tangential-amplitude target across all
orders, both polarizations, and both ports. The slower alternative formulation
at 128 and 192 does not meet its predeclared `2e-4` comparison target; extending
it to 256 gives a difference of `1.71e-4` from the selected reference and passes.
Its successive truncation changes still exceed the tighter `2e-5` target.
All failures remain stored. These finite-family comparisons support reference
stability; they are not a rigorous continuum error certificate. Near-roundoff
energy balance is not evidence of Fourier convergence.

The initial bounded batch took 3.40 seconds, and the extension took 3.98 seconds,
including child process overhead. The largest child peak RSS was 250,515,456
bytes. Each child used CPU 16, one BLAS thread, a 2 GiB address-space limit, and
a 120-second timeout. Numerical-module and runner SHA-256 hashes are in every
case. The runner source remained unchanged throughout both batches.

To reproduce the initial batch into a fresh output directory from the worktree
root, use the project Python with the worktree's `src` on `PYTHONPATH`:

```bash
taskset -c 16 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" \
  /home/mengren/anaconda3/envs/photonics-dl/bin/python \
  notebooks/geometric_phase/campaigns/diffraction_fmm_reference.py \
  --output-dir /absolute/path/to/a/new/reference-directory
```

The additional numerical cases use the same command and source with
`--case LI 192 0` and `--case LI 256 0`; each prints one finite JSON record.
The exact executed child commands and the hash of the unchanged initial
reference are retained in `extension.json`. Preserve existing outputs when
collecting a new run; the batch writer refuses to overwrite files.
