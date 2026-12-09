# Causal constituent material gate

Status: **passed** for the explicitly declared planar geometry.
The exact numerical record is `fdtd_material_control.json`; complex amplitudes
and powers are also saved in `fdtd_material_control.npz`.

The independent published formulas, normalized Meep media, and Meep's public
material library agree across frequencies 0.8, 1.0, and 1.2 to maximum relative
error 1.51326e-15. These are reused Rakic silver and isotropic Horiba
alumina fits; sample-specific optical constants were not measured or refitted.

At frequency 1, the primary spatial sequence uses resolutions 40, 80, 160, and
320 and thicknesses 0.2 and 0.4 for each material. The slab center is half a grid
cell above zero, placing both interfaces between electric-field Yee points.
Each reflection is deembedded to its own actual front face. Transmission is
divided by a matched vacuum run, so the analytic amplitude includes the vacuum
phase factor exp(-i k d). There is no fitted thickness or fitted phase.

The finest grid's worst complex-amplitude discrepancy is
0.000233416, below the declared 0.001 gate. Its largest
power discrepancy is 7.28798e-05. Independent duration,
PML-thickness, and Courant-factor changes alter complex amplitudes by at most
1.57421e-05.

| Material | Thickness / L0 | Complex t error | Complex r error | R | T | Volume absorption | Energy residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| silver | 0.2 | 3.13513e-05 | 0.000233416 | 0.67848202 | 0.07996153 | 0.24155692 | -4.7535e-07 |
| silver | 0.4 | 7.24967e-06 | 0.00023301 | 0.74669596 | 0.00255795 | 0.25074658 | -4.94099e-07 |
| alumina | 0.2 | 4.64995e-05 | 0.000102318 | 0.16872022 | 0.83127978 | -0.00000000 | -2.44029e-10 |
| alumina | 0.4 | 0.000134882 | 0.000153961 | 0.14463322 | 0.85536678 | 0.00000000 | -2.43958e-11 |

The positive absorbed-power calculation uses collocated Yee-grid DFT fields,
2*pi*f times the integral of Im(conj(E)*D), normalized by incident Meep flux.
Meep's DFT flux convention omits the phasor factor one-half; the loss formula
uses the matching convention. Its worst finest-grid energy residual is
4.94099e-07. The lossless alumina controls independently
test zero absorption. This supports the same loss normalization in the annular
FDTD driver.

The boundary-on-node controls are retained as a separate geometry diagnostic.
Both endpoint electric-field points receive a susceptibility, producing a
coarser effective boundary placement. Their discrepancies are not hidden by
changing the analytic slab thickness. They decrease under refinement but do not
share the primary between-point geometry's accuracy at the same grid count.
This is a warning to check curved-interface discretization independently,
not evidence that the constituent formula itself is incorrect.

The 36 material runs and 9 reference runs
took 151.35 seconds of measured simulation time on one pinned CPU.
This gate does **not** establish spatial convergence for annuli, finite-height
structures, or imaging. Those require separate geometry, PML, source, and
measurement controls. No 3D production campaign was launched by this control.

![Planar-slab convergence and energy accounting](../figures/fdtd_material_control.png)

Reproduction uses the separate `photonics-meep` environment and
`fdtd_material_control.py`. Figure/report generation reads stored outputs only
through `_build/fdtd_material_figures.py`.
