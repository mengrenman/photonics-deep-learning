# Periodic 3D FEM: accepted invariant-limit control

The independent audit passed every declared gate in `acceptance.json`. This validates the stated axially invariant source and circular four-layer device; it does not validate a finite-height device. The finite-height source has a different axial envelope and requires its own checks.

## Geometry, source, and meaning of the control

The device has a=0.6, b=1.4 and two silver/alumina periods, with the shared causal constituent fits evaluated at frequency one. The magnetic source is a Gaussian in x and y, centered at x=0.45, sigma=0.025, truncated to a square of half-width 0.1. It is constant in z. The primary period is 0.6; the independent longer-period control is 0.8. Length is in 0.365 micrometers.

NGSolve's C++ HCurl engine retains all three magnetic components and all gradient functions on a three-dimensional mesh. Zero Bloch phase does not force the field to be z-independent: it also admits harmonics 2*pi*n/L. Continuous translation symmetry puts the exact solution in n=0, but an unstructured mesh can mix harmonics. Consequently the audit tests full-surface complex components, axial variation, and the forbidden Hx/Hy/Ez components, not only axial averages.

The exact finite source is matched to the radial and independent C++ two-dimensional solvers using S_m=−k/4 integral M_z J_|m|(k*rho) exp(−i*m*phi) dA. No source amplitude is fitted to an output field. Source, outgoing, and Joule-loss powers are divided by the period height. The independently evaluated source work includes device backaction.

## Final acceptance

Every retained control meets the 1e-3 target for full-surface complex H_z, E_r/Z0, E_phi/Z0; each power; axial variation; forbidden vector components; and changes from the primary calculation. All values below are read from stored outputs.

| Case | Largest full-surface complex error | Largest power error | Direct 3D/C++2D field difference |
|---|---:|---:|---:|
| physical_p5_tensor | 0.000638434 | 0.00014619 | 0.000401624 |
| physical_p5_pml | 0.000611642 | 0.000143869 | 0.000377416 |
| physical_p6_height | 0.000179057 | 1.65987e-05 | 6.50135e-05 |
| physical_p5_mesh | 0.000584085 | 0.000124187 | 0.000324697 |
| physical_p5_quadrature20 | 0.000638433 | 0.000146159 | 0.000401624 |
| physical_p5_curve5 | 0.000638417 | 0.000146506 | 0.000401605 |

The matched C++ two-dimensional reference agrees with the radial solution to 1.55009e-06 in the largest normalized component error. Its artificial outer circle is 1.5; all field comparisons remain at the frozen physical observation radius 1.6. The earlier at-boundary reference is preserved separately.

Angular cutoff 28→41 changes source/absorption powers by at most 7.15519e-09; cutoff 40→41 changes them by at most 2.0913e-12. The independent whole-plane Gaussian-transform identity error is 1.92989e-15. Independent radial source/output/Joule balance closes to 2.4828e-12.

## Preserved failed and superseded controls

The native Compound mapped-PML branch produced persistent large vacuum errors in this implementation. The accepted branch uses an independently derived transformation-optics tensor with radial stretching and unchanged z. This is a scoped diagnostic, not a general claim that NGSolve PMLs fail. The source/Maxwell signs, explicit tensor, and mirror factors received independent reviews.

The two p5 longer-period calculations had full-surface electric errors 1.183013e-3 and 1.038748e-3, above the unchanged 1e-3 target. Their axial averages passed, which demonstrates why averaging alone was insufficient. Both remain in the audit and figure. The p6 refinement closes this gate. A separate integration 12→20 check leaves the fields essentially unchanged and reduces the source-work integration error.

Early geometry attempts were rejected before assembly when no periodic node links existed. An OCC selector margin of 1e-8 was inside its geometric comparison tolerance; 1e-5 and a nonempty-face assertion fixed the selection. Individual translated face pairs and actual mesh identifications are now checked. A CSG fallback exceeded the degree cap and a separate CSG meshing probe crashed; neither supplied accepted fields.

## Resources and reproduction

The primary physical p5 calculation used 199,626 degrees of freedom, 37.88 seconds, and 5.57 GiB peak RSS. The final p6 period control used 445,935 degrees of freedom, 936.54 seconds, and 23.41 GiB peak RSS. It ran on CPUs 88, 89, 94, 95 with four configured numerical threads and a 32 GiB address-space ceiling. The direct factorization does not achieve four-core scaling throughout. No other project's processes were stopped.

The final p6 control was launched from the immutable source snapshot `../../campaigns/fem3d_extruded/source_snapshots/6c678f8f16cfdc82b721a76c0994855ac1b9360dc6262f139d645cd61b90a07c/`. All physical production receipts match this driver hash. The snapshot includes helper modules and the relative C++ source; it contains no private references or binaries. A snapshot-only import and source-quadrature replay passed.

Use the isolated `~/.venvs/photonics-fem3d/bin/python`, a frozen case manifest, and a new output stem. The driver refuses an existing case result. `../../cpp/audit_extruded.py` rebuilds the final audit from stored 3D fields and an independently checked source/reference; the saved C++ reference is reused after source validation. `../../_build/fem3d_extruded_figures.py` plots stored outputs without launching simulations.

Figures: `../../figures/08_periodic_3d_convergence.png` and `../../figures/08_periodic_3d_controls.png`, each also available as SVG.
