# The Fourier modal method

Four notebooks on the Fourier modal method (FMM, also rigorous coupled-wave analysis) for gratings,
built around one question: where does its error come from, and what do the standard remedies fix?
For lamellar gratings the modes of the grating layer can also be computed exactly, from a
Kronig-Penney dispersion relation, and that exact modal method (EMM) is used throughout as the
reference that separates the error of the Fourier modes from the error of matching them to the
diffraction orders. Read the notebooks in order. Each one runs on its own.

| # | Notebook | Question | Method | Run time |
|---|---|---|---|---|
| 01 | `01_exact_and_fourier_modes` | With E along the grooves, how accurate are the Fourier modes, and how much of the error is theirs? | Exact modes from the Kronig-Penney relation; FMM as a Rayleigh-Ritz method; efficiencies by both | 11 s |
| 02 | `02_factorization_rules` | With H along the grooves, what do Li's factorization rules fix, for a dielectric and for a metal? | Li's product rules on test functions; four operators against exact modes; complex exact modes of a gold grating certified by the argument principle; a dielectric control in the same geometry | 6 min |
| 03 | `03_corners_and_adaptive_resolution` | What limits the convergence for a metal, and how much does a stretched coordinate help? | Corner exponents of the quasi-static field; adaptive spatial resolution (Granet 1999) against exact modes | 21 min |
| 04 | `04_crossed_gratings` | In a crossed grating, which factorization for which field component? | Vector FMM for a rectangular inclusion with three rules; the lamellar limit against exact modes; square pillars | 3 min |

Run times are for an M3 Max with four threads, measured one notebook at a time. `fmm.py` holds the
one-dimensional solvers (FMM in four formulations, exact modes, adaptive spatial resolution, corner
exponents) and the scattering-matrix routines; `crossed.py` holds the crossed-grating solver.

## Main findings

**01. Exact modes and Fourier modes.** For E along the grooves and real permittivities the FMM is
the Rayleigh-Ritz method for a self-adjoint Sturm-Liouville operator in the Fourier basis: its
eigenvalues lie below the exact ones and rise monotonically with the truncation $M$ (checked for all
eigenvalues at $M=5$, 10, 20, 40, 80 and 160; the min-max theorem guarantees it for every $M$), and
at fixed index their error falls as $M^{-3}$, as the $C^1$ smoothness of the exact modes leads one
to expect. Across the truncated spectrum the relative error is smallest in the middle and larger at
both ends, and that spread grows with $M$. With exact modes and the same Fourier matching, the
transmitted order converges faster, as about $M^{-4}$ against $M^{-3}$, and at equal $M$ its error
is 15 times smaller at $M=5$ and about 160 times smaller at $M=160$; most of the FMM error in this
grating therefore comes from its approximate modes, though the two errors need not simply add. The
FMM conserves energy to rounding at every truncation (at most $4\times10^{-13}$ here), because with
real permittivities the truncated problem is itself lossless; notebook 02 shows the same for its
four formulations with H along the grooves (at most $3\times10^{-12}$) and notebook 04 for its three
crossed-grating rules. So an energy-balance check cannot detect a lack of convergence. The EMM does
not conserve energy exactly, and its energy defect falls with the truncation, faster than its error;
neither does the stretched-coordinate FMM of notebook 03.

**02. Factorization rules.** On test functions, Laurent's rule for a product with concurrent jumps
gives coefficients that converge slowly and a series that converges at the jump to the wrong value,
$h-\Delta f\Delta g/8$ instead of $h$ (8.7% too high here), a limit derived in the notebook from the
Gibbs phenomenon of the two factors and matched to $10^{-3}$ at $M=320$. The inverse rule converges
as fast as the coefficients of the continuous product allow: super-exponentially for $e^{\cos2\pi
x}$, and exactly, an identity, for a trigonometric polynomial. When only one factor jumps the roles
swap. For H along the grooves the two products in the operator give four formulations. For the
dielectric grating of notebook 01, the one of Lalanne-Morris, Granet-Guizal and Li (inverse rule in
both places, "II") gives the layer eigenvalues an error falling as $M^{-3}$ (slope -2.94) and the
reflected efficiency one falling as $M^{-2.0}$ (at every residue of $M$ modulo 5, the grating's fill
being 2/5), over $M=20\dots160$; the other three converge as $M^{-1}$. The transmitted order's error
depends on the residue (fitted slopes of $-2.1$ to $-2.8$; the table's multiples of 5 give $-2.6$),
so its rate is not established. For real $\varepsilon>0$ all four are Hermitian-definite pencils
$\lambda Bc=Nc$, with real eigenvalues, and one of the slow three, IL, is exactly the Rayleigh-Ritz
method in the Fourier basis: its eigenvalues are lower bounds, and its $M^{-1}$ is the best the
Rayleigh-Ritz method can do in that basis, because the exact modes have a kink. II's eigenvalues lie
above IL's, index by index (a Schur-complement inequality), but they are not bounds: its propagating
eigenvalues lie below the exact ones and its evanescent ones above. For a gold grating
($\varepsilon=(0.22+6.71i)^2$, period and depth one wavelength, incidence $30^\circ$, a Littrow
mount) the exact modes are complex; 641 of them were found and certified strip by strip with the
argument principle, and the EMM reference is good to about $10^{-6}$ (notebook 03 replaces it by an
extrapolated reference good to $8\times10^{-9}$, which puts the $M=320$ value $7.2\times10^{-7}$
above the limit). Li's formulation converges, as about $M^{-1.35}$ over $M=20\dots160$ (error
$2.6\times10^{-4}$ at $M=160$) and with local slopes of $-1.0$ to $-1.2$ from $M=160$ to 320; the
other three come close around $M=80$ to 100 and then move away again. A control with glass in the
same geometry has errors several hundred times smaller relative to $R_0$ (500 to 1100 times at the
table's even truncations from $M=40$ to 320, 190 to 920 at the odd ones from 41 to 321). The errors
of these half-filled gratings depend on the parity of $M$, so the even truncations do not show
rates; at odd truncations glass converges as $M^{-2.0}$ from $M=21$ to 321 (local slopes $-1.97$ to
$-2.04$) and gold more slowly, with two-point slopes of $-1.1$ to $-1.35$ and no rate established:
the metal slows the convergence as well as enlarging the error. (The even truncations of an earlier
version had suggested similar slopes up to $M=80$ and a parting beyond; that was the parity of $M$.)
Whether the geometry slows it as well was not examined. All four formulations produce eigenvalues
far from every mode of the gold grating (up to eight beyond the thresholds used, depending on the
formulation and $M$; those of II, plotted at $M=40$, are localized at the walls); none is near a
zero of the dispersion function, which for large $|\lambda|$ away from the negative real axis tends
to a nonzero constant. The eigenvalues of $[\![\varepsilon]\!]$ and $[\![1/\varepsilon]\!]$ of a
two-valued profile lie on the segment between its two values, so the inverse rule is well defined
for a lossy metal (though for gold $\|[\![1/\varepsilon]\!]^{-1}\|$ reaches about 700) and can come
close to singular for a lossless one ($1.3\times10^{-5}$ at one truncation).

**03. Corners and adaptive spatial resolution.** At a $90^\circ$ corner the quasi-static field with
H along the edge goes as $r^{\nu-1}$; for gold $\nu=0.650$ (field $\sim r^{-0.35}$), with the same
exponent at the top of a ridge and the bottom of a groove when ridge and substrate are one material.
At the top of a ridge it approaches the $2/3$ of a perfect conductor as $|\varepsilon|$ grows. At
the bottom of a groove the singular mode is not concentrated in the metal ($|\mathbf E|$ there is
about half of that in the air), the perfect-conductor limit has no singular field, and how strongly
the gold grating excites the mode there was not examined. For E along the grooves there is no such
singularity: the gold grating converges as $M^{-3}$ (slope -2.97), but only after a long stretch,
consistent with the Fourier series not following the skin depth. The references for the gold grating
come from fits to the tail of the exact modal method alone, followed to $M=960$ for H along the
grooves: they are good to $4\times10^{-12}$ for E and $8\times10^{-9}$ for H along the grooves. The
stretched coordinate at large $M$ is consistent with them within its own error there (a few
$10^{-11}$ and about $10^{-7}$), which is too large to test those uncertainties. Granet's stretched
coordinate removes most of the long stretch: at $M=40$ the error of the specular reflection falls
from $6.4\times10^{-4}$ to $2.1\times10^{-9}$ at $\eta=0.98$. For H along the grooves the same map
lowers the error by factors of 50 to 161 over every truncation from $M=20$ to 60 ($\eta=0.98$; 40 to
317 from $M=10$, the 317 next to a zero crossing of the even error; 56 to 188 at the table's
truncations $M=10$, 20, 40, 80 and 160). For this half-filled grating the error is not monotone in
$M$ and depends on its parity ($R_0-R_0^{\rm ref}$ changes sign 37 times between $M=10$ and 60 at
$\eta=0.999$ and not once for the plain FMM; neighboring even and odd truncations differ by 9 to 29
percent at $\eta=0.98$ and by up to 56 percent at 0.995 for $M=80$ to 321), so the two-point slopes
of even truncations that earlier versions read as local rates are not rates, and no rate was
established for either method. From $M=200$ to 321 the two-point slopes of the plain FMM and of
$\eta=0.98$, taken end to end, agree within 0.03 (inside the window they differ by up to 0.1, with
opposite signs), and the gain of the latter, 133 to 137 at even and 162 to 164 at odd truncations,
moves by 3 and 1.6 percent; larger $M$ were not computed in the notebook, and a reviewer's runs to
$M=960$ show the gain at even truncations rising to 151 ($M=640$) and 158 (960), with the stretched
slopes about 0.1 steeper there. At $M=80$ the gain over the plain FMM is 0.95 to 1.19 times
$(1-\eta)^{-2\nu}$, with the corner exponent $\nu=0.65$, for seven $\eta$ from 0.5 to 0.999,
computed at $M=80$ for one metal; at $\eta=0.999$ it also holds within 10 percent at the even
truncations from 52 to 80, and at $\eta=0.98$ the odd truncations from 101 to 321 give 1.00 to 1.19
of it (within 2 percent from 201), but elsewhere it fails (over $M=80$ to 321 the ratio runs from
0.82 to 1.31 at $\eta=0.98$ and 0.69 to 1.46 at 0.995), and the dielectric grating of section 2 does
not follow it. Pushed closer to its limit the stretch keeps paying: at $\eta=0.999$ the error at
$M=80$ is about $8.5\times10^{-8}$, some 7500 times below the plain FMM's (7400 to 9400 over five
quadratures, 6700 to 8200 under rounding-level changes of the input); the error falls steeply up to
about $M=52$ at both parities (by factors of 14 and 15 from $M=41$ and 40), and at odd truncations
it then changes sign between $M=55$ and 57. At $\eta=1$, where the map is singular at the walls, the
formulation for E along the grooves is not defined (its result scatters with the quadrature by
$10^{-4}$ at $M=80$); the one for H along the grooves is defined and its error falls steeply at
small $M$ (by a factor of 15 from $M=20$ to 40 for even truncations, with an error that alternates
with the parity of $M$), but at $M=80$ and 160, the truncations scanned, it loses digits to the
rounding of its eigenvalue solve, a property of this implementation (perturbing the permittivity of
the gold by up to nine parts in $10^{14}$ moves the computed $R_0$ by $4\times10^{-7}$ at $M=80$,
while its smooth sensitivity is about 0.1 per unit of $\ln\varepsilon$).

**04. Crossed gratings.** In the lamellar limit of a crossed grating, where the exact answer is
known, applying Laurent's rule to both in-plane components fails for H along the grooves (slope
-0.99) and applying the inverse rule to both fails for E along the grooves (slope -0.88), while Li's
mixed rule (1997) converges at the rates of the correct one-dimensional operators for both (slopes
-3.12 and -2.61, at truncations that are multiples of 5; for this fill the transmitted order's slope
depends on $M$ modulo 5). For a square array of square pillars ($\varepsilon=6.25$) at oblique
incidence, Li's specular reflection is about 0.1784; it changes by less than $10^{-4}$ from $M=8$
(289 orders) to $M=18$ (1369 orders), but from $M=12$ on it is still rising, by 1.7 to
$1.9\times10^{-5}$ per step of two in $M$, so its uncertainty is of order $10^{-4}$ (it rises by
$5.5\times10^{-5}$ from $M=12$ to 18 without stopping). Measured against Li's own value at $M=18$,
Laurent's rule is off by $2.9\times10^{-3}$ at $M=12$ and the inverse rule everywhere by
$4.8\times10^{-2}$; there is no independent reference for this structure. All three conserve energy
to rounding.

In summary: the factorization rules restore the $M^{-3}$ rate of the layer modes for a dielectric
grating with H along the grooves, and the efficiencies converge more slowly, the reflected order as
$M^{-2.0}$ at every residue of $M$ modulo 5 and the transmitted order with a slope that depends on
the residue (the grating's fill is 2/5), its rate not established. In the geometry of the gold
grating, glass converges as $M^{-2.0}$ at odd truncations from $M=21$ to 321 and gold more slowly
(two-point slopes of $-1.1$ to $-1.35$, no rate established), so the metal slows the convergence;
the errors of these half-filled gratings depend on the parity of $M$ (the even truncations do not
show rates), and whether the geometry slows it as well was not examined. A stretched coordinate
lowers the error by large factors in both polarizations (for H along the grooves by 50 to 161 at
$\eta=0.98$ over every $M$ from 20 to 60, and by 162 to 164 at odd $M$ from 201 to 321). With H
along the grooves its error is not monotone in $M$ and depends on its parity, so slopes between
truncations are not rates; no rate was established for either method. A reading that ties these
together, that the convergence is set by the smoothness of the exact field in the variables the
method expands, is consistent with them but was not derived or tested as such.

## Running

Use the `photonics-dl` environment. The notebooks need numpy, scipy, matplotlib and mpmath (for the
corner exponents; `pip install mpmath`, pure Python), and do not use JAX or `bayes_scatter`.

```bash
cd notebooks/fourier_modal && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
```

- The first code cell is the same in all four: thread caps (four, set only if the environment does
  not set them), the figure style of the other notebook folders, and the two check helpers.
- `check(name, value, tol, target)` prints PASS or FAIL for $|$value$-$target$|\le$ tol and asserts;
  `check_range(name, value, lo, hi)` does the same for lo $\le$ value $\le$ hi. The four notebooks
  hold 96 such checks plus plain assertions; a rerun that changes a result stops with an error.
- The notebooks are generated from the percent-format sources in `_build/`:
  `_build/build.sh nb02 02_factorization_rules` rebuilds and executes one. Editing an `.ipynb`
  directly puts its source out of date.

## Conventions

- Time dependence $e^{-i\omega t}$. Lengths in free-space wavelengths, $\lambda_0=1$ and $k_0=2\pi$,
  as in `docs/DESIGN.md`. The grating is periodic along $x$ (and $y$ in notebook 04), the layers are
  stacked along $z$, and light comes from the cover at $z<0$.
- Polarizations are s ($\mathbf E$ along the grooves, $u=E_y$) and p ($\mathbf H$ along the grooves,
  $u=H_y$), as in `notebooks/omega_d`. The grating literature calls them TE and TM; `docs/DESIGN.md`
  uses TM for the E-along-the-invariant-axis case, the opposite convention, which is why the letters
  s and p are used.
- A lamellar period has a ridge of width fill × period centered at $x=0$.
- The four p formulations are named by two letters, the rule used for $D_x=\varepsilon E_x$ and for
  $E_z=(1/\varepsilon)\partial_xH_y$: L for Laurent's rule, I for the inverse rule.

## How the notebooks were checked

- Independent references inside the notebooks: exact modes from the Kronig-Penney relation, their
  Fourier coefficients in closed form against sums of a second construction, and the count of exact
  modes against the FMM at large $M$; for complex modes, the argument principle in strips of the
  complex plane, each strip's winding number computed with two samplings that must agree, a box ten
  times as tall (computed once) to exclude missed zeros, and a box beyond the strips; the uniform
  limit against the Airy formula in both codes and at conical incidence, and, for the stretched
  coordinate, at the Littrow mount; the crossed-grating code against the one-dimensional operators
  in the lamellar limit and against the diagonal mirror symmetry of a square array; the stretched
  coordinate at $\eta=0$ against the plain FMM; the corner exponent against $2/3$ for a near-perfect
  conductor, and the root against the two continuity conditions it encodes; energy balance.
- The references are themselves truncated. Their errors are estimated in the notebooks from the
  tails of the exact modal method, extrapolated with fits $v_\infty+CM^{-p}$: below $10^{-12}$ and
  about $10^{-9}$ for the two dielectric gratings, $5\times10^{-11}$ for the glass control,
  $4\times10^{-12}$ for gold with E along the grooves, and $8\times10^{-9}$ for gold with H along
  the grooves (about $10^{-6}$ in notebook 02, which uses one fit of the exact modal method alone).
  For the last, the fitted limit drifts upward as later points are used; the exact modes are
  followed to $M=960$, and the quoted uncertainty rests on extrapolating that drift as a power law
  whose fitted exponent is itself still changing (so the extrapolated rest is probably a lower
  bound), with a factor of three as a judgment. For the gold grating the stretched coordinate at
  large $M$, an independent method, is consistent with the references within its own error there (a
  few $10^{-11}$ and about $10^{-7}$, in both cases from truncation and rounding), which is too
  large to test those uncertainties. The pillar array of notebook 04 has no independent reference.
- A first independent review, run as a workflow of 16 units with 206 agents (Claude Sonnet for the
  record, code and reproduction units, Claude Opus for a premise skeptic; a second skeptic on Fable
  could not run), reproduced every headline number with code written from scratch and raised 161
  findings. Each finding was checked adversarially; 145 were confirmed (4 high, 23 medium, 118 low
  severity). The high ones: the exact metal modes were built in a way that lost about eight digits
  through the gold ridge (now built from bounded exponentials; in a one-off comparison with the old
  code, not kept in the notebooks, this moved the gold reference by about $10^{-9}$); a wrong
  statement about the concave corner; an $M^3$ growth law for the spurious eigenvalues that the data
  do not support; and a settling claim for the pillar array that larger truncations contradicted.
- A second review, a workflow of 77 agents (six Sonnet checkers, one per group of the first review's
  findings, an Opus premise skeptic, and Sonnet verifiers), checked the fixes and confirmed 59 of 60
  new findings (4 high, 6 medium, 49 low). The most serious was a bug: at the Littrow mount the
  stretched-coordinate code gave one of two degenerate cover modes the wrong direction, which caused
  every failure that notebook 03 had attributed to the stretch near $\eta=1$. It is fixed, with a
  regression check. The others led to the extended control in notebook 02, the second method for the
  gold references, a count of the spurious eigenvalues by distance from the exact zeros, and many
  smaller corrections.
- A third review, a workflow of 42 agents (five Sonnet checkers and a premise skeptic on Fable, with
  Sonnet verifiers), confirmed 30 of 31 findings (1 high, 4 medium, 25 low). The high one: the
  uncertainty of the gold reference for H along the grooves was understated (the tail fits drift
  upward), which led to the fits to $M=480$ and the check at $\eta=0.999$; the medium ones led to a
  like-for-like comparison of the control (reflected order with reflected order), a stated threshold
  for the spurious-eigenvalue count, and a corrected account of $\eta=1$.
- A fourth review, a workflow of 19 agents (a Sonnet checker and an Opus premise skeptic, with
  Sonnet verifiers), confirmed all 14 of its findings (3 medium, 11 low). The medium ones: the gold
  reference for H along the grooves, then the mean of tail fits whose limits still rose, sat about
  $3\times10^{-8}$ low (the exact modes are now followed to $M=960$ and the drift extrapolated); its
  check with the stretched coordinate was weaker than stated; and the list of uncounted spurious
  eigenvalues did not match its description.
- A final check, a workflow of 25 agents (a Sonnet checker and an Opus premise skeptic, who followed
  the exact modes to $M=1280$, with Sonnet verifiers), confirmed the references (the one for H along
  the grooves was then about $10^{-9}$ low, well inside its uncertainty of $10^{-8}$; the power-law
  extrapolation adopted after this check moved it up by $6.5\times10^{-10}$ and set its uncertainty
  at $8\times10^{-9}$; applied to the skeptic's exact-mode values up to $M=1280$, the same procedure
  moves it by a further $3\times10^{-10}$) and 17 findings (1 high, 5 medium, 11 low), about how the
  notebooks described their checks and a few stale numbers. The high one: the stretched coordinate
  had been said to confirm the reference for E along the grooves at a level its own error does not
  reach.
- A verification of the fixes that followed, a workflow of 6 agents (a Sonnet checker of those 17
  findings, a Sonnet auditor of this README and a Fable premise skeptic, with Sonnet verifiers),
  found 16 of the 17 addressed and confirmed the last one and 7 new findings (2 medium, 6 low in
  all): the README's account of the perturbation test; a check of the gain at $\eta=0.999$ whose
  bound lay inside the rounding scatter (now loosened, with the range of the gain stated); the
  exponent of the drift of the reference, which is still changing; the label "rounding" for E along
  the grooves, now shown by the perturbation test; unresolved entries at $\eta=0.999$; an entry at
  $\eta=0.995$ ($M=160$), now shown to be resolved against the quadrature; and two overstatements in
  this README. The skeptic followed the exact modes to $M=1920$ (3845 zeros) and puts the limit for
  H along the grooves about $5\times10^{-10}$ above the reference, inside its $8\times10^{-9}$.
- The last verification of those fixes, a workflow of 4 agents (a Sonnet regression checker, an Opus
  judge of the new statements, and two Sonnet verifiers), found all eight earlier findings (nine
  entries, one a duplicate) addressed and confirmed 14 new ones (5 medium, 9 low). The important
  one: with H along the grooves the error of the stretched coordinate is not monotone in $M$ and
  alternates with the parity of $M$ for $\eta$ near 1, so the local slopes that notebook 03 had
  reported were slopes of single pairs of even truncations, not rates. The notebook now scans every
  $M$ from 10 to 60 and even and odd truncations up to $M=320$, and states only what they show. The
  judge reproduced the parity dependence with an implementation written from scratch (closed-form
  Fourier coefficients, an admittance recursion), and confirmed the reference for H along the
  grooves at odd truncations of the exact modes ($M=159$ to 959: $9\times10^{-11}$ below the
  reference).
- A check of the rewritten passages, a workflow of 4 agents (a Sonnet regression checker, an Opus
  judge with its own implementation, run up to $M=960$, and two Sonnet verifiers), confirmed 17 of
  18 findings (1 high, 7 medium, 9 low). The high one: the plain FMM and the stretched one had been
  said to share a rate from $M=200$ to 320; the judge's runs to $M=960$ show the local slopes still
  steepening (about $-1.3$ to $-1.4$ from $M=320$ to 640) and the stretched method slightly faster
  there (gain 137 at $M=320$, 151 at 640 and 158 at 960 at even truncations), so no rate is
  established for either. Others: that the parity dependence grows as $\eta$ approaches 1 (over
  $M=80$ to 120 it is largest near 0.95, though it does grow for $M\ge160$), that the steep part at
  $\eta=0.999$ belongs to every truncation (it had dropped its restriction to even ones), a reading
  that tied the steep part to a linear zone of width $\sqrt{1-\eta}$, and the relation of the gain
  to $\nu$ as more than one metal's behavior. These statements were removed or restricted.
- A last check of the result, a workflow of 4 agents (a Sonnet checker of the previous findings, an
  Opus judge with two implementations of its own, one of them through bounded inverse operators, and
  two Sonnet verifiers), confirmed 13 of 16 findings (1 high, 9 medium, 3 low). The high one was in
  notebook 02: its control had been run at even truncations only, so that glass and gold seemed to
  converge at similar rates up to $M=80$ (at odd truncations, now printed there, glass converges as
  $M^{-2.0}$ and gold as about $M^{-1.3}$). The others concerned the H statements of notebook 03:
  the gain of $\eta=0.98$ moves by 3 and 1.6 percent over $M=200$ to 321 (not less than 2), the
  end-to-end agreement of the slopes there belongs to that window, the odd error at $\eta=0.999$
  falls as steeply as the even one and changes sign between $M=55$ and 57, the scatter near $\eta=1$
  is the rounding of the computation's eigenvalue solve and not an amplification of rounding-level
  changes of the input, the exact-mode comparison was for even truncations only, and several checks
  were looser than the numbers stated. These were corrected, the opening bullet of notebook 02 and
  one Summary sentence of notebook 03 in the round after, along with two sentences of this README
  about the eighth check (that the parity dependence does not grow with $\eta$, and that the steep
  part belongs to even truncations only). Several checks remain looser than the stated numbers, and
  some statements are printed rather than checked.
- Statements that were wrong and were corrected, before or during the reviews: that only about half
  of the FMM eigenvalues are accurate; that the relative eigenvalue error is nearly uniform across
  the spectrum (it is smallest in the middle, by orders of magnitude); that the EMM energy defect
  stays within a small factor of its error (it falls faster); that Laurent's rule converges at the
  jump to the product of the two mean values (it converges to $h-\Delta f\Delta g/8$); that the
  inverse rule is "exact" (only for a trigonometric polynomial, by an identity); that II converges
  as $M^{-3}$ for the efficiency (the reflected order as $M^{-2.0}$; the transmitted order's slope
  depends on $M$ modulo 5, about $-2.6$ at multiples of 5); that the slow convergence for gold with
  H along the grooves is due to the metal alone, then that it is due to the geometry alone, and then
  that glass in the same geometry is about as slow up to $M=80$ (at odd truncations glass converges
  as $M^{-2.0}$ and gold more slowly; those comparisons had read even truncations, which depend on
  the parity of $M$, as rates); that only Li's formulation produces spurious eigenvalues (all four
  do), that they grow as $M^3$, and that a count by $\mathrm{Re}\,\lambda$ finds them all; that the
  concave corner of a groove has no singular exponent (it has the same one as the convex corner),
  and later that its singular field lives mostly inside the metal (it does not); that the stretched
  coordinate leaves the slope for H along the grooves unchanged, and then that it steepens it over
  $M=20\dots80$ and the plain rate returns by $M=160$ (both read two-point slopes of even
  truncations as rates; the error depends on the parity of $M$ and is not monotone, and no rate was
  established); that the stretch breaks down already at $\eta=0.999$, first blamed on
  ill-conditioning and then on quadrature (the failures of order one came from the bug above; at
  $\eta=1$ itself the formulation for E along the grooves is not defined, and for H along the
  grooves a smaller loss of digits remains, which is the rounding of the eigenvalue solve and not,
  as once said, an amplification of rounding-level changes of the input); that the stretched
  coordinate confirms the gold references at their stated uncertainties (its own error is a few
  $10^{-11}$ and about $10^{-7}$); that the gold reference for H along the grooves was good to
  $8\times10^{-8}$, and then to $4\times10^{-8}$ (its tail fits were still drifting; it is now good
  to $8\times10^{-9}$); and that the pillar array's reflection was settled to $6\times10^{-5}$ from
  $M=8$ on (it is still drifting at $M=18$).
- Not done: no independent implementation of the FMM outside the reviews, and several tolerances,
  notably those of the slope checks, were set after the results were seen.

## Known limits

- **01.** One dielectric grating at one angle. The $M^{-3}$ rate for eigenvalues rests on the
  standard estimate for Ritz values, measured, not proved here.
- **02.** One dielectric and one metallic geometry, plus one control, which runs to $M=320$. The
  readings of the inverse rule as a mixed method and of the spurious eigenvalues as a consequence of
  the indefinite weight are offered as interpretation and were not derived. The winding numbers are
  computed numerically with adaptive refinement and no rigorous error bound; on contours too long
  for their sampling they alias, which the notebook shows.
- **03.** One metallic grating and one map. The corner exponent is used to explain, not to predict,
  the rates; no relation between $\nu$ and the measured rates was established, though the gain of
  the stretch at $M=80$ is 0.95 to 1.19 times $(1-\eta)^{-2\nu}$ (seven $\eta$ from 0.5 to 0.999,
  one metal; at $\eta=0.999$ within 10 percent at the even truncations 52 to 80, and at $\eta=0.98$
  at the odd truncations 101 to 321 within 19 percent, but over $M=80$ to 321 the ratio runs from
  0.69 to 1.46 at $\eta=0.995$; not for the dielectric grating of section 2). The error with the
  stretched coordinate and H along the grooves is not monotone in $M$ and depends on its parity, for
  this half-filled grating, and the truncations computed stop at 321 (the code also loses digits at
  $\eta$ near 1 to the rounding of its eigenvalue solve, a property of the implementation); a
  judge's unchecked runs (not in the notebook) at fill 0.4 and 0.45 found the plain FMM's own error
  alternating with $M$ there (period 5 at 0.4) and the gain at $M=80$ not following
  $(1-\eta)^{-2\nu}$. For H along the grooves the stretched coordinate at $\eta=0.999$ scatters with
  the quadrature by $2\times10^{-8}$ at $M=80$, by at least $1.6\times10^{-7}$ at $M=160$ and by
  about $7\times10^{-8}$ at $M=240$ (three quadratures), so beyond $M=80$ it is resolved only to
  about $10^{-7}$. For E along the grooves the entries at $\eta=0.995$ from $M=80$ on and at
  $\eta=0.999$ from $M=40$ on are not resolved.
- **04.** Rectangular inclusions only (no normal-vector method), one dielectric structure, no
  metallic crossed grating, and no exact reference for conical incidence.
- Each notebook ends with its own list of caveats and open ends.

## Literature

Entries marked (checked) had their bibliographic details confirmed against publisher or index
records on 2026-11-22 or 2026-11-17; their contents were not read beyond abstracts.

- M. G. Moharam and T. K. Gaylord, "Rigorous coupled-wave analysis of planar-grating diffraction",
  J. Opt. Soc. Am. 71, 811 (1981) (checked). M. G. Moharam and T. K. Gaylord, "Rigorous coupled-wave
  analysis of grating diffraction—E-mode polarization and losses", J. Opt. Soc. Am. 73, 451 (1983)
  (not checked). M. G. Moharam, E. B. Grann, D. A. Pommet and T. K. Gaylord, "Formulation for stable
  and efficient implementation of the rigorous coupled-wave analysis of binary gratings", J. Opt.
  Soc. Am. A 12, 1068 (1995) (checked); the conventional operator for H along the grooves (LI) is
  taken from this paper.
- L. Li and C. W. Haggans, "Convergence of the coupled-wave method for metallic lamellar diffraction
  gratings", J. Opt. Soc. Am. A 10, 1184 (1993) (checked). The slow convergence for H along the
  grooves.
- P. Lalanne and G. M. Morris, "Highly improved convergence of the coupled-wave method for TM
  polarization", J. Opt. Soc. Am. A 13, 779 (1996) (checked); G. Granet and B. Guizal, "Efficient
  implementation of the coupled-wave method for metallic lamellar gratings in TM polarization",
  J. Opt. Soc. Am. A 13, 1019 (1996) (checked).
- L. Li, "Use of Fourier series in the analysis of discontinuous periodic structures", J. Opt. Soc.
  Am. A 13, 1870 (1996) (checked). The factorization rules.
- L. Li, "New formulation of the Fourier modal method for crossed surface-relief gratings", J. Opt.
  Soc. Am. A 14, 2758 (1997) (checked).
- L. C. Botten, M. S. Craig, R. C. McPhedran, J. L. Adams and J. R. Andrewartha, "The dielectric
  lamellar diffraction grating", Opt. Acta 28, 413 (1981) (checked). P. Sheng, R. S. Stepleman and
  P. N. Sanda, "Exact eigenfunctions for square-wave gratings: application to diffraction and
  surface-plasmon calculations", Phys. Rev. B 26, 2907 (1982) (checked). The exact modal method.
- G. Granet, "Reformulation of the lamellar grating problem through the concept of adaptive spatial
  resolution", J. Opt. Soc. Am. A 16, 2510 (1999) (checked). T. Weiss, G. Granet, N. A. Gippius, S.
  G. Tikhodeev and H. Giessen, "Matched coordinates and adaptive spatial resolution in the Fourier
  modal method", Opt. Express 17, 8051 (2009) (checked).
- E. Popov and M. Nevière, "Grating theory: new equations in Fourier space leading to fast
  converging results for TM polarization", J. Opt. Soc. Am. A 17, 1773 (2000) (not checked); E.
  Popov and M. Nevière, "Maxwell equations in Fourier space: fast-converging formulation for
  diffraction by arbitrary shaped, periodic, anisotropic media", J. Opt. Soc. Am. A 18, 2886 (2001)
  (checked); T. Schuster, J. Ruoff, N. Kerwien, S. Rafler and W. Osten, "Normal vector method for
  convergence improvement using the RCWA for crossed gratings", J. Opt. Soc. Am. A 24, 2880 (2007)
  (checked). Fast-converging formulations in Fourier space and normal-vector methods, not
  implemented here.
- J. Meixner, "The behavior of electromagnetic fields at edges", IEEE Trans. Antennas Propag. 20,
  442 (1972) (checked). The edge condition and the corner exponents.
- The scattering-matrix machinery is that of `notebooks/omega_d`, whose README lists its
  literature.
