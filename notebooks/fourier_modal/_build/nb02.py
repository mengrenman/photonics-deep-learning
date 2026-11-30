# %% [markdown]
# # H along the grooves: the factorization rules
#
# With $\mathbf H$ along the grooves the Fourier modal method in its first form converged slowly, above all for metallic gratings (Li and Haggans 1993). In 1996 Lalanne and Morris, and Granet and Guizal, proposed a formulation that converges much better, and Li explained it the same year: a product of two functions that jump at the same points, while the product itself is continuous, must not be truncated with Laurent's rule (the convolution of the truncated Fourier series) but with the "inverse rule". (References are listed in the folder's README.) This notebook checks the rules on functions, applies all four ways of writing the operator to a dielectric grating with the exact modes of notebook 01 as reference, and then to a gold grating. It adds three things the usual account leaves out: which of the four operators is a Rayleigh-Ritz method, what the correct one does with a metal, and a control that separates the metal from the geometry.
#
# ## What this notebook shows
#
# - Li's two rules on test functions. With Laurent's rule for a product with concurrent jumps every Fourier coefficient converges, slowly, but the series converges at the jump to $h-\Delta f\Delta g/8$ instead of $h$, a value that follows from the Gibbs phenomenon of the two factors. With the inverse rule the coefficients converge as fast as those of the continuous product allow. When only one factor jumps, the roles swap.
# - For the dielectric grating of notebook 01, the operator of Lalanne-Morris, Granet-Guizal and Li (II) gives the layer eigenvalues an error falling as $M^{-3}$ between $M=20$ and 160, as in notebook 01 for E along the grooves, and the reflected order falling as $M^{-2.0}$ at every residue of $M$ modulo 5 (the grating's fill is 2/5). The error of the transmitted order depends on that residue (fitted slopes of $-2.1$ to $-2.8$ over $M=20$ to 160; the multiples of 5 of the table give $-2.6$), so its rate is not established. The other three converge as $M^{-1}$. For real $\varepsilon>0$ all four are Hermitian-definite pencils $\lambda Bc=Nc$, with real eigenvalues, but only one, IL, is the Rayleigh-Ritz method, with eigenvalues that are lower bounds. II's eigenvalues lie above IL's, index by index, but they are not bounds: its propagating eigenvalues lie below the exact ones and its evanescent ones above.
# - For a gold grating the exact modes are complex. They are found and certified with the argument principle, and the exact modal method gives a reference efficiency good to about $10^{-6}$. With II the FMM converges, as about $M^{-1.35}$ over $M=20\dots160$ and with local slopes of $-1.0$ to $-1.2$ from 160 to 320 (even truncations); the other three do not converge over $M\le160$. Glass in the same geometry has errors several hundred times smaller relative to $R_0$ (500 to 1100 at the table's even truncations from $M=40$ to 320, 190 to 920 at the odd ones from 41 to 321, growing with $M$) and, at odd truncations, converges as $M^{-2.0}$ from $M=21$ to 321, where gold has two-point slopes of $-1.1$ to $-1.35$: the metal slows the convergence as well as enlarging the error. The errors of these half-filled gratings depend on the parity of $M$, so the even truncations do not show rates, and no rate was established for gold.
# - All four formulations produce eigenvalues far from every mode of the gold grating, up to eight beyond the thresholds used, depending on the formulation and $M$. None of them lies near a zero of the dispersion function, which for large $|\lambda|$ away from the negative real axis tends to a nonzero constant.
#
# ## Conventions
#
# As in notebook 01. Here $u=H_y$ and $v=(1/\varepsilon)\partial_zu$, which is proportional to $E_x$.

# %%
SETUP

# %%
import sys, pathlib, time, warnings
from scipy.optimize import brentq
sys.path.insert(0, str(pathlib.Path.cwd()))          # fmm.py sits next to this notebook
import fmm

warnings.filterwarnings("ignore", category=RuntimeWarning)
K0 = fmm.K0
RULES = ("II", "LI", "LL", "IL")
RULE_NAME = {"II": "II (Lalanne-Morris, Granet-Guizal, Li)", "LI": "LI (conventional)", "LL": "LL (Laurent everywhere)", "IL": r"IL (Rayleigh-Ritz for real $\varepsilon>0$)"}
RULE_COLOR = {"II": CAT[0], "LI": CAT[1], "LL": CAT[3], "IL": CAT[2]}


def tail(Ms3, v3):
    """Fit v(M) = v_inf + C M^-p through three points; returns (p, v_inf). Needs a monotone tail."""
    (M1, M2, M3), (v1, v2, v3_) = Ms3, v3
    ratio = (v1 - v2) / (v2 - v3_)
    p = brentq(lambda p: (M1 ** -p - M2 ** -p) / (M2 ** -p - M3 ** -p) - ratio, 0.05, 20.0)
    C = (v2 - v3_) / (M2 ** -p - M3 ** -p)
    return p, v3_ - C * M3 ** -p


def box(z, half):
    return [z + half * w for w in (-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j)]


def zeros_in(f, corners):
    """Winding number with two initial samplings of the contour; nan unless they agree."""
    a, b = fmm.winding_number(f, corners), fmm.winding_number(f, corners, n_init=4097)
    return a if np.isfinite(a) and np.isfinite(b) and abs(a - b) < 1e-6 else np.nan

# %% [markdown]
# ## 1. Li's rules on a function
#
# Take $f=\varepsilon(x)$, two-valued as in a lamellar grating (2.25 on 40% of the period, 1 elsewhere), and a smooth periodic $h$. Then $g=h/f$ jumps where $f$ does and $h=fg$ is continuous: the situation of $D_x=\varepsilon E_x$ across the walls. Given the exact Fourier coefficients of $g$ for $|m|\le M$, Laurent's rule gives $h_M=[\![f]\!]_Mg_M$ and the inverse rule gives $h_M=[\![1/f]\!]_M^{-1}g_M$. Both are compared with the exact $h_m$, and the series they define are summed in $x$. The second case has the roles swapped: $g=h$ continuous and the product $fh$ discontinuous, the situation of $D_y=\varepsilon E_y$, which notebook 01 handled with Laurent's rule.
#
# Two test functions: the trigonometric polynomial $h=1+0.5\cos2\pi x+0.3\sin(4\pi x+0.4)$, whose coefficients vanish beyond $|m|=2$, and $h=e^{\cos2\pi x}$, whose coefficients are all nonzero and fall faster than exponentially.
#
# Why the inverse rule works: $g=(1/f)h$ is a product of a jump and a continuous function, for which Laurent's rule is the right one, $[\![1/f]\!]_Mh_M=g_M$ up to the contribution of the coefficients of $h$ beyond $M$. Inverting $[\![1/f]\!]_M$ recovers $h_M$ with an error of that size: none at all for the trigonometric polynomial once $M\ge2$, an identity rather than a convergence, and a super-exponentially small one for $e^{\cos2\pi x}$.
#
# Where Laurent's rule goes wrong: near a jump at $x_w$ write $f=\bar f+\tfrac12\Delta f\,s$ and $g=\bar g+\tfrac12\Delta g\,s$ plus continuous parts, where $s$ is the sign of $x-x_w$, $\bar f,\bar g$ are the means of the one-sided limits and $\Delta f,\Delta g$ the jumps, so that $h=\bar f\bar g+\tfrac14\Delta f\Delta g$. Laurent's rule sums the series of $f\cdot S_Mg$, where $S_M$ truncates to $|m|\le M$. At the jump $S_Ms(x_w)=0$, and the term that survives is $\tfrac14\Delta f\Delta g\,S_M(s\,S_Ms)(x_w)$. Near the jump $S_Ms\approx\frac2\pi\mathrm{Si}(K(x-x_w))$ and the Dirichlet kernel is $\approx\sin(K(x-x_w))/\pi(x-x_w)$, with $K=(2M+1)\pi/\Lambda$, so
#
# $$S_M(s\,S_Ms)(x_w)\to\frac2{\pi^2}\int_{-\infty}^\infty\frac{\sin y}{y}\,\mathrm{Si}(|y|)\,dy=\frac4{\pi^2}\cdot\frac{\mathrm{Si}(\infty)^2}2=\frac12,$$
#
# using $\frac d{dy}\tfrac12\mathrm{Si}(y)^2=\mathrm{Si}(y)\sin y/y$. The Laurent series therefore converges at the jump to $\bar f\bar g+\tfrac18\Delta f\Delta g=h-\tfrac18\Delta f\Delta g$, not to $h$: here $8.7\%$ too high, whatever $h$ is.

# %%
FILL_T, PERIOD_T, EPS_T = 0.4, 1.0, 2.25
st = fmm.Stretch(FILL_T, PERIOD_T, 0.0)               # eta = 0: the identity map, used here for its quadrature
eps_seg = (EPS_T, 1.0)
TESTS = {"trigonometric": lambda x: 1 + 0.5 * np.cos(2 * np.pi * x) + 0.3 * np.sin(4 * np.pi * x + 0.4),
         "exp(cos 2 pi x)": lambda x: np.exp(np.cos(2 * np.pi * x))}
coeffs = lambda fun, n: fmm.stretch_coeffs(st, fun, n, q=2400)
x_wall = FILL_T * PERIOD_T / 2
xs = np.linspace(-0.5, 0.5, 4001)
Ms1 = [5, 10, 20, 40, 80, 160, 320]


def resum(c, M, x):
    return (np.exp(2j * np.pi * np.outer(np.atleast_1d(x), fmm.orders(M)) / PERIOD_T) @ c).real


res1, curves = {}, {}
for name, h in TESTS.items():
    hw = h(x_wall)
    fbar, gbar, df, dg = (EPS_T + 1) / 2, hw * (1 / EPS_T + 1) / 2, 1 - EPS_T, hw * (1 - 1 / EPS_T)
    limit = fbar * gbar + df * dg / 8                                  # = h - df dg / 8 at the wall
    rows = []
    for M in Ms1:
        F, Fi = fmm.toeplitz(EPS_T, 1.0, FILL_T, M), fmm.toeplitz(1 / EPS_T, 1.0, FILL_T, M)
        g = coeffs(lambda j, x, xp: h(x) / eps_seg[j], M)              # case 1: g jumps, f g = h continuous
        hx = coeffs(lambda j, x, xp: h(x) + 0 * x, M)
        hL, hI = F @ g, np.linalg.solve(Fi, g)
        fg = coeffs(lambda j, x, xp: eps_seg[j] * h(x), M)             # case 2: g = h continuous, f g jumps
        xL = resum(hL, M, xs)
        curves[(name, M)] = (xL, resum(hI, M, xs))
        rows.append(dict(M=M, cL=np.abs(hL - hx).max(), cI=np.abs(hI - hx).max(), xL=np.abs(xL - h(xs)).max(),
                         wall=resum(hL, M, x_wall)[0], c2L=np.abs(F @ hx - fg).max(), c2I=np.abs(np.linalg.solve(Fi, hx) - fg).max()))
    res1[name] = (hw, limit, rows)
    print(f"\nh = {name}: h at the wall {hw:.6f}; predicted limit of the Laurent series there, h - df dg/8 = {limit:.6f} (h times {limit / hw:.5f})")
    print("   M |  case 1, coefficient error     Laurent summed in x:                                | case 2, coefficient error")
    print("     |    Laurent     inverse        largest error   value at the wall   minus the limit  |    Laurent     inverse")
    for r in rows:
        print(f"{r['M']:4d} | {r['cL']:10.1e} {r['cI']:11.1e} {r['xL']:18.3e} {r['wall']:17.6f} {r['wall'] - limit:+17.2e}   | {r['c2L']:10.1e} {r['c2I']:11.1e}")
    print(f"slope of the largest Laurent coefficient error, M = 20..320: {np.polyfit(np.log(Ms1[2:]), np.log([r['cL'] for r in rows[2:]]), 1)[0]:.2f}; "
          "ratios of the distance from the limit at successive M: " + " ".join(f"{(b['wall'] - limit) / (a['wall'] - limit):.2f}" for a, b in zip(rows, rows[1:])))

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
ax = axes[0]
name = "exp(cos 2 pi x)"
hw, limit, rows = res1[name]
sel = np.abs(xs - x_wall) < 0.06
ax.plot(xs[sel], TESTS[name](xs[sel]), color=INK, lw=2.2, label="$h=fg$")
for M, ls in ((20, "-"), (160, "--")):
    ax.plot(xs[sel], curves[(name, M)][0][sel], ls, color=CAT[1], lw=1.1, label=f"Laurent, $M={M}$")
    ax.plot(xs[sel], curves[(name, M)][1][sel], ls, color=CAT[0], lw=1.1, label=f"inverse, $M={M}$")
ax.plot([x_wall], [limit], "o", color=CAT[3], ms=6, label=r"$h-\Delta f\Delta g/8$ at the wall")
ax.axvline(x_wall, color=MUTED, lw=0.8)
ax.set(xlabel=r"$x/\Lambda$ (wall of the ridge at 0.2)", ylabel="series summed in $x$", title=r"Case 1 near a wall, $h=e^{\cos2\pi x}$")
ax.legend(fontsize=7, loc="lower left")
ax = axes[1]
for name, mk, lab in (("trigonometric", "o", "trig."), ("exp(cos 2 pi x)", "s", "exp")):
    hw, limit, rows = res1[name]
    ax.loglog(Ms1, [r["cL"] for r in rows], mk + "-", color=CAT[1], label=f"Laurent, largest coefficient error ({lab})")
    ax.loglog(Ms1, [abs(r["wall"] - limit) for r in rows], mk + "--", color=CAT[3], label=f"Laurent at the wall, distance from the limit ({lab})")
ax.loglog(Ms1, np.maximum([r["cI"] for r in res1["exp(cos 2 pi x)"][2]], 1e-17), "s-", color=CAT[0], label="inverse rule, largest coefficient error (exp)")
ax.set(xlabel="truncation $M$", ylabel="error", ylim=(1e-16, 1), title="Case 1, errors")
ax.legend(fontsize=7, loc="lower left")
plt.show()

for name, (hw, limit, rows) in res1.items():
    d = [r["wall"] - limit for r in rows]
    check(f"{name}, case 1, Laurent summed at the wall, M = 320: distance from h - df dg/8, relative", abs(d[-1]) / limit, 1e-3)
    check_range(f"{name}, case 1, Laurent summed at the wall: that distance at M = 320 over that at M = 160", d[-1] / d[-2], 0.45, 0.6)
trig, ex = res1["trigonometric"][2], res1["exp(cos 2 pi x)"][2]
check("trigonometric h, case 1, inverse rule: largest coefficient error, all M (an identity for M >= 2)", max(r["cI"] for r in trig), 1e-12)
check("trigonometric h, case 2, Laurent: largest coefficient error, all M (an identity for M >= 2)", max(r["c2L"] for r in trig), 1e-12)
check_range("exp(cos 2 pi x), case 1, inverse rule: coefficient error at M = 5 (not an identity)", ex[0]["cI"], lo=1e-8)
check("exp(cos 2 pi x), case 1, inverse rule: largest coefficient error for M >= 20", max(r["cI"] for r in ex[2:]), 1e-12)
check("exp(cos 2 pi x), case 2, Laurent: largest coefficient error for M >= 20", max(r["c2L"] for r in ex[2:]), 1e-12)
check_range("exp(cos 2 pi x), case 2, inverse rule: slope of the coefficient error, M = 20..320",
            np.polyfit(np.log(Ms1[2:]), np.log([r["c2I"] for r in ex[2:]]), 1)[0], -1.1, -0.7)

# %% [markdown]
# This is Li's theorem in numbers. With Laurent's rule for a product with concurrent jumps every coefficient converges, slowly (the largest error as about $M^{-0.8}$), but the series converges at the wall to $h-\Delta f\Delta g/8$, 8.7% above $h$, for both test functions; the distance to that wrong limit nearly halves with each doubling of $M$ (by factors from 0.66 to 0.55, printed), with Gibbs-like ripples that narrow toward the wall. With the inverse rule the trigonometric polynomial is recovered to rounding at every $M$, the identity explained above, and $e^{\cos2\pi x}$ with an error of $6\times10^{-6}$ at $M=5$ and at the rounding level from $M=20$. In case 2 the roles swap, for the same reasons: Laurent's rule is exact for the trigonometric polynomial and converges super-exponentially for $e^{\cos2\pi x}$, while the inverse rule converges only as about $M^{-0.9}$. In a grating the coefficients of the field are not compactly supported, and what matters is how such errors feed through the eigenproblem; that is the next section.

# %% [markdown]
# ## 2. Four operators for H along the grooves
#
# In the grating layer, with $v=(1/\varepsilon)\partial_zu$,
#
# $$\partial_zu=\varepsilon\,v,\qquad\partial_zv=-\partial_x\Big(\frac1\varepsilon\partial_xu\Big)-k_0^2u .$$
#
# Both right-hand sides contain a product. In the first, $\varepsilon$ and $v\propto E_x$ jump at the walls while $\varepsilon v\propto D_x$ is continuous. In the second, $1/\varepsilon$ and $\partial_xu$ jump while $(1/\varepsilon)\partial_xu\propto E_z$ is continuous. Each can be written with Laurent's rule (L) or the inverse rule (I):
#
# $$u''=-Au,\qquad A=P\big(k_0^2-K_xQK_x\big),\qquad P\in\{[\![\varepsilon]\!]\ (\mathrm L),\ [\![1/\varepsilon]\!]^{-1}\ (\mathrm I)\},\quad Q\in\{[\![1/\varepsilon]\!]\ (\mathrm L),\ [\![\varepsilon]\!]^{-1}\ (\mathrm I)\}.$$
#
# The two letters name the choices for $P$ and $Q$. II is the correct one by Li's rules. LI is the conventional formulation (as written by Moharam and coworkers in 1995), which in effect already uses the inverse rule for $E_z$ (a remark about its form, not a statement of its authors). LL uses Laurent's rule throughout.
#
# Which of them is variational? For real $\varepsilon>0$ (a lossless dielectric) $[\![\varepsilon]\!]$ and $[\![1/\varepsilon]\!]$ are Hermitian and positive definite, and each operator has the form $A=B^{-1}N$: $\lambda Bc=Nc$ with $N=k_0^2-K_xQK_x$ Hermitian and $B=P^{-1}$ positive definite. So all four are Hermitian-definite pencils, with real eigenvalues, the stationary values of $c^\dagger Nc/c^\dagger Bc$. Only one of these quotients is the Rayleigh quotient of the exact problem restricted to the Fourier space. The exact operator is self-adjoint with the weight $1/\varepsilon$, and its Rayleigh quotient on $X=\sum c_me^{ik_{x,m}x}$ is
#
# $$\frac{k_0^2\int|X|^2-\int|X'|^2/\varepsilon}{\int|X|^2/\varepsilon}=\frac{c^\dagger\big(k_0^2-K_x[\![1/\varepsilon]\!]K_x\big)c}{c^\dagger[\![1/\varepsilon]\!]c},$$
#
# exactly, by Parseval, since $X'$ lies in the same space; its stationary values are the eigenvalues of IL. So IL is the Rayleigh-Ritz method in the Fourier basis, the analog of what the FMM is for the other polarization, and by the min-max theorem its eigenvalues are lower bounds that rise with $M$. But here the exact modes are only continuous, with a jump of $X'$ (it is $X'/\varepsilon$ that is continuous), their coefficients fall as $m^{-2}$, and the squared distance to the Fourier space in the energy norm falls only as $\sum_{|m|>M}m^2m^{-4}\sim M^{-1}$. For complex $\varepsilon$ the matrices are not Hermitian, and none of this holds.
#
# II differs from IL only in the stiffness term: $K_x[\![\varepsilon]\!]^{-1}K_x$ instead of $K_x[\![1/\varepsilon]\!]K_x$. For a positive $f$ the compression of $1/f$ dominates the inverse of the compression of $f$, $[\![1/f]\!]\ge[\![f]\!]^{-1}$ (a Schur-complement inequality), so II's quotient exceeds IL's for every $c$, and its eigenvalues lie above IL's, index by index. That is all the comparison gives: no bound on the exact eigenvalues follows for II, from either side.
#
# The grating is that of notebook 01.

# %%
EPS_A, EPS_R, EPS_G, EPS_B = 1.0, 2.25, 1.0, 2.25
FILL, PERIOD, DEPTH = 0.4, 1.3, 0.8
BETA0 = np.sin(np.radians(10))
POL = "p"
GD = (EPS_A, EPS_R, EPS_G, EPS_B, FILL, PERIOD, DEPTH, BETA0)
t0 = time.time()
lams = fmm.real_modes(EPS_R, EPS_G, FILL, PERIOD, BETA0, 2 * 640 + 1, POL)
print(f"{len(lams)} exact eigenvalues in {time.time() - t0:.1f} s; the five largest: {np.round(lams[:5], 6)}")

Ms = [5, 10, 20, 40, 80, 160]
lam_f = {r: {M: fmm.fmm_modes(EPS_R, EPS_G, FILL, PERIOD, BETA0, M, POL, r)[1] for M in Ms} for r in RULES}
print("largest imaginary part of an FMM eigenvalue (real eps):", max(np.abs(lam_f[r][M].imag).max() for r in RULES for M in Ms))
err5 = {r: np.array([np.abs(lam_f[r][M][:5] - lams[:5]).max() for M in Ms]) for r in RULES}
print("rule   largest error of the 5 largest eigenvalues, M = 5..160   slope (M = 20..160)   of the first 21, for M >= 10:")
print("                                                                                     above exact   approaching from their side")
slopes = {}
for r in RULES:
    slopes[r] = np.polyfit(np.log(Ms[2:]), np.log(err5[r][2:]), 1)[0]
    lr = lambda M: lam_f[r][M].real[:21]
    ex21 = lams[:21]
    above = np.mean([np.mean(lr(M) > ex21 + 1e-12 * np.abs(ex21)) for M in Ms[1:]])
    same_side = np.mean([np.mean(((lr(Ms[i + 1]) - ex21) * (lr(Ms[i]) - ex21) > 0) & (np.abs(lr(Ms[i + 1]) - ex21) < np.abs(lr(Ms[i]) - ex21)))
                         for i in range(1, len(Ms) - 1)])
    print(f"{r}    " + " ".join(f"{e:.1e}" for e in err5[r]) + f"   {slopes[r]:10.2f}   {above:20.2f}   {same_side:14.2f}")
check("II: slope of the eigenvalue error", slopes["II"], 0.15, -3.0)
for r in ("LI", "LL", "IL"):
    check(f"{r}: slope of the eigenvalue error", slopes[r], 0.05, -1.0)
ritz = all(np.all(lam_f["IL"][M].real <= lams[:2 * M + 1] + 1e-12 * np.abs(lams[:2 * M + 1])) for M in Ms)
print("IL: every eigenvalue below the exact one of the same index, all M:", ritz)
assert ritz
gap = min(np.min(np.sort(lam_f["II"][M].real)[::-1] - np.sort(lam_f["IL"][M].real)[::-1]) for M in Ms)
check_range("II minus IL, eigenvalue by eigenvalue in decreasing order, smallest over all M", gap, lo=0.0)
pattern = np.mean([np.mean(np.sign(lam_f["II"][M].real[:21] - lams[:21]) == -np.sign(lams[:21])) for M in Ms[1:]])
print(f"II, first 21 eigenvalues ({np.sum(lams[:21] > 0)} propagating, {np.sum(lams[:21] < 0)} evanescent), M = 10..160: "
      f"fraction with the propagating ones below the exact value and the evanescent ones above: {pattern:.2f}")
check("II: that fraction", pattern, 0.0, 1.0)
energy = {r: max(abs(sum(np.sum(v) for v in fmm.grating(*GD, M, POL, r)[1]) - 1) for M in (10, 40, 160)) for r in RULES}
print("energy defect |sum R + sum T - 1|, largest over M = 10, 40, 160: " + ", ".join(f"{r} {v:.0e}" for r, v in energy.items()))
check("largest energy defect of the four operators (lossless grating)", max(energy.values()), 1e-11)

# %% [markdown]
# The eigenvalue errors fall as $M^{-3}$ for II and as $M^{-1}$ for the other three (slopes printed). IL has all its eigenvalues below the exact ones and rising with $M$, as the min-max theorem requires, and it is among the slow ones: in the Fourier basis the Rayleigh-Ritz method cannot beat the $M^{-1}$ set by the kink of the exact modes. II's eigenvalues lie above IL's, as shown above, and 86% of its first 21 lie above the exact ones, but not at random: the three propagating ones ($\lambda>0$) lie below the exact values and the 18 evanescent ones above, at every $M$ from 10 to 160 (printed). So II gives no bound in either direction. Every one of the first 21, for every rule, approaches its exact value monotonically from its own side (the last column: the fraction that stays on the same side of the exact value and gets closer from one $M$ to the next); for II nothing guarantees it. LI and LL approach mostly from below (86% and 90%), without being bounds either. All four conserve energy to rounding for this lossless grating (at most $3\times10^{-12}$, printed), the slow ones included, as notebook 01 argues; the energy balance cannot tell them apart.
#
# A reading of why II is fast, offered as interpretation and not derived here: the inverse rule for $E_z=(1/\varepsilon)\partial_xu$ is what one gets by treating $E_z$ as an unknown of its own and imposing $\varepsilon E_z=\partial_xu$ in the Fourier basis, as a mixed method would. $E_z$ is continuous, with coefficients that fall faster than those of $\partial_xu$, so the auxiliary unknown is better approximated than the derivative it replaces.
#
# The efficiencies. The reference is the exact modal method at $M=640$; its own convergence is slow here, and a fit $T(M)=T_\infty+CM^{-p}$ to its values at $M=320$, 480 and 640 estimates its error (printed).

# %%
t0 = time.time()
emm_d = {Mr: fmm.grating(*GD, Mr, POL, method="emm", lams=lams)[1] for Mr in (240, 320, 480, 640)}
T_emm = {Mr: v[1][Mr] for Mr, v in emm_d.items()}
R_emm = {Mr: v[0][Mr] for Mr, v in emm_d.items()}
p_d, T_inf = tail([320, 480, 640], [T_emm[M] for M in (320, 480, 640)])
pR_d, R_inf_d = tail([320, 480, 640], [R_emm[M] for M in (320, 480, 640)])
T_inf2 = tail([240, 320, 480], [T_emm[M] for M in (240, 320, 480)])[1]
R_inf2 = tail([240, 320, 480], [R_emm[M] for M in (240, 320, 480)])[1]
T_ref = T_emm[640]
print("exact modal method, transmitted order 0: " + ", ".join(f"M = {k}: {v:.12f}" for k, v in T_emm.items()) + f" ({time.time() - t0:.1f} s)")
print(f"fit to M = 320, 480, 640: p = {p_d:.2f}, T(640) - T_inf = {T_ref - T_inf:.1e}; for R0: p = {pR_d:.2f}, R(640) - R_inf = {R_emm[640] - R_inf_d:.1e}")
print(f"a second fit, to M = 240, 320, 480, moves the limits by {T_inf2 - T_inf:+.1e} (T0) and {R_inf2 - R_inf_d:+.1e} (R0)")
errT = {r: np.array([abs(fmm.grating(*GD, M, POL, r)[1][1][M] - T_ref) for M in Ms]) for r in RULES}
errT["emm"] = np.array([abs(fmm.grating(*GD, M, POL, method="emm", lams=lams)[1][1][M] - T_ref) for M in Ms])
slT = {r: np.polyfit(np.log(Ms[2:]), np.log(errT[r][2:]), 1)[0] for r in RULES}
print("error of T0:       M = " + "  ".join(f"{M:7d}" for M in Ms) + "    slope (M = 20..160)   local slopes 20-40, 40-80, 80-160")
for r in RULES + ("emm",):
    loc = "  ".join(f"{np.log(errT[r][i + 1] / errT[r][i]) / np.log(2):5.2f}" for i in range(2, 5))
    print(f"  {r:4s}               " + "  ".join(f"{e:7.1e}" for e in errT[r]) + (f"   {slT[r]:8.2f}" if r in slT else "         ") + f"             {loc}")
Ms_R = [20, 40, 80, 160, 240, 320]
eR_d = np.array([abs(fmm.grating(*GD, M, POL, "II")[1][0][M] - R_inf_d) for M in Ms_R])
print("II, error of R0 against the fitted limit, M = 20..320: " + "  ".join(f"{e:.1e}" for e in eR_d)
      + "; local slopes " + ", ".join(f"{np.log(eR_d[i + 1] / eR_d[i]) / np.log(Ms_R[i + 1] / Ms_R[i]):.2f}" for i in range(len(Ms_R) - 1)))
check("II: slope of the efficiency error, M = 20..160", slT["II"], 0.15, -2.6)
check("II: slope of the error of R0, M = 20..320", np.polyfit(np.log(Ms_R), np.log(eR_d), 1)[0], 0.1, -2.0)
# the grating's fill is 2/5, so T0's error depends on M mod 5: every residue, not only the multiples of 5 used above
t0 = time.time()
MOD_BASES = [20, 40, 80, 160, 320]
fit_T, slopes_R = {}, []
for res in range(5):
    Mr = [b + res for b in MOD_BASES]
    eT = np.array([abs(fmm.grating(*GD, M, POL, "II")[1][1][M] - T_ref) for M in Mr])
    eR = np.array([abs(fmm.grating(*GD, M, POL, "II")[1][0][M] - R_inf_d) for M in Mr])
    sT = [np.log(eT[i + 1] / eT[i]) / np.log(Mr[i + 1] / Mr[i]) for i in range(4)]
    sR = [np.log(eR[i + 1] / eR[i]) / np.log(Mr[i + 1] / Mr[i]) for i in range(4)]
    fit_T[res] = np.polyfit(np.log(Mr[:4]), np.log(eT[:4]), 1)[0]
    slopes_R += sR
    print(f"  M = 20+{res} ... 320+{res}: T0 error " + "  ".join(f"{x:.1e}" for x in eT) + f"; fitted slope over {Mr[0]} to {Mr[3]} {fit_T[res]:.2f}; slopes between successive M "
          + ", ".join(f"{x:.2f}" for x in sT) + "; R0 slopes " + ", ".join(f"{x:.2f}" for x in sR))
print(f"{time.time() - t0:.1f} s")
check_range("II: fitted slope of the error of T0 over M = 20+r to 160+r, smallest minus largest over the residues r = 0..4", max(fit_T.values()) - min(fit_T.values()), lo=0.4)
check_range("II: R0 slopes over every residue and step, flattest", max(slopes_R), hi=-1.9)
check_range("II: R0 slopes over every residue and step, steepest", min(slopes_R), lo=-2.1)
for r in ("LI", "LL", "IL"):
    check(f"{r}: slope of the efficiency error, M = 20..160", slT[r], 0.05, -1.0)

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharex=True)
for r in RULES:
    axes[0].loglog(Ms, err5[r], "o-", color=RULE_COLOR[r], label=RULE_NAME[r])
    axes[1].loglog(Ms, errT[r], "o-", color=RULE_COLOR[r], label=RULE_NAME[r])
axes[1].loglog(Ms, errT["emm"], "s--", color=INK, label="exact modes, against their $M=640$ value")
for ax, e3, e1 in ((axes[0], err5["II"][2], err5["LI"][2]), (axes[1], errT["II"][2], errT["LI"][2])):
    ax.loglog(Ms, e3 * (np.array(Ms) / 20.0) ** -3.0, color=INK2, lw=0.8, ls=":", label=r"$\propto M^{-3}$, through II at $M=20$")
    ax.loglog(Ms, e1 * (np.array(Ms) / 20.0) ** -1.0, color=INK2, lw=0.8, ls="-.", label=r"$\propto M^{-1}$, through LI at $M=20$")
axes[0].set(xlabel="truncation $M$", ylabel="largest error, five largest eigenvalues", title="Eigenvalues")
axes[1].set(xlabel="truncation $M$", ylabel="error of the transmitted order 0", title="Efficiency")
axes[0].legend(fontsize=7, loc="lower left")
axes[1].legend(fontsize=7, loc="lower left")
plt.show()

# %% [markdown]
# For the three slow operators the efficiency errors fall as $M^{-1}$, like their eigenvalue errors. For II the error of the transmitted order falls as about $M^{-2.6}$ over $M=20\dots160$ at the multiples of 5 of the table, more slowly than its eigenvalue errors, with local slopes between $-2.5$ and $-2.6$; but it depends on $M$ modulo 5 (the grating's fill is 2/5): the residues printed give fitted slopes from $-2.1$ to $-2.8$ over $M=20$ to 160, the residue 2 slowest, so the rate of the transmitted order is not established, and $M^{-2.6}$ is that of one class of truncations. The error of the reflected order falls as $M^{-2.0}$, steadily from $M=20$ to 320 and at every residue (slopes of $-1.96$ to $-2.01$ printed), and it is the quantity compared in the control of section 3. The exact modal method converges slowly here too (right panel, measured against its own value at $M=640$, with local slopes from $-0.6$ to $-1.6$), but at a different rate from II, so this does not point to a common limiting factor. A shared cause, such as the corner singularity that notebook 03 examines, is a conjecture that these data neither support nor rule out.

# %% [markdown]
# ## 3. A gold grating
#
# Gold ridges on gold, half of the period filled, period and depth one wavelength, incidence at $30^\circ$ from air, with $\varepsilon=(0.22+6.71i)^2\approx-45.0+2.95i$, a round value of the right size for gold near $1\,\mu$m. This is the kind of structure for which the slow convergence of the old formulations was first reported. With $k_{x0}\Lambda=\pi$ it is also a Littrow mount: the order $-1$ goes back along the incident direction.
#
# The exact modes are now complex. `fmm.complex_modes` finds them strip by strip in the complex $\lambda$ plane, moving left from $\mathrm{Re}\,\lambda=2000$: in each strip, the number of zeros of $D$ is the winding number of $D$ around it (the argument principle), computed with two samplings of the contour that must agree; a box ten times as tall must give the same number; and zeros are polished from starting points (the FMM eigenvalues, then grids) until as many are found as the winding number says. A box to the right, $2000<\mathrm{Re}\,\lambda<2\times10^5$, $|\mathrm{Im}\,\lambda|<2\times10^4$, must contain none.

# %%
EPS_M = (0.22 + 6.71j) ** 2
G = dict(eps_a=1.0, eps_r=EPS_M, eps_g=1.0, eps_b=EPS_M, fill=0.5, period=1.0, depth=1.0, beta0=0.5)
Dg = lambda l: fmm.dispersion(l, G["eps_r"], G["eps_g"], G["fill"], G["period"], G["beta0"], POL)
t0 = time.time()
seeds = fmm.fmm_modes(G["eps_r"], G["eps_g"], G["fill"], G["period"], G["beta0"], 60, POL)[1]
gold_lams, report = fmm.complex_modes(Dg, 2 * 320 + 1, seeds, hi=2000.0, y_max=200.0, width=400.0)
print(f"{len(gold_lams)} certified zeros in {len(report)} strips, {time.time() - t0:.1f} s")
print(f"certified region: {min(r[0] for r in report):.4g} < Re lam < 2000, and in each strip |Im lam| < 10 times its height "
      f"(heights {', '.join(f'{h_:g}' for h_ in sorted(set(r[2] for r in report)))})")
check("zeros of D with 2000 < Re lam < 2e5, |Im lam| < 2e4 (two samplings)",
      zeros_in(Dg, [complex(2000, -2e4), complex(2e5, -2e4), complex(2e5, 2e4), complex(2000, 2e4)]), 1e-6)
print("the five largest:", np.round(gold_lams[:5], 4))
check("largest |D| (scaled) at the certified zeros", max(abs(Dg(l)) for l in gold_lams), 1e-10)


def gold(M, method="fmm", rule="II"):
    return fmm.grating(*G.values(), M, POL, rule, method=method, lams=gold_lams)


emm_M = [5, 10, 20, 40, 80, 120, 160, 200, 240, 320]
R0_emm = np.array([gold(M, "emm")[1][0][M] for M in emm_M])
R_gold = R0_emm[-1]
p_g, R_inf = tail([160, 240, 320], [R0_emm[emm_M.index(M)] for M in (160, 240, 320)])
print("exact modal method, R0:")
for M, v, d in zip(emm_M, R0_emm, np.concatenate([[np.nan], np.diff(R0_emm)])):
    print(f"  M = {M:3d}: {v:.10f}   change from the previous M {d:+.1e}   difference from M = 320 {v - R_gold:+.1e}")
print(f"fit R(M) = R_inf + C M^-p to M = 160, 240, 320: p = {p_g:.2f}, R(320) - R_inf = {R_gold - R_inf:.1e}")
check_range("exact modal method: R(320) - R_inf from the fit", R_gold - R_inf, -2e-6, 2e-6)

# %% [markdown]
# The exact modal method stays within $7\times10^{-6}$ of its $M=320$ value from $M=40$ on, and from $M=80$ on it drifts slowly toward that value from above; the fit puts its $M=320$ value about $10^{-6}$ above the limit. That value is the reference below, with an uncertainty of about $10^{-6}$. The FMM with the four operators, now at more truncations:

# %%
Ms_g = [5, 10, 20, 40, 60, 80, 100, 120, 140, 160]
t0 = time.time()
R0 = {r: np.array([gold(M, rule=r)[1][0][M] for M in Ms_g]) for r in RULES}
print(f"{time.time() - t0:.1f} s")
print("specular reflection R0:  M = " + " ".join(f"{M:8d}" for M in Ms_g))
for r in RULES:
    print(f"  {r}:                      " + " ".join(f"{x:8.5f}" for x in R0[r]))
e_II = np.abs(R0["II"] - R_gold)
i20 = Ms_g.index(20)
sl_II = np.polyfit(np.log([20, 40, 80, 160]), np.log(e_II[[Ms_g.index(M) for M in (20, 40, 80, 160)]]), 1)[0]
print("II, error of R0:            " + " ".join(f"{x:8.1e}" for x in e_II))
print(f"II: slope of log(error) against log M, M = 20, 40, 80, 160: {sl_II:.2f}")
check_range("II for gold: slope of the error of R0, M = 20..160 (between M^-1 and M^-2)", sl_II, -2.0, -1.0)
i100 = Ms_g.index(100)
moves = {r: np.ptp(R0[r][i100:]) for r in RULES}
print("range of R0 over M = 100..160: " + ", ".join(f"{r} {v:.4f}" for r, v in moves.items()))
check_range("LI, LL, IL: smallest range of R0 over M = 100..160 (no convergence)", min(moves[r] for r in ("LI", "LL", "IL")), lo=0.1)
check_range("II: range of R0 over M = 100..160", moves["II"], hi=1e-3)

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
ax = axes[0]
for r in RULES:
    ax.plot(Ms_g, R0[r], "o-", color=RULE_COLOR[r], label=RULE_NAME[r])
ax.axhline(R_gold, color=INK, lw=1.0, ls="--", label="exact modes, $M=320$")
ax.set(xscale="log", xlabel="truncation $M$", ylabel="specular reflection $R_0$", ylim=(0, 1), title="Gold grating, H along the grooves")
ax.legend(fontsize=7, loc="lower right")
ax = axes[1]
ax.loglog(Ms_g, e_II, "o-", color=RULE_COLOR["II"], label="FMM, II")
ax.loglog(emm_M[:-1], np.abs(R0_emm[:-1] - R_gold), "s--", color=INK, label="exact modes, against their $M=320$ value")
ax.loglog(Ms_g, e_II[i20] * (np.array(Ms_g) / 20.0) ** -1.35, color=INK2, lw=0.8, ls=":", label=r"$\propto M^{-1.35}$, through II at $M=20$")
ax.axhspan(1e-12, 1e-6, color=GRID, alpha=0.6, lw=0, label="below the uncertainty of the reference")
ax.set(xlabel="truncation $M$", ylabel=r"$|R_0-R_0^{\rm ref}|$", ylim=(1e-8, 1), title="Errors")
ax.legend(fontsize=7, loc="upper right")
plt.show()

# %% [markdown]
# Li's formulation converges, as about $M^{-1.35}$ over $M=20\dots160$ (printed), well short of the $M^{-3}$ of the dielectric eigenvalues in section 2. The other three formulations come within about 0.02 to 0.04 of the reference around $M=80$ to 100 and then move away again, to between 0.51 and 0.66 at $M=160$: over this range they do not converge. The exact modal method reaches the error that the FMM has at $M=160$ between $M=20$ and 40.
#
# ### A control: glass in the same geometry
#
# Is the slow rate a property of the metal? The same geometry with glass, $\varepsilon=2.25$, for the ridges and the substrate. Here too $k_{x0}\Lambda=\pi$, where `fmm.real_modes` does not apply (roots at band edges can be double), so the real zeros are found with `complex_modes` as well. The reference is the limit of the exact modal method extrapolated by the fit $v_\infty+CM^{-p}$ from $M=320$, 480 and 640; a second fit from $M=240$, 320 and 480 gives its uncertainty. The FMM runs to $M=320$ for both gratings.

# %%
C = dict(G, eps_r=2.25, eps_b=2.25)
Dc = lambda l: fmm.dispersion(l, 2.25, 1.0, 0.5, 1.0, 0.5, POL)
t0 = time.time()
glass_lams = fmm.complex_modes(Dc, 2 * 640 + 1, fmm.fmm_modes(2.25, 1.0, 0.5, 1.0, 0.5, 60, POL)[1], hi=200.0, y_max=50.0, width=200.0)[0]
print(f"{len(glass_lams)} certified zeros in {time.time() - t0:.1f} s, largest |Im lam| {np.abs(glass_lams.imag).max():.1e}")
check("zeros of D with 200 < Re lam < 2e5, |Im lam| < 2e4 (two samplings)",
      zeros_in(Dc, [complex(200, -2e4), complex(2e5, -2e4), complex(2e5, 2e4), complex(200, 2e4)]), 1e-6)
Rc = {Mr: fmm.grating(*C.values(), Mr, POL, method="emm", lams=glass_lams)[1][0][Mr] for Mr in (240, 320, 480, 640)}
fits = [tail(Ms3, [Rc[M] for M in Ms3]) for Ms3 in ((240, 320, 480), (320, 480, 640))]
Rc_ref, Rc_unc = fits[1][1], abs(fits[1][1] - fits[0][1])
print("exact modal method, R0: " + ", ".join(f"M = {k}: {v:.13f}" for k, v in Rc.items()))
print(f"fits: p = {fits[0][0]:.2f} and {fits[1][0]:.2f}, limits {fits[0][1]:.13f} and {fits[1][1]:.13f}; reference {Rc_ref:.13f} +- {Rc_unc:.1e}")
Ms_c = [5, 10, 20, 40, 80, 160, 240, 320]
t0 = time.time()
sc = np.array([fmm.grating(*C.values(), M, POL, "II")[1][0][M] - Rc_ref for M in Ms_c])
R0_more = {M: gold(M)[1][0][M] for M in (240, 320)}
eg = np.array([abs((R0["II"][Ms_g.index(M)] if M in Ms_g else R0_more[M]) - R_gold) for M in Ms_c])
print(f"{time.time() - t0:.1f} s")
print("II:      M =                 " + "  ".join(f"{M:9d}" for M in Ms_c))
print("glass, R0 - reference        " + "  ".join(f"{x:+9.2e}" for x in sc))
print("glass, relative to R0        " + "  ".join(f"{abs(x) / Rc_ref:9.1e}" for x in sc))
print("gold, |R0 - reference|       " + "  ".join(f"{x:9.2e}" for x in eg))
print("gold, relative to R0         " + "  ".join(f"{x / R_gold:9.1e}" for x in eg))
loc = lambda e, i: np.log(abs(e[i + 1]) / abs(e[i])) / np.log(Ms_c[i + 1] / Ms_c[i])
i40 = Ms_c.index(40)
lg, lo_ = [loc(sc, i) for i in range(i40, len(Ms_c) - 1)], [loc(eg, i) for i in range(i40, len(Ms_c) - 1)]
print("local slopes 40-80, 80-160, 160-240, 240-320: glass " + ", ".join(f"{v:.2f}" for v in lg) + "; gold " + ", ".join(f"{v:.2f}" for v in lo_))
rel = (np.abs(sc) / Rc_ref) / (eg / R_gold)
print("gold over glass, M = 40..320: relative to R0 " + ", ".join(f"{1 / v:.0f}" for v in rel[i40:]) + "; absolute " + ", ".join(f"{a / abs(b):.1e}" for a, b in zip(eg[i40:], sc[i40:])))
# the errors of these half-filled gratings depend on the parity of M: the same comparison at odd truncations
Ms_odd = [21, 41, 81, 161, 241, 321]
t0 = time.time()
so = np.array([fmm.grating(*C.values(), M, POL, "II")[1][0][M] - Rc_ref for M in Ms_odd])
go = np.array([abs(gold(M)[1][0][M] - R_gold) for M in Ms_odd])
print(f"{time.time() - t0:.1f} s")
print("II, odd:   M =               " + "  ".join(f"{M:9d}" for M in Ms_odd))
print("glass, R0 - reference        " + "  ".join(f"{x:+9.2e}" for x in so))
print("gold, |R0 - reference|       " + "  ".join(f"{x:9.2e}" for x in go))
loc_o = lambda e: [np.log(abs(e[i + 1]) / abs(e[i])) / np.log(Ms_odd[i + 1] / Ms_odd[i]) for i in range(len(Ms_odd) - 1)]
lgo, lgo_g = loc_o(so), loc_o(go)
print("odd truncations, local slopes 21-41, 41-81, 81-161, 161-241, 241-321: glass " + ", ".join(f"{v:.2f}" for v in lgo) + "; gold " + ", ".join(f"{v:.2f}" for v in lgo_g))
rel_o = (np.abs(so) / Rc_ref) / (go / R_gold)
print("gold over glass at odd M = 41..321, relative to R0: " + ", ".join(f"{1 / v:.0f}" for v in rel_o[1:]))
# the signs of the glass error at every M: they alternate with the parity of M up to M = 23
sgl = {M: fmm.grating(*C.values(), M, POL, "II")[1][0][M] - Rc_ref for M in range(5, 45)}
print("signs of glass R0 - reference, M = 5 to 44: " + "".join("+" if sgl[M] > 0 else "-" for M in range(5, 45)))
check_range("glass over gold, error relative to R0, largest over M = 40..320 (even) and 41..321 (odd)", max(rel[i40:].max(), rel_o[1:].max()), hi=1 / 150)
check_range("odd truncations: glass, every local slope of the error, flattest", max(lgo), hi=-1.8)
check_range("odd truncations: glass, every local slope of the error, steepest", min(lgo), lo=-2.2)
check_range("odd truncations: gold, every local slope of the error, flattest", max(lgo_g), hi=-0.9)
check_range("odd truncations: gold, every local slope of the error, steepest", min(lgo_g), lo=-1.6)
check_range("odd truncations: smallest difference of the local slopes, gold minus glass", min(g - l for g, l in zip(lgo_g, lgo)), lo=0.5)

# %% [markdown]
# With glass the errors are 500 to 1100 times smaller relative to $R_0$ at the table's even truncations from $M=40$ to 320, and 190 to 920 times at the odd ones from 41 to 321 (printed), and $2\times10^4$ to $5\times10^4$ times smaller in absolute terms at even $M$. The errors of these half-filled gratings depend on the parity of $M$, so the even truncations do not show rates: the signed glass error alternates with the parity of $M$ up to $M=23$ (odd positive, even negative, the signs printed), and at even truncations it changes sign once, between $M=22$ and 24, and at odd truncations never, so its two-point slopes at the table's truncations, $-1.2$ from 40 to 80 and $-1.7$ to $-1.9$ from 80 to 320, follow that crossing and are not rates. At odd truncations (printed) the glass error falls as $M^{-2.0}$ throughout, with local slopes of $-1.97$ to $-2.04$ between $M=21$ and 321, and the gold error as about $M^{-1.3}$ ($-1.1$ to $-1.35$), and the ratio of the two relative errors grows: over this range the metal slows the convergence as well as enlarging the error. (The even truncations of an earlier version of this table had suggested similar slopes up to $M=80$ and a parting beyond; that was the parity of $M$, not a rate.) The control isolates the metal. The reflected order of the dielectric grating of section 2 also converges as $M^{-2.0}$, in a different geometry (its residues printed, its fill, period, depth and angle differ from this grating's), so for a dielectric those show no effect on that rate; their effect on gold was not examined, and no rate was established for gold beyond the truncations computed (321) or for either grating at even truncations.
#
# ### Eigenvalues that are not modes
#
# The exact zeros of the gold grating all lie close to the negative real axis: $\mathrm{Re}\,\lambda\le43.6$, and $\mathrm{Re}\sqrt\lambda\cdot\min(w_1,w_2)\le3.3$ for the 641 kept (with the principal root, $\mathrm{Re}\sqrt\lambda\ge0$; it is small where $\lambda$ is near the negative real axis). Some FMM eigenvalues lie far from all of them, for every formulation: either $\mathrm{Re}\,\lambda>50$, or $\mathrm{Re}\sqrt\lambda\cdot\min(w_1,w_2)>10$, far above or below the negative real axis. They cannot approximate modes, for two reasons. Directly: a box around each of them contains no zero of $D$ (winding numbers, two samplings each); its half-width is 0.3 times the distance from the eigenvalue to the region $\mathrm{Re}\,\lambda\le50$, $|\mathrm{Im}\,\lambda|\le2500$ that holds the 641 zeros kept (zeros further left have larger $|\mathrm{Im}\,\lambda|$, still small next to that of the eigenvalues boxed there). And asymptotically: for $|\lambda|\gg k_0^2|\varepsilon|$ with $\mathrm{Re}\sqrt\lambda\,w$ large, $\kappa_1\approx\kappa_2\approx i\sqrt\lambda$, the terms growing as $e^{|\mathrm{Im}\,\kappa|w}$ dominate, and the scaled dispersion function tends to $\tfrac14e^{i\theta}\big[1+\tfrac12(\varepsilon_r/\varepsilon_g+\varepsilon_g/\varepsilon_r)\big]$ with a real phase $\theta$, which vanishes only if $\varepsilon_r=-\varepsilon_g$; for gold in air its modulus is 5.39. No eigenvalue has $50<\mathrm{Re}\,\lambda<100$, so the first threshold does not matter; the second is a choice. In the left half-plane the exact zeros have this measure below 0.7 (printed), and some eigenvalues there with a measure between 1 and 10, at most three for any formulation and $M$, lie off the axis but are not counted; they are listed below (31 in all). The 19 with a measure between 0.7 and 1 are neither counted nor listed (their number is printed). (In the right half-plane below $\mathrm{Re}\,\lambda=50$, the eigenvalues with a measure above 3.3 are approximations of the largest exact zero, some of them poor.) The counts are therefore of the eigenvalues beyond these thresholds.

# %%
Ms_s = [10, 20, 40, 60, 80, 100, 120, 140, 160]
W_MIN = min(G["fill"], 1 - G["fill"]) * G["period"]
far = lambda l: (l.real > 50) | (np.sqrt(l).real * W_MIN > 10)
print(f"exact zeros: largest Re lam {gold_lams.real.max():.1f}, largest |Im lam| {np.abs(gold_lams.imag).max():.0f}, "
      f"largest Re sqrt(lam) min(w) {(np.sqrt(gold_lams).real * W_MIN).max():.1f}, and {(np.sqrt(gold_lams[gold_lams.real < 0]).real * W_MIN).max():.2f} among those with Re lam < 0")
spur, n_50_100 = {}, 0
for eps_r_, tag in ((EPS_M, "gold"), (-45.0, "lossless metal, eps = -45")):
    print(f"{tag}: number of FMM eigenvalues far from every mode, how many of them have Re lam <= 50, and the largest |lam| among them")
    print("     M   " + "".join(f"{r:>26s}" for r in RULES))
    for M in Ms_s:
        line = f"  {M:4d}   "
        for r in RULES:
            l = fmm.fmm_modes(eps_r_, 1.0, 0.5, 1.0, 0.5, M, POL, r)[1]
            spur[(tag, M, r)] = l[far(l)]
            n_50_100 += int(np.sum((l.real > 50) & (l.real < 100)))
            s_ = spur[(tag, M, r)]
            line += f"{len(s_):9d} {np.sum(s_.real <= 50):5d}  {np.abs(s_).max() if len(s_) else 0:9.2e}  "
        print(line)
print("eigenvalues with 50 < Re lam < 100, all rules, M and both metals:", n_50_100)
n_mid, n_band = 0, 0
for M in Ms_s:
    for r in RULES:
        l = fmm.fmm_modes(EPS_M, 1.0, 0.5, 1.0, 0.5, M, POL, r)[1]
        meas = np.sqrt(l).real * W_MIN
        mid = l[(l.real < 0) & (meas > 1) & ~far(l)]
        n_mid += len(mid)
        n_band += int(np.sum((l.real < 0) & (meas > 0.7) & (meas <= 1)))
        if len(mid):
            print(f"gold, {r}, M = {M}: not counted, Re lam < 0 with 1 < Re sqrt(lam) min(w) <= 10: {np.round(mid, -1)}")
print(f"in all {n_mid} such eigenvalues; another {n_band}, with 0.7 < Re sqrt(lam) min(w) <= 1, are neither counted nor listed")
mx = [np.abs(spur[("gold", M, "II")]).max() for M in Ms_s]
print("II, gold: local exponent of the largest |lam| between successive M: " + ", ".join(f"{np.log(mx[i + 1] / mx[i]) / np.log(Ms_s[i + 1] / Ms_s[i]):.1f}" for i in range(len(Ms_s) - 1)))
print("II, gold, the ones with Re lam <= 50: " + "; ".join(f"M = {M}: {np.round(spur[('gold', M, 'II')][spur[('gold', M, 'II')].real <= 50], -3)}" for M in Ms_s if np.any(spur[("gold", M, "II")].real <= 50)))
t0 = time.time()
n_box, with_zero, dval = 0, [], []
for M in Ms_s:
    for r in RULES:
        for z in spur[("gold", M, r)]:
            dist = np.hypot(max(z.real - 50, 0.0), max(abs(z.imag) - 2500, 0.0))
            w_ = zeros_in(Dg, box(z, 0.3 * dist))
            n_box += 1
            if not (np.isfinite(w_) and abs(w_) < 1e-6):
                with_zero.append((M, r, z, w_))
            dval.append((abs(z), abs(Dg(z))))
D_inf = 0.25 * abs(1 + 0.5 * (EPS_M + 1 / EPS_M))
dval.sort()
print(f"{n_box} boxes around the gold eigenvalues above, {time.time() - t0:.1f} s; boxes with a zero or with samplings that disagree: {len(with_zero)}")
print(f"|D| (scaled) at those eigenvalues: from {min(d for _, d in dval):.2f} (|lam| = {min(dval, key=lambda t: t[1])[0]:.3g}) "
      f"to {dval[-1][1]:.4f} at the largest, |lam| = {dval[-1][0]:.3g}; the limit for large |lam| is {D_inf:.4f}")
check("boxes around the spurious gold eigenvalues that contain a zero of D", len(with_zero), 0)
check("|D| at the largest spurious eigenvalue against its limit for large |lam|, relative", abs(dval[-1][1] - D_inf) / D_inf, 1e-3)

big_box = [complex(2000, -1e8), complex(1e8, -1e8), complex(1e8, 1e8), complex(2000, 1e8)]
print("for comparison, a box out to |lam| = 1e8 with 1025, 4097 and 16385 initial samples per edge gives",
      ", ".join(f"{fmm.winding_number(Dg, big_box, n_init=n):.0f}" for n in (1025, 4097, 16385)),
      "zeros: on contours too long for the sampling the winding number aliases, which is why every box here uses two samplings")

# %%
M_S = 40
Mod, l40 = fmm.fmm_modes(G["eps_r"], G["eps_g"], G["fill"], G["period"], G["beta0"], M_S, POL, "II")
idx = np.nonzero(far(l40))[0]
gam = np.sqrt(l40[idx])
print("II, M = 40, eigenvalues far from every mode:", np.round(l40[idx], 1))
print("  gamma = sqrt(lam):", np.round(gam, 1), "; attenuation |exp(i gamma d)| across the layer:", " ".join(f"{a:.1e}" for a in np.exp(-gam.imag * G["depth"])))
x_e = np.linspace(-0.25, 0.75, 2001)
prof = {}
for lam in gold_lams[:2]:
    X = np.abs(fmm.exact_mode_on_grid(lam, G["eps_r"], G["eps_g"], G["fill"], G["period"], G["beta0"], x_e, POL))
    prof[lam] = X / X.max()
    at = lambda x0: prof[lam][np.argmin(np.abs(x_e - x0))]
    kap_r = fmm.sqrt_branch(K0 ** 2 * G["eps_r"] - lam)
    print(f"exact mode lam = {lam:.4f}: |H_y| (normalized) at the walls {at(0.25):.3f} and {at(0.75):.3f}, "
          f"at the middle of the air gap {at(0.5):.3f}, halfway from the wall to the middle of the ridge {at(0.125):.1e}, at the middle of the ridge {at(0.0):.1e}; "
          f"e-fold length in the gold 1/Im kappa = {1 / kap_r.imag:.4f}")
print(f"skin depth of the gold, 1/(k0 Im n) = {1 / (K0 * np.sqrt(G['eps_r']).imag):.4f}")
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
ax = axes[0]
xs2 = np.linspace(-0.5, 0.5, 2001)
kx = fmm.kx_orders(G["beta0"], G["period"], M_S)
for k, i in enumerate(idx):
    X = np.exp(1j * np.outer(xs2, kx)) @ Mod.Fp[:2 * M_S + 1, i]
    ax.plot(xs2, np.abs(X) / np.abs(X).max(), color=CAT[k], lw=1.2, label=f"$\\lambda$ = {l40[i]:.3g}")
for xw in (-0.25, 0.25):
    ax.axvline(xw, color=MUTED, lw=0.8)
ax.set(xlabel=r"$x$ in free-space wavelengths (gold for $|x|<0.25$)", ylabel=r"$|H_y|$, normalized", title=f"II eigenvectors far from every mode, $M={M_S}$")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
ax = axes[1]
for k, lam in enumerate(gold_lams[:2]):
    ax.plot(x_e, prof[lam], color=CAT[k], lw=1.4, label=f"exact, $\\lambda$ = {lam:.4g}")
for xw in (0.25, 0.75):
    ax.axvline(xw, color=MUTED, lw=0.8)
ax.set(xlabel=r"$x$ in free-space wavelengths (gold for $|x|<0.25$, air for $0.25<x<0.75$)", ylabel=r"$|H_y|$, normalized", title="The two largest exact modes")
ax.legend(fontsize=7, loc="center left")
plt.show()

# %% [markdown]
# The spurious eigenvectors are concentrated at the two walls of the ridge, oscillating at the highest orders kept (left). The largest exact $\lambda$, $43.6+0.15i$, above $k_0^2=39.5$, belongs to the gap plasmon: its $H_y$ is largest at the walls, dips to 0.88 of that in the middle of the air gap and falls off into the gold with an e-fold length of 0.023 wavelengths, the skin depth of the gold (printed; at the middle of the ridge this mode vanishes by symmetry, odd about the center of the ridge at $k_{x0}\Lambda=\pi$, so its decay is printed halfway to the wall). The next, $7.9+0.27i$, below $k_0^2$, is the antisymmetric mode of the gap, which vanishes in its middle.
#
# The spurious eigenvalues have $\gamma=\sqrt\lambda$ large with a small imaginary part: across this layer the two lower ones at $M=40$ are attenuated only to about 3%, the two higher ones to about $6\times10^{-6}$ (printed). Whether they harm the efficiencies was not tested, for instance by removing them from the S-matrix; II converges to the exact result with them present. Their number differs between formulations and changes with $M$ (table). With II, two of them lie in the left half-plane far above the negative real axis at $M=10$ and, beyond the threshold, from $M=80$ to 140 (at $M=60$ the pair is already there, just below it), and at $M=160$ two more appear with $\mathrm{Re}\,\lambda>50$, probably the same pair; a count by $\mathrm{Re}\,\lambda$ alone would show a jump there. The largest $|\lambda|$ has local exponents in $M$ from $-1$ to 7.5 (printed): no power law describes it. A lossless metal, $\varepsilon=-45$, gives the same counts from $M=20$ to 60 (at $M=10$, II has two fewer) and, with none of its eigenvalues far up in the left half-plane, somewhat fewer beyond. That they come from the sign change of $\varepsilon$, which makes the exact operator self-adjoint only in an indefinite inner product, is a plausible reading that was not tested.
#
# ### Is the inverse rule well defined for a metal?
#
# One worry can be settled exactly. For a two-valued $f$, $f_r$ on the ridge and $f_g$ on the groove, $[\![f]\!]=f_gI+(f_r-f_g)T$, where $T=[\![\chi]\!]$ is the Toeplitz matrix of the indicator $\chi$ of the ridge. $T$ is Hermitian (real symmetric when the ridge is centered at $x=0$), and for $0<\text{fill}<1$ its eigenvalues lie in $(0,1)$: $c^\dagger Tc=\frac1\Lambda\int\chi|X|^2$ for the trigonometric polynomial $X$ with coefficients $c$, which lies strictly between 0 and $\|c\|^2$. So the eigenvalues of $[\![\varepsilon]\!]$ and of $[\![1/\varepsilon]\!]$ lie on the segments from $\varepsilon_g$ to $\varepsilon_r$ and from $1/\varepsilon_g$ to $1/\varepsilon_r$. Being polynomials in $T$, these matrices are normal, so $\|[\![f]\!]^{-1}\|=1/\min|\text{eigenvalue}|\le1/\mathrm{dist}(0,\text{segment})$: they are invertible, with that bound, whenever the segment misses the origin, which absorption guarantees ($\mathrm{Im}\,\varepsilon_r>0$ with $\varepsilon_g$ real and positive). For a lossless metal the segment passes through the origin, and nothing keeps an eigenvalue away from it.

# %%
seg_dist = lambda z, a, b: np.abs(z - (a + np.clip(((z - a) * np.conj(b - a)).real / abs(b - a) ** 2, 0, 1) * (b - a)))
worst = 0.0
for M in (10, 40, 160):
    for a, b in ((EPS_M, 1.0), (1 / EPS_M, 1.0)):
        ev = np.linalg.eigvals(fmm.toeplitz(a, b, 0.5, M))
        worst = max(worst, seg_dist(ev, b, a).max() / abs(a - b))
check("distance of the eigenvalues of [[eps]] and [[1/eps]] from their segments, relative to the length, M = 10, 40, 160", worst, 1e-12)
T = fmm.toeplitz(1.0, 0.0, 0.5, 40)
evT = np.linalg.eigvalsh(T)
check("T for the centered ridge, M = 40: largest |T - T^T| + |Im T|", np.abs(T - T.T).max() + np.abs(T.imag).max(), 1e-15)
check_range("T, M = 40: smallest eigenvalue", evT.min(), -1e-14, 1.0)
check_range("T, M = 40: largest eigenvalue", evT.max(), 0.0, 1 + 1e-14)
t0 = time.time()
print("smallest |eigenvalue| over M = 1..160, and the distance of the origin from the segment:")
ratio_min = np.inf
for a, tag in ((EPS_M, "gold"), (-45.0, "eps = -45")):
    for fr, nm in ((a, "[[eps]]"), (1 / a, "[[1/eps]]")):
        v = np.array([np.abs(np.linalg.eigvals(fmm.toeplitz(fr, 1.0, 0.5, M))).min() for M in range(1, 161)])
        d0 = seg_dist(0.0, 1.0, fr)
        print(f"  {tag:10s} {nm:10s} {v.min():.2e} at M = {np.argmin(v) + 1}; distance {d0:.2e}")
        if tag == "gold":
            ratio_min = min(ratio_min, v.min() / d0)
print(f"{time.time() - t0:.1f} s")
check_range("gold: smallest |eigenvalue| over its bound, both matrices, M = 1..160", ratio_min, lo=1 - 1e-9)

# %% [markdown]
# For gold the smallest eigenvalue of $[\![1/\varepsilon]\!]$ reaches the bound, $1.4\times10^{-3}$, at $M=150$, so $[\![1/\varepsilon]\!]^{-1}$ has a norm of up to about 700: the inverse rule is well defined, though not well conditioned. For the lossless metal the smallest $|\text{eigenvalue}|$ of $[\![1/\varepsilon]\!]$ falls to $1.3\times10^{-5}$ at $M=151$: at isolated truncations the inverse rule is nearly singular.

# %% [markdown]
# ## Summary
#
# - Li's rules hold as stated on test functions. With the wrong rule the coefficients converge slowly and the series converges at the jumps to a wrong value, $h-\Delta f\Delta g/8$, derived above from the Gibbs phenomenon of the two factors. With the right rule the coefficients converge as fast as those of the continuous product allow, super-exponentially for $e^{\cos2\pi x}$ (and exactly for a trigonometric polynomial, an identity).
# - For the dielectric grating of section 2 (H along the grooves), the four operators give eigenvalue errors with slope about $-3$ for II and $-1$ for the rest, between $M=20$ and 160, consistent with the advantage of II that Li's analysis explains; the reflected order of II converges as $M^{-2.0}$ at every residue of $M$ modulo 5, and the transmitted order's error depends on the residue (the grating's fill is 2/5; fitted slopes of $-2.1$ to $-2.8$ over $M=20$ to 160), so its rate is not established. For real $\varepsilon>0$ the Rayleigh-Ritz operator IL is among the slow ones: variational bounds come at the price of the $M^{-1}$ rate that the kink of the exact modes imposes on the Fourier basis. II lies above IL and gives no bound in either direction.
# - For a gold grating the correct formulation converges, at about $M^{-1.35}$ over $M=20\dots160$ and somewhat more slowly up to 320, and the others do not converge over $M\le160$. Glass in the same geometry has errors several hundred times smaller relative to $R_0$ (500 to 1100 at the even truncations from $M=40$ to 320, 190 to 920 at the odd ones from 41 to 321) and, at odd truncations, converges as $M^{-2.0}$ from $M=21$ to 321 where gold converges as about $M^{-1.3}$: the metal slows the convergence as well as enlarging the error (the even truncations of the table do not show rates, because the errors depend on the parity of $M$). All formulations produce some eigenvalues that are not modes of the structure; those of II, plotted at $M=40$, are localized at the walls.
# - With H along the grooves even the exact modal method converges slowly at large $M$, for the dielectric (against its own value at $M=640$) and for gold (against its value at $M=320$, good to about $10^{-6}$). A possible cause is the matching at interfaces that end in corners, where the field is singular; notebook 03 takes this up, though neither notebook tests it for the exact modal method.
#
# ## Caveats and open ends
#
# - One dielectric and one metallic geometry, each at one angle, plus one control. The slopes are fitted over $M=20\dots160$, or are local slopes up to $M=320$, and are not asymptotic statements. The errors of the half-filled gratings of section 3 depend on the parity of $M$, and those of the transmitted order of section 2 on $M$ modulo 5, so rates cannot be read off one class of truncations alone (the other classes are printed); section 2's table uses multiples of 5 only.
# - The references are the exact modal method at large $M$, whose own errors are estimated from three-point fits $v_\infty+CM^{-p}$ of their tails: for the dielectric of section 2 its transmitted order is compared with the exact modes at $M=640$, which lie $1.4\times10^{-9}$ above the fitted limit, and its reflected order with the fitted limit itself, which a second fit confirms to $10^{-11}$; $5\times10^{-11}$ for the glass control (two fits); about $10^{-6}$ for gold (notebook 03, with the exact modes followed to $M=960$, puts the $M=320$ value $7.2\times10^{-7}$ above the limit). Errors of the FMM below those are not resolved.
# - The certification of the complex zeros relies on the numerical winding number, computed for each strip with two samplings that must agree (and once for the box ten times as tall); it has no rigorous error bound, and on contours that are too long for the sampling it fails (shown above).
# - The interpretation of the inverse rule as a mixed method, and of the spurious eigenvalues as a consequence of the indefinite weight, are offered as readings and were not derived.
# - The tolerances of the checks were set with the results in view.
