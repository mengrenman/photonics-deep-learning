# %% [markdown]
# # Exact modes and Fourier modes of a lamellar grating
#
# Inside a lamellar grating the field is a sum of modes of the layer, each a Bloch function of $x$ times $e^{\pm i\gamma z}$. The Fourier modal method (FMM, also rigorous coupled-wave analysis) finds them as eigenvectors of a truncated matrix in the basis of diffraction orders. For a lamellar profile they can also be found exactly: along $x$ the layer is a one-dimensional periodic stack, and its Bloch modes are the roots of a Kronig-Penney dispersion relation. This "exact modal method" (EMM) of Botten and coworkers, and of Sheng, Stepleman and Sanda, still truncates, but only where the grating meets the homogeneous regions, and it gives a reference against which the FMM can be measured piece by piece.
#
# This notebook takes the easy polarization, $\mathbf E$ along the grooves, and a dielectric grating, and compares the FMM with the exact modes: first the modes themselves, then the efficiencies that the two sets of modes give with the same matching.
#
# ## What this notebook shows
#
# - The FMM for this polarization is the Rayleigh-Ritz method for a self-adjoint Sturm-Liouville operator in the Fourier basis. Its eigenvalues therefore lie below the exact ones and rise monotonically with the truncation, and at fixed index their error falls as $M^{-3}$, consistent with the smoothness of the exact modes. The relative error is smallest in the middle of the truncated spectrum and larger at its two ends, and the spread between the largest and the median grows with $M$.
# - With exact modes and the same matching, the transmitted zeroth order converges faster, about as $M^{-4}$ against $M^{-3}$, and is 15 to about 160 times more accurate at the same $M$ (for $M=5$ to 160; the ratio grows with $M$). Most of the FMM error in this grating therefore comes from its approximate modes. The two errors do not simply add, so this is a comparison and not a decomposition.
# - The FMM conserves energy to rounding (at most $4\times10^{-13}$ for $M$ up to 320) at every truncation tested, because the truncated problem is itself lossless; the EMM does not, and its energy defect falls with the truncation, faster than its error. An energy-balance check therefore cannot detect a lack of convergence of a lossless FMM calculation.
#
# ## Conventions
#
# Time dependence $e^{-i\omega t}$; lengths in free-space wavelengths, $\lambda_0=1$, $k_0=2\pi$. The grating is periodic along $x$ with period $\Lambda$, its grooves run along $y$, and the layers are stacked along $z$, with light incident from the cover ($z<0$) in the $xz$ plane, $k_{x0}=k_0\sqrt{\varepsilon_a}\sin\theta$. Orders $m=-M\dots M$ have $k_{x,m}=k_{x0}+2\pi m/\Lambda$.
#
# Polarizations are named as in `notebooks/omega_d`: s has $\mathbf E$ along the grooves ($u=E_y$), p has $\mathbf H$ along the grooves ($u=H_y$). The grating literature calls them TE and TM. (The project's `docs/DESIGN.md` calls the $E$-along-the-invariant-axis case TM, the opposite convention, which is why the letters s and p are used.) This notebook is about s; notebook 02 is about p. References are listed in the folder's README.

# %%
SETUP

# %%
import sys, pathlib, time, warnings
sys.path.insert(0, str(pathlib.Path.cwd()))          # fmm.py sits next to this notebook
import fmm

warnings.filterwarnings("ignore", category=RuntimeWarning)
K0 = fmm.K0
EPS_A, EPS_R, EPS_G, EPS_B = 1.0, 2.25, 1.0, 2.25     # air cover, glass ridges, air grooves, glass substrate
FILL, PERIOD, DEPTH = 0.4, 1.3, 0.8
BETA0 = np.sin(np.radians(10))
POL = "s"
print(f"period {PERIOD}, fill {FILL}, depth {DEPTH} (wavelengths); incidence 10 degrees from air; "
      f"propagating orders in the cover: {np.sum(np.abs(fmm.kx_orders(BETA0, PERIOD, 5)) < K0)}, in the substrate: "
      f"{np.sum(np.abs(fmm.kx_orders(BETA0, PERIOD, 5)) < 1.5 * K0)}")

# %% [markdown]
# ## 1. Two ways to the modes of the layer
#
# A mode of the grating layer is $u=X(x)\,e^{i\gamma z}$ with
#
# $$X''+\big(k_0^2\varepsilon(x)-\lambda\big)X=0,\qquad \lambda=\gamma^2,\qquad X(x+\Lambda)=e^{ik_{x0}\Lambda}X(x),$$
#
# with $X$ and $X'$ continuous at the walls of the ridge.
#
# **Exact.** In each region the equation has constant coefficients. The transfer matrix over one period, ridge then groove, has determinant one, and the Bloch condition is the Kronig-Penney relation
#
# $$D(\lambda)=\cos\kappa_1w_1\cos\kappa_2w_2-\tfrac12\Big(\tfrac{\kappa_1}{\kappa_2}+\tfrac{\kappa_2}{\kappa_1}\Big)\sin\kappa_1w_1\sin\kappa_2w_2-\cos k_{x0}\Lambda=0,\qquad\kappa_j^2=k_0^2\varepsilon_j-\lambda,$$
#
# with $w_1=f\Lambda$ and $w_2=(1-f)\Lambda$ the widths. $D$ is an entire function of $\lambda$. For a lossless dielectric the operator is self-adjoint and bounded above by $k_0^2\max\varepsilon$, so the roots are real; `fmm.real_modes` brackets them by the sign changes of $D$ on a fine grid in $t=\sqrt{k_0^2\max\varepsilon-\lambda}$ and refines each one. (It refuses incidence angles at which $k_{x0}\Lambda$ is a multiple of $\pi$, where roots can be double.) The mode itself is written in each region as $a\,e^{i\kappa s}+b\,e^{i\kappa(w-s)}$, two exponentials bounded by one, with the four amplitudes from the null vector of the continuity and Bloch conditions; its Fourier coefficients follow in closed form.
#
# **Fourier.** With $u=\sum_mu_m(z)e^{ik_{x,m}x}$, the same equation becomes $u''=-Au$ with
#
# $$A=k_0^2[\![\varepsilon]\!]-K_x^2,$$
#
# where $[\![\varepsilon]\!]$ is the Toeplitz matrix of the Fourier coefficients of $\varepsilon(x)$ and $K_x=\mathrm{diag}(k_{x,m})$. The FMM takes the eigenvalues of $A$, truncated to $|m|\le M$, as the $\lambda$.
#
# The checks below. With no grating (fill 1) the FMM eigenvalues are the exact $k_0^2\varepsilon-k_{x,m}^2$. $D$, scaled to be of order one, vanishes at the roots and is of order one halfway between them. The Fourier coefficients of three exact modes from the bounded construction agree with sums on 65536 points of the same modes built another way, by carrying $(X,X')$ across the period with cosines and sines; the two constructions share only their inputs (the permittivities and widths, the Bloch phase and the continuity conditions). At $M=160$, the number of FMM eigenvalues above each of the $2M+1$ largest exact roots equals its index plus one, so no root is missing. With fill 1 the grating code reproduces the Airy formula of a slab.

# %%
lam_uniform = fmm.fmm_modes(EPS_R, EPS_G, 1.0, PERIOD, BETA0, 6, POL)[1]
expect = np.sort(K0 ** 2 * EPS_R - fmm.kx_orders(BETA0, PERIOD, 6) ** 2)[::-1]
check("fill 1: FMM eigenvalues against k0^2 eps - kx^2, relative", np.abs(lam_uniform - expect).max() / np.abs(expect).max(), 1e-14)

N_EXACT = 2 * 640 + 1
t0 = time.time()
lams = fmm.real_modes(EPS_R, EPS_G, FILL, PERIOD, BETA0, N_EXACT, POL)
print(f"{N_EXACT} exact eigenvalues in {time.time() - t0:.1f} s; the five largest: {np.round(lams[:5], 6)}")
Dfun = lambda l: abs(fmm.dispersion(l, EPS_R, EPS_G, FILL, PERIOD, BETA0, POL))
check("largest |D| (scaled) at the 1281 exact roots", max(Dfun(l) for l in lams), 1e-11)
mid = min(Dfun(0.5 * (lams[k] + lams[k + 1])) for k in range(200))
print(f"smallest |D| (scaled) halfway between consecutive roots, first 200 intervals: {mid:.2f}")
assert mid > 0.01


def mode_on_grid(lam, n):
    """The exact transverse mode at n equally spaced points of one period, starting at the left wall
    of the ridge, by carrying (X, X') across the regions with cosines and sines: a construction
    independent of the bounded one used by fmm.exact_mode_fourier."""
    w1 = FILL * PERIOD
    x = -w1 / 2 + PERIOD * np.arange(n) / n
    Mo = fmm.monodromy(lam, EPS_R, EPS_G, FILL, PERIOD, POL)
    psi = np.array([Mo[1], np.exp(1j * K0 * BETA0 * PERIOD) - Mo[0]])     # (X, X') at the left wall
    psi = psi / np.linalg.norm(psi)
    X = np.zeros(n, complex)
    for eps_j, start, width in ((EPS_R, -w1 / 2, w1), (EPS_G, w1 / 2, PERIOD - w1)):
        k = fmm.sqrt_branch(K0 ** 2 * eps_j - lam)
        sel = (x >= start - 1e-12) & (x < start + width - 1e-12)
        s = x[sel] - start
        X[sel] = np.cos(k * s) * psi[0] + np.sin(k * s) / k * psi[1]
        psi = np.array([np.cos(k * width) * psi[0] + np.sin(k * width) / k * psi[1],    # carry to the next wall
                        -k * np.sin(k * width) * psi[0] + np.cos(k * width) * psi[1]])
    return x, X


worst = 0.0
n = 2 ** 16
for i in (0, 3, 17):
    x, X = mode_on_grid(lams[i], n)
    kxm = fmm.kx_orders(BETA0, PERIOD, 10)
    c_sum = (np.exp(-1j * np.outer(kxm, x)) @ X) / n                 # Riemann sums of (1/period) int X exp(-i kx_m x)
    X_an, _ = fmm.exact_mode_fourier(lams[i], EPS_R, EPS_G, FILL, PERIOD, BETA0, 10, POL)
    j = np.argmax(np.abs(X_an))
    worst = max(worst, np.abs(X_an - X_an[j] / c_sum[j] * c_sum).max() / np.abs(X_an).max())
check("Fourier coefficients of three exact modes: bounded construction against sums of the cos/sin construction", worst, 1e-12)

lam_big = fmm.fmm_modes(EPS_R, EPS_G, FILL, PERIOD, BETA0, 160, POL)[1].real
counts = [np.sum(lam_big > lams[k] - 1e-6 * abs(lams[k]) - 1e-9) - (k + 1) for k in range(321)]
print("at M = 160, (number of FMM eigenvalues above exact root k) - (k + 1), for every k = 0..320: all zero:", not any(counts))
assert not any(counts)


def airy(eps, d):
    qa, q, qb = [fmm.sqrt_branch(K0 ** 2 * e - (K0 * BETA0) ** 2) for e in (EPS_A, eps, EPS_B)]
    r1, r2 = (qa - q) / (qa + q), (q - qb) / (q + qb)
    p = np.exp(1j * q * d)
    return abs((r1 + r2 * p * p) / (1 + r1 * r2 * p * p)) ** 2


S, (Re, Tr), _ = fmm.grating(EPS_A, EPS_R, EPS_G, EPS_B, 1.0, PERIOD, DEPTH, BETA0, 8, POL)
check("fill 1: zeroth-order reflection of the grating code against the Airy formula", abs(Re[8] - airy(EPS_R, DEPTH)), 1e-14)

# %% [markdown]
# The function whose roots are the modes, and where the FMM puts them for a small truncation. The vertical scale is $\mathrm{arsinh}$ of $D$, so that its oscillation is visible over the whole range.

# %%
M_SHOW = 5
lam_f5 = fmm.fmm_modes(EPS_R, EPS_G, FILL, PERIOD, BETA0, M_SHOW, POL)[1].real
grid = np.linspace(lams[14] - 20, lams[0] + 15, 6000)
Dg = np.array([fmm.dispersion(l, EPS_R, EPS_G, FILL, PERIOD, BETA0, POL, scaled=False).real for l in grid])

fig, ax = plt.subplots(figsize=(10.5, 3.6))
ax.plot(grid, np.arcsinh(Dg), color=CAT[0], lw=1.2, label=r"$D(\lambda)$ (arsinh scale)")
ax.axhline(0, color=AXIS, lw=0.8)
ax.plot(lams[:15], np.zeros(15), "o", ms=6, mfc="none", mec=INK, label="exact modes")
ax.plot(lam_f5, np.zeros(len(lam_f5)), "x", ms=7, color=CAT[1], mew=1.6, label=f"FMM, $M={M_SHOW}$ ({2 * M_SHOW + 1} eigenvalues)")
ax.set(xlabel=r"$\lambda=\gamma^2$", ylabel=r"$\mathrm{arsinh}\,D$", xlim=(grid[0], grid[-1]), title="Kronig-Penney function of the grating layer, and its roots")
ax.legend(loc="lower left", fontsize=8, ncol=3)
plt.show()

# %% [markdown]
# With eleven orders all eleven FMM eigenvalues already sit on exact roots to the eye, including the most evanescent ones. Section 2 measures how close.

# %% [markdown]
# ## 2. The Fourier eigenvalues are Ritz values
#
# For this polarization, and for any real permittivity profile, the truncated matrix is exactly what the Rayleigh-Ritz method gives in the space $V_M$ spanned by $e^{ik_{x,m}x}$, $|m|\le M$: for $X=\sum c_me^{ik_{x,m}x}$,
#
# $$\frac1\Lambda\int_0^\Lambda\big(k_0^2\varepsilon|X|^2-|X'|^2\big)dx=c^\dagger\big(k_0^2[\![\varepsilon]\!]-K_x^2\big)c .$$
#
# The operator is self-adjoint with eigenvalues bounded above, so the min-max theorem gives three predictions. The $n$-th largest FMM eigenvalue is a lower bound for the $n$-th largest exact one; it rises monotonically with $M$, because the spaces $V_M$ are nested; and its error is of the order of the squared distance, in the norm of $\int(|X|^2+|X'|^2)$, from the exact mode to $V_M$. The exact modes are $C^1$ with a jump of $X''$ at the walls, so their Fourier coefficients fall as $m^{-3}$, the squared distance as $\sum_{|m|>M}m^2m^{-6}$, and the eigenvalue error, at fixed index, as $M^{-3}$. This is the standard a-priori estimate, used here as an expectation; the slopes below are measured.
#
# The bounds are checked as signed margins $\lambda_n-\lambda_n^{(M)}$, which must not be negative beyond the rounding of the eigenvalue solver, about $\epsilon\|A\|$.

# %%
Ms = [5, 10, 20, 40, 80, 160]
ops = {M: fmm.fmm_operator(EPS_R, EPS_G, FILL, PERIOD, BETA0, M, POL)[0] for M in Ms}
check("A - A^H, largest entry relative to the largest entry of A, all M", max(np.abs(A - A.conj().T).max() / np.abs(A).max() for A in ops.values()), 1e-15)
lam_f = {M: np.sort(np.linalg.eigvalsh(ops[M]))[::-1] for M in Ms}
EPS = np.finfo(float).eps
print("   M   smallest margin lam_exact - lam_FMM   smallest rise from the previous M   rounding scale eps*|A|")
ok = True
for i, M in enumerate(Ms):
    margin = (lams[:2 * M + 1] - lam_f[M]).min()
    rise = (lam_f[M][:2 * Ms[i - 1] + 1] - lam_f[Ms[i - 1]]).min() if i else np.nan
    scale = EPS * np.abs(ops[M]).max()
    ok &= margin > -10 * scale and (i == 0 or rise > -10 * scale)
    print(f"{M:4d} {margin:28.2e} {rise:36.2e} {scale:30.1e}")
print("all margins and rises above -10 eps |A|:", ok)
assert ok
lam_eig = np.sort(fmm.fmm_modes(EPS_R, EPS_G, FILL, PERIOD, BETA0, 160, POL)[1].real)[::-1]
d_eig = np.abs(lam_eig - lam_f[160]).max()
print(f"M = 160: eigenvalues as the grating code gets them (eig, imaginary parts below 1e-11 |lam| dropped) against eigvalsh: largest difference {d_eig:.1e}")
check_range("that difference over the smallest margin at M = 160", d_eig / (lams[:321] - lam_f[160]).min(), hi=0.1)

err5 = np.array([[abs(lam_f[M][k] - lams[k]) for M in Ms] for k in range(5)])
slopes5 = [np.polyfit(np.log(Ms[2:]), np.log(err5[k][2:]), 1)[0] for k in range(5)]
print("slope of log(error) against log M for M = 20..160, for each of the five largest eigenvalues:", " ".join(f"{s_:.2f}" for s_ in slopes5))
check("largest deviation of those five slopes from -3", max(abs(s_ + 3) for s_ in slopes5), 0.1)

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
ax = axes[0]
for M, c in zip(Ms[1:], CAT):
    n = np.arange(2 * M + 1)
    ax.semilogy(n / (2 * M + 1), np.abs(lam_f[M] - lams[:2 * M + 1]) / np.abs(lams[:2 * M + 1]), color=c, label=f"$M={M}$")
ax.set(xlabel=r"index of the eigenvalue $n$, divided by $2M+1$", ylabel=r"$|\lambda_n^{(M)}-\lambda_n|/|\lambda_n|$", ylim=(1e-14, 10),
       title="Relative error across the truncated spectrum")
ax.legend(loc="upper center", fontsize=8, ncol=3)
ax = axes[1]
for k, c in zip(range(5), CAT):
    ax.loglog(Ms, err5[k], "o-", ms=4, color=c, lw=1.0, label=f"$n={k}$")
ax.loglog(Ms, err5.max(axis=0)[2] * (np.array(Ms) / Ms[2]) ** -3.0, color=INK2, lw=0.8, ls=":", label=r"$\propto M^{-3}$")
ax.set(xlabel="truncation $M$", ylabel=r"$|\lambda_n^{(M)}-\lambda_n|$", title="The five largest eigenvalues")
ax.legend(fontsize=8, ncol=2)
plt.show()

print("relative eigenvalue error: median over the spectrum, largest, and their ratio:")
for M in Ms:
    rel = np.abs(lam_f[M] - lams[:2 * M + 1]) / np.abs(lams[:2 * M + 1])
    print(f"  M = {M:3d}: median {np.median(rel):.1e}, largest {rel.max():.1e} (at index {np.argmax(rel)} of {2 * M + 1}), ratio {rel.max() / np.median(rel):.0f}")

Xhi = [fmm.exact_mode_fourier(lams[k], EPS_R, EPS_G, FILL, PERIOD, BETA0, 400, POL)[0] for k in (5, 10, 20, 40, 80)]
share = [np.sort(np.abs(c) ** 2)[-2:].sum() / (np.abs(c) ** 2).sum() for c in Xhi]
print("share of the power of exact modes n = 5, 10, 20, 40, 80 in their two largest Fourier coefficients:", " ".join(f"{v:.3f}" for v in share))

# %% [markdown]
# The left panel shows the relative error over the truncated spectrum. It is smallest in the middle, larger for the first few eigenvalues (whose $|\lambda|$ is small) and largest in the last few percent, the eigenvalues whose transverse oscillation is as fast as the highest order kept. The spread between the largest and the median grows with $M$ (the ratios printed above). At a fixed position in the spectrum the relative error falls by a factor of about 30 for each doubling of $M$ (the medians); since $|\lambda|$ there grows as $M^2$, that is again an absolute error of order $M^{-3}$. The largest relative error, at the top of the spectrum, falls only by about 8 per doubling. With an index ratio of 1.5 ($\varepsilon=2.25$ against 1) the high-order modes are close to single plane waves; the printed shares show that their two largest Fourier coefficients carry nearly all of their power, and that is why the truncation spoils only the last few of them.
#
# The first and the last transverse mode at $M=10$, exact and from the FMM.

# %%
M_F = 10
Mod, lam10 = fmm.fmm_modes(EPS_R, EPS_G, FILL, PERIOD, BETA0, M_F, POL)
xs = np.linspace(-FILL * PERIOD / 2, PERIOD - FILL * PERIOD / 2, 2001, endpoint=False)
kx = fmm.kx_orders(BETA0, PERIOD, M_F)
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
for ax, idx in zip(axes, (0, 2 * M_F)):
    xg, Xe = mode_on_grid(lams[idx], len(xs))
    Xf = np.exp(1j * np.outer(xg, kx)) @ Mod.Fp[:2 * M_F + 1, idx]
    ph = Xe[len(xs) // 4] / Xf[len(xs) // 4]
    Xf, Xe = Xf * ph / np.abs(Xe).max(), Xe / np.abs(Xe).max()
    ax.plot(xg, Xe.real, color=INK, lw=2.0, label="exact mode, Re")
    ax.plot(xg, Xf.real, color=CAT[1], ls="--", label="FMM, Re")
    for xw in (-FILL * PERIOD / 2, FILL * PERIOD / 2):
        ax.axvline(xw, color=GRID, lw=0.9, zorder=0)
    ax.set(xlabel=r"$x/\lambda_0$ (walls of the ridge at the gray lines)", title=f"mode {idx}: exact $\\lambda$ = {lams[idx]:.4g}, FMM $\\lambda$ = {lam10[idx].real:.4g}")
    ax.legend(fontsize=8, loc="lower right")
axes[0].set_ylabel("transverse mode $X(x)$, normalized")
plt.show()

# %% [markdown]
# ## 3. Efficiencies: the same matching with two sets of modes
#
# Both methods then do the same thing. The field in the layer is expanded in its modes, the fields in the cover and the substrate in plane waves, and the tangential fields $E_y$ and $H_x\propto\partial_zE_y$ are matched at the two interfaces in the Fourier basis, order by order for $|m|\le M$. The layers are joined by scattering matrices, as in `notebooks/omega_d`. The FMM uses its own $2M+1$ modes; the EMM uses the $2M+1$ exact modes with the largest $\lambda$, with their exact Fourier coefficients. The EMM error is that of the matching and of keeping only $2M+1$ modes; at equal $M$ the FMM has the same matching and approximate modes.
#
# Reference: the EMM with $M=640$; its change from $M=320$ is printed. The FMM is also run at $M=320$, to see that it approaches the same limit. The quantity is the transmitted zeroth-order efficiency.

# %%
Ms_e = [5, 10, 20, 40, 80, 160, 320]
t0 = time.time()
out = {"emm": [], "fmm": []}
for M in Ms_e:
    out["emm"].append(fmm.grating(EPS_A, EPS_R, EPS_G, EPS_B, FILL, PERIOD, DEPTH, BETA0, M, POL, method="emm", lams=lams)[1])
    out["fmm"].append(fmm.grating(EPS_A, EPS_R, EPS_G, EPS_B, FILL, PERIOD, DEPTH, BETA0, M, POL)[1])
ref_out = fmm.grating(EPS_A, EPS_R, EPS_G, EPS_B, FILL, PERIOD, DEPTH, BETA0, 640, POL, method="emm", lams=lams)[1]
print(f"{time.time() - t0:.1f} s")
T0 = {k: np.array([Tr[M] for (Re, Tr), M in zip(v, Ms_e)]) for k, v in out.items()}
T_ref = ref_out[1][640]
print(f"reference: transmitted order 0 = {T_ref:.13f}; change of the EMM value from M = 320 to 640: {abs(T_ref - T0['emm'][-1]):.1e}")
err = {k: np.abs(v - T_ref) for k, v in T0.items()}
bal = {k: np.array([abs(Re.sum() + Tr.sum() - 1) for Re, Tr in v]) for k, v in out.items()}

print("   M     error of T0: EMM     FMM     FMM / EMM")
for i, M in enumerate(Ms_e):
    print(f"{M:4d} {err['emm'][i]:16.1e} {err['fmm'][i]:9.1e} {err['fmm'][i] / err['emm'][i]:9.1f}")
sl_e = np.polyfit(np.log(Ms_e[2:6]), np.log(err["emm"][2:6]), 1)[0]
sl_f = np.polyfit(np.log(Ms_e[2:]), np.log(err["fmm"][2:]), 1)[0]
print(f"slopes of log(error) against log M: EMM {sl_e:.2f} (M = 20..160), FMM {sl_f:.2f} (M = 20..320)")
check("FMM: slope of the error of T0, M = 20..320", sl_f, 0.15, -3.0)
check("EMM: slope of the error of T0, M = 20..160", sl_e, 0.2, -4.0)
ratios = err["fmm"][:6] / err["emm"][:6]
check_range("smallest ratio FMM error / EMM error, M = 5..160", min(ratios), lo=15.0)

# %% [markdown]
# The EMM error falls about as $M^{-4}$ and the FMM error as $M^{-3}$, and the FMM keeps converging to the same reference up to $M=320$. At equal $M$ the FMM error is 15 to about 160 times the EMM error for $M=5$ to 160 (the ratios printed). At $M=320$ the EMM error is by construction the change of the reference, a lower bound of its true error, so the ratio there is only indicative. If the matching error were the same in both methods and the errors simply added, the share of the FMM error due to its approximate modes would be $1-\mathrm{EMM}/\mathrm{FMM}$, from 94% to more than 99%. The errors need not add, so take this as a reading of the table rather than a measurement.

# %% [markdown]
# ## 4. Energy balance is not a convergence test for the FMM
#
# For a lossless grating, $\sum_m(R_m+T_m)=1$. The right panel below plots its defect next to the errors of the left panel.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
ax = axes[0]
ax.loglog(Ms_e, err["emm"], "o-", color=CAT[0], label="exact modes (EMM)")
ax.loglog(Ms_e, err["fmm"], "s-", color=CAT[1], label="Fourier modes (FMM)")
ax.loglog(Ms_e, err["fmm"][2] * (np.array(Ms_e) / Ms_e[2]) ** -3.0, color=INK2, lw=0.8, ls=":", label=r"$\propto M^{-3}$")
ax.loglog(Ms_e, err["emm"][2] * (np.array(Ms_e) / Ms_e[2]) ** -4.0, color=INK2, lw=0.8, ls="--", label=r"$\propto M^{-4}$")
ax.set(xlabel="truncation $M$", ylabel="error of $T_0$, or energy defect", ylim=(1e-17, 1e-1), title="Error of the transmitted zeroth order")
ax.legend(fontsize=8, loc="lower left")
ax = axes[1]
ax.loglog(Ms_e, np.maximum(bal["emm"], 1e-17), "o-", color=CAT[0], label="EMM")
ax.loglog(Ms_e, np.maximum(bal["fmm"], 1e-17), "s-", color=CAT[1], label="FMM")
ax.set(xlabel="truncation $M$", title=r"Energy defect $|\sum_m(R_m+T_m)-1|$")
ax.legend(fontsize=8, loc="lower left")
plt.show()

print("FMM energy defect, M = 5..320:", " ".join(f"{b:.0e}" for b in bal["fmm"]))
check("largest energy defect of the FMM, M = 5..320", bal["fmm"].max(), 1e-12)
ratio = bal["emm"][:6] / err["emm"][:6]
print("EMM energy defect divided by its error of T0, M = 5..160:", " ".join(f"{r:.2g}" for r in ratio))
assert bal["emm"][0] > 1e3 * bal["fmm"].max() and np.all(np.diff(bal["emm"][:5]) < 0)

# %% [markdown]
# The FMM is exact for a slightly different problem. With real permittivities everywhere, the layer equations $\partial_zu=Pv$, $\partial_zv=-Ru$ have Hermitian $P$ and $R$ in every layer (here $P=1$ and $R=A$), and continuity of $u$ and $v$ conserves the flux of the truncated fields, so the scattering matrix of the truncated problem is unitary in the flux norm whatever $M$ is. The same argument applies to every factorization rule of notebook 02 with real permittivities, the slow ones included, since all of them give Hermitian $P$ and $R$; notebook 02 prints the defect for its four formulations. The FMM efficiencies are wrong by the amounts in the left panel and still add up to one, with a defect at the rounding level, at most $4\times10^{-13}$ for $M$ up to 320, tending to grow with $M$ but not monotonically (printed above). The EMM pairs exact modes with truncated matching, which is not the exact solution of any lossless problem, and it does show an energy defect. The defect falls faster than the error, though (the ratio printed above falls from 1.7 to about 0.02, and at $M=160$ the defect is near rounding), so even there it is a sign of truncation and not a measure of it. With absorption $R+T$ falls short of one by the absorbed power, so the plain defect no longer tests either calculation unless the absorbed power is computed independently.

# %% [markdown]
# ## Summary
#
# - For E along the grooves, and real permittivities, the FMM is the Rayleigh-Ritz method in the Fourier basis. Its eigenvalues are lower bounds that rise with $M$, with an error $M^{-3}$ at fixed index, consistent with the $C^1$ smoothness of the exact modes. The relative error is smallest in the middle of the truncated spectrum, and the spread grows with $M$.
# - With the same matching, exact modes make the transmitted zeroth order 15 to about 160 times more accurate at equal $M$ (for $M=5$ to 160) and converge about as $M^{-4}$ instead of $M^{-3}$; most of the FMM error in this grating comes from its approximate modes.
# - Energy balance holds in the FMM to rounding at every truncation (at most $4\times10^{-13}$ here), for any factorization rule with real permittivities (notebook 02 prints its four), and cannot detect a lack of convergence; in the EMM it fails by an amount that falls with the truncation, faster than the error itself.
#
# ## Caveats and open ends
#
# - One dielectric grating, one angle, one polarization, one efficiency. Notebook 02 does the other polarization and a metal.
# - The EMM reference at $M=640$ is itself truncated; its change from $M=320$ is printed and is below every error used up to $M=160$, including the EMM error there; the EMM entry at $M=320$ equals that change by construction and is only a lower bound of its error.
# - The $M^{-3}$ argument is the standard a-priori estimate for Ritz eigenvalues and is not proved here; the slopes are measured. The rates for efficiencies have no such estimate behind them, and are measured too. The tolerances of the slope checks were set with the results in view.
# - The matching in both methods uses Fourier test functions. Matching with the exact modes as test functions (Galerkin in the grating basis) is the other common choice and was not tried.
