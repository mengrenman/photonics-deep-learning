# %% [markdown]
# # Corners, metals and adaptive spatial resolution
#
# Notebook 02 ended with a gold grating for which even the correct factorization converges only as about $M^{-1.35}$ over $M=20\dots160$, and more slowly, about $M^{-1.1}$, up to 320, and the exact modal method slowly too. Both truncate a Fourier series of the field along an interface that ends in corners, and at a corner the field can be singular. This notebook measures how singular, shows what that and the skin depth of the metal do to the convergence in each polarization, and tries the standard remedy, a change of the coordinate along $x$ that puts more Fourier resolution near the walls (adaptive spatial resolution, Granet 1999).
#
# ## What this notebook shows
#
# - The quasi-static field at a $90^\circ$ corner goes as $r^{\nu-1}$ with $\nu$ from a transcendental equation. When the ridge and the substrate are of one material and the groove and the cover of another, the top of a ridge and the bottom of a groove have the same $\nu$; for gold $\nu\approx0.65$, and for dielectrics it lies between $2/3$ and 1. At the top of a ridge $\nu$ tends to the $2/3$ of a perfect conductor as $|\varepsilon|$ grows; at the bottom of a groove the singular mode lives on both sides of the walls, and the perfect-conductor limit has no singular field there. With E along the grooves there is no such singularity.
# - With E along the grooves the gold grating converges as $M^{-3}$, but only after a long stretch where the Fourier series cannot follow the field near the metal. Stretching the coordinate removes most of that stretch: at $M=40$ the error falls by more than five orders of magnitude.
# - With H along the grooves, for this half-filled grating, the error of the stretched coordinate is not monotone in $M$ and depends on its parity, and no rate was established for it or for the plain FMM. At $\eta=0.98$ the gain over the plain FMM, 6 at $M=5$ and 56 to 188 at the table's truncations $M=10$, 20, 40, 80 and 160, is 50 to 161 over every $M$ from 20 to 60 (40 to 317 from $M=10$, the 317 next to a zero crossing of the even error), and over $M=200$ to 321 it moves by 3 percent at even and 2 percent at odd truncations, where the two-point slopes of the plain FMM and of $\eta=0.98$, taken end to end, agree within 0.03. At $M=80$ the gain is 0.95 to 1.19 times $(1-\eta)^{-2\nu}$, with the corner exponent $\nu$ of section 1, for seven $\eta$ from 0.5 to 0.999; this holds for one metal, at the truncation $M=80$ (and, at $\eta=0.98$, at the odd truncations 201 to 321), and the dielectric grating of section 2 does not follow it. Pushed closer to its limit the stretch keeps paying: at $\eta=0.999$ the error at $M=80$ is about $8.5\times10^{-8}$, some 7500 times below the plain FMM's (7400 to 9400 over five quadratures, 6700 to 8200 under rounding-level changes of the input). At $\eta=1$ the formulation for E along the grooves is not defined; the one for H along the grooves falls steeply at small $M$ (at even truncations), alternates with the parity of $M$, and loses digits to the rounding of its eigenvalue solve at the larger truncations scanned.
#
# ## Conventions
#
# As in notebooks 01 and 02. The gold grating is that of notebook 02: $\varepsilon=(0.22+6.71i)^2$, gold ridges on a gold substrate in air, period and depth one wavelength, half filled, incidence $30^\circ$ from air. References are listed in the folder's README.

# %%
SETUP

# %%
import sys, pathlib, time, warnings, itertools
from scipy.optimize import brentq
sys.path.insert(0, str(pathlib.Path.cwd()))          # fmm.py sits next to this notebook
import fmm

warnings.filterwarnings("ignore", category=RuntimeWarning)
K0 = fmm.K0
EPS_M = (0.22 + 6.71j) ** 2
G = dict(eps_a=1.0, eps_r=EPS_M, eps_g=1.0, eps_b=EPS_M, fill=0.5, period=1.0, depth=1.0, beta0=0.5)


def tail(Ms3, v3):
    """Fit v(M) = v_inf + C M^-p through three points; returns (p, v_inf). Needs a monotone tail."""
    (M1, M2, M3), (v1, v2, v3_) = Ms3, v3
    ratio = (v1 - v2) / (v2 - v3_)
    p = brentq(lambda p: (M1 ** -p - M2 ** -p) / (M2 ** -p - M3 ** -p) - ratio, 0.05, 20.0)
    C = (v2 - v3_) / (M2 ** -p - M3 ** -p)
    return p, v3_ - C * M3 ** -p


def zeros_in(f, corners):
    """Winding number with two initial samplings of the contour; nan unless they agree."""
    a, b = fmm.winding_number(f, corners), fmm.winding_number(f, corners, n_init=4097)
    return a if np.isfinite(a) and np.isfinite(b) and abs(a - b) < 1e-6 else np.nan

# %% [markdown]
# ## 1. The singularity at a corner
#
# Near the tip of a wedge of opening angle $\alpha$ and permittivity $\varepsilon_{\rm in}$ in a medium $\varepsilon_{\rm out}$, the field with H along the edge is, to leading order, electrostatic: $\mathbf E=-\nabla\phi$ with $\nabla\cdot(\varepsilon\nabla\phi)=0$. Separating $\phi=r^\nu f(\theta)$, with $\phi$ and $\varepsilon\,\partial_\theta\phi$ continuous on the faces, gives for the field even about the bisector
#
# $$\varepsilon_{\rm in}\sin\tfrac{\nu\alpha}2\cos\nu\big(\pi-\tfrac\alpha2\big)+\varepsilon_{\rm out}\cos\tfrac{\nu\alpha}2\sin\nu\big(\pi-\tfrac\alpha2\big)=0,$$
#
# and, for the odd field, the same with the two permittivities exchanged. The smallest root with $0<\mathrm{Re}\,\nu<1$ gives $|\mathbf E|\sim r^{\nu-1}$, which is infinite at the tip. A lamellar grating whose ridge and substrate are of one material and whose groove and cover are of another has two kinds of corner: the top of a ridge, a $90^\circ$ wedge of ridge material in the cover material, and the bottom of a groove, a $90^\circ$ wedge of the cover material in the ridge material. Exchanging the two materials at the same opening turns the even condition into the odd one, so the even field at the top of a ridge and the odd field at the bottom of a groove have exactly the same exponent. (If the substrate differed from the ridge, the bottom corner would join three materials and is not covered here.) With E along the edge, the leading terms of $E_y$ and $\partial_nE_y$ are both continuous and the permittivity does not enter, so there is no singular exponent below one.
#
# Checks: the large-$|\varepsilon|$ limit must approach the $2/3$ of a perfect conductor (field outside a $90^\circ$ conducting edge $\sim r^{-1/3}$); and for the gold exponent, the angular functions built on both sides must satisfy the two continuity conditions, which tests the root independently of the form of the equation.

# %%
print("   ridge eps            top of ridge (even field)    bottom of groove (odd field)")
nus = {}
for e in (1.5 ** 2, 6.0, 12.0, 30.0, -1e5, EPS_M):
    r = fmm.wedge_exponents(e, 1.0, np.pi / 2)["even"]           # ridge-material wedge (90 degrees) in air
    g = fmm.wedge_exponents(1.0, e, np.pi / 2)["odd"]            # air wedge (90 degrees) in ridge material
    nus[e] = (r[0], g[0])
    print(f"{str(np.round(e, 3)):22s} {str(np.round(r[0], 4)):28s} {str(np.round(g[0], 4))}")
check("near-perfect conductor, exponent of the ridge corner, against 2/3", abs(nus[-1e5][0]), 1e-4, 2 / 3)
print("the two corners give identical exponents for every eps above:", all(a == b for a, b in nus.values()))

nu = nus[EPS_M][0]
a2 = np.pi / 4                                                  # half the opening
B = np.cos(nu * a2) / np.cos(nu * (np.pi - a2))                  # outside: B cos(nu (pi - theta)), potential continuous
flux_in, flux_out = -EPS_M * nu * np.sin(nu * a2), 1.0 * B * nu * np.sin(nu * (np.pi - a2))
check("gold, top of ridge: continuity of eps d(phi)/d(theta) at the face, relative residual", abs(flux_in - flux_out) / abs(flux_in), 1e-12)
print(f"gold: the field at the corners goes as r^({nu.real - 1:.3f})")

# the singular mode at the bottom of a groove: how it is shared between air (90 degrees) and metal (270 degrees)
for e in (EPS_M, -1e5):
    v = fmm.wedge_exponents(1.0, e, np.pi / 2)["odd"][0]
    th_in = np.linspace(-a2, a2, 4001)
    th_out = np.linspace(a2, 2 * np.pi - a2, 12001)
    Bo = np.sin(v * a2) / np.sin(v * (np.pi - a2))               # odd: sin(nu theta) inside, Bo sin(nu (pi - theta)) outside
    f_in, df_in = np.sin(v * th_in), v * np.cos(v * th_in)
    f_out, df_out = Bo * np.sin(v * (np.pi - th_out)), -Bo * v * np.cos(v * (np.pi - th_out))
    E_in = np.sqrt(np.abs(v * f_in) ** 2 + np.abs(df_in) ** 2)   # |E| r^(1 - nu) as a function of the angle
    E_out = np.sqrt(np.abs(v * f_out) ** 2 + np.abs(df_out) ** 2)
    share = np.trapezoid(E_out ** 2, th_out) / (np.trapezoid(E_in ** 2, th_in) + np.trapezoid(E_out ** 2, th_out))
    print(f"bottom of groove, eps = {np.round(e, 2)}: |E| in the metal / |E| in the air, over all angles: {E_out.min() / E_in.max():.3f} to {E_out.max() / E_in.min():.3f}; "
          f"share of the angular integral of |E|^2 in the metal: {share:.4f}")
check("bottom of groove, eps = -1e5: share of the angular integral of |E|^2 in the metal against 3/7", share, 1e-3, 3 / 7)

# %% [markdown]
# The corners of the gold grating carry a field that diverges as printed; at the top of a ridge this is nearly as strong a divergence as at a perfect conductor. At the bottom of a groove the singular mode is not concentrated in the metal: on each side $|\mathbf E|$ hardly depends on the angle, it is about half as large in the metal as in the air, and the metal holds the share of the angular integral of $|\mathbf E|^2$ printed above, which tends to $3/7$ as $|\varepsilon|$ grows. A perfect conductor admits no field inside, and at its concave corners there is no singular field: a $90^\circ$ air wedge with the potential constant on its faces has the exponents $2,4,\dots$. So as $|\varepsilon|\to\infty$ the amplitude with which this mode is excited must tend to zero, if the perfect-conductor limit is continuous (that limit was not computed here), consistent with the familiar statement that only convex conducting edges are singular. How strongly the gold grating excites it at the bottom of its grooves was not examined.

# %% [markdown]
# ## 2. A stretched coordinate
#
# Adaptive spatial resolution replaces $x$ by a coordinate $u$ in which the walls are approached slowly. On each segment between two walls, of width $w$, Granet's map is
#
# $$x(u)=u-\frac{\eta w}{2\pi}\sin\frac{2\pi(u-u_0)}{w},\qquad x'(u)=1-\eta\cos\frac{2\pi(u-u_0)}{w},$$
#
# so that $x'=1-\eta$ at the walls: for $\eta$ near 1, a small interval of $x$ near each wall is spread over a large interval of $u$. Since $x(u)-u$ is periodic, a Bloch function of $x$ is a Bloch function of $u$ with the same $k_{x0}$, and the Fourier basis in $u$ can be used as before. The equations change by the metric. With E along the grooves, $\partial_x=(1/x')\partial_u$ gives
#
# $$u''=-A\,u,\qquad A=[\![x']\!]^{-1}\big(k_0^2[\![x'\varepsilon]\!]-K[\![1/x']\!]K\big),$$
#
# and with H along the grooves
#
# $$A=[\![1/\varepsilon]\!]^{-1}[\![x']\!]^{-1}\big(k_0^2[\![x']\!]-K[\![\varepsilon x']\!]^{-1}K\big).$$
#
# $x'$ is continuous across the walls, so every product with $x'$ alone uses Laurent's rule; the inverse rule enters only through $[\![1/\varepsilon]\!]^{-1}$ (for $\partial_zu=\varepsilon v$) and $[\![\varepsilon x']\!]^{-1}$ (for $E_z\propto(1/\varepsilon x')\partial_uu$), as in notebook 02. The cover and the substrate are solved in $u$ as well, so that all interfaces are matched in the same basis; at the end the reflected and transmitted fields are projected on plane waves in $x$ (`fmm.asr_grating`). The Fourier coefficients of $x'$, $1/x'$ and $\varepsilon x'$ are computed by Gauss-Legendre quadrature on each segment.
#
# Checks: $\eta=0$ must reproduce the plain FMM. For $\eta>0$ a uniform slab must give the Airy result up to a truncation error, since plane waves are only approximately represented in $u$; with the ridge filling half the period, as here, the map is analytic and that error falls geometrically, to rounding by $M=8$ (printed). The slab is also computed at the Littrow mount of the gold grating, $k_{x0}\Lambda=\pi$, where the orders 0 and $-1$ have the same $|k_x|$: there the cover operator in $u$, which is not Hermitian, has a degenerate pair of real eigenvalues whose numerical imaginary parts must not decide the direction of the modes, so `fmm.asr_grating` takes the eigenvalues of a lossless cover and substrate as real (an earlier version did not, and gave errors of order one at $\eta=0.999$). And for the dielectric grating of notebook 01 the stretched coordinate must converge to the exact-mode reference, with a smaller error than the plain FMM.

# %%
worst = 0.0
for pol in "sp":
    for g_ in (G, dict(G, eps_r=2.25, eps_b=2.25, beta0=0.17)):
        a = fmm.grating(*g_.values(), 8, pol)[1]
        b = fmm.asr_grating(*g_.values(), 8, pol, 0.0)[1]
        worst = max(worst, np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max())
check("eta = 0 against the plain FMM: efficiencies, two gratings, both polarizations", worst, 1e-9)

def airy(eps_a, eps, eps_b, depth, beta0, pol):
    """R and T of a uniform layer between two half-spaces, for the order 0."""
    qa, q, qb = (fmm.sqrt_branch(K0 ** 2 * e - (K0 * beta0) ** 2) for e in (eps_a, eps, eps_b))
    w = (1.0, 1.0, 1.0) if pol == "s" else (eps_a, eps, eps_b)
    ya, y, yb = qa / w[0], q / w[1], qb / w[2]
    r1, r2, ph = (ya - y) / (ya + y), (y - yb) / (y + yb), np.exp(1j * q * depth)
    r = (r1 + r2 * ph * ph) / (1 + r1 * r2 * ph * ph)
    t = (2 * ya / (ya + y)) * (2 * y / (y + yb)) * ph / (1 + r1 * r2 * ph * ph)
    return abs(r) ** 2, abs(t) ** 2 * yb.real / ya.real


def slab_error(beta0, period, eta, M, pol, q=None):
    """Largest deviation of a uniform slab (eps 4 between air and glass, depth 0.6) in the stretched
    coordinate from Airy, in R0 and T0, and from zero in every other order."""
    Re, Tr = fmm.asr_grating(1.0, 4.0, 4.0, 2.25, 0.5, period, 0.6, beta0, M, pol, eta, q=q)[1]
    Ra, Ta = airy(1.0, 4.0, 2.25, 0.6, beta0, pol)
    return max(abs(Re[M] - Ra), abs(Tr[M] - Ta), np.abs(np.delete(Re, M)).max(), np.abs(np.delete(Tr, M)).max())


for pol in "sp":
    print(f"uniform slab, {pol}, beta0 = 0.3, eta = 0.9: largest deviation from Airy in R0 and T0, and from zero in the other orders, "
          "M = 3, 5, 8, 30: " + ", ".join(f"{slab_error(0.3, 1.0, 0.9, M, pol):.1e}" for M in (3, 5, 8, 30)))
check("uniform slab, beta0 = 0.3, eta = 0.9, M = 8 and 30: against Airy, both polarizations",
      max(slab_error(0.3, 1.0, 0.9, M, pol) for pol in "sp" for M in (8, 30)), 1e-12)
lit = {(pol, eta, M): slab_error(0.5, 1.0, eta, M, pol) for pol in "sp" for eta in (0.999, 1.0) for M in (20, 40, 80)}
print("the same slab at the Littrow mount (beta0 = 0.5, period 1), deviation from Airy:")
for pol in "sp":
    for eta in (0.999, 1.0):
        print(f"  {pol}, eta = {eta}: M = 20, 40, 80: " + ", ".join(f"{lit[(pol, eta, M)]:.1e}" for M in (20, 40, 80)))
check("Littrow slab, eta = 0.999, both polarizations, M = 20..80: against Airy", max(lit[(pol, 0.999, M)] for pol in "sp" for M in (20, 40, 80)), 1e-9)

D1 = dict(eps_a=1.0, eps_r=2.25, eps_g=1.0, eps_b=2.25, fill=0.4, period=1.3, depth=0.8, beta0=np.sin(np.radians(10)))
lam1 = fmm.real_modes(D1["eps_r"], D1["eps_g"], D1["fill"], D1["period"], D1["beta0"], 1281, "p")
ref1 = fmm.grating(*D1.values(), 640, "p", method="emm", lams=lam1)[1][1][640]
e_asr = [abs(fmm.asr_grating(*D1.values(), M, "p", 0.9)[1][1][M] - ref1) for M in (40, 80)]
e_plain = [abs(fmm.grating(*D1.values(), M, "p")[1][1][M] - ref1) for M in (40, 80)]
print(f"dielectric grating of notebook 01, H along the grooves, error of T0 at M = 40 and 80: plain {e_plain[0]:.1e}, {e_plain[1]:.1e}; stretched (eta = 0.9) {e_asr[0]:.1e}, {e_asr[1]:.1e}")
check_range("stretched coordinate, dielectric grating: error of T0 at M = 80 relative to the plain FMM's", e_asr[1] / e_plain[1], hi=1.0)
defect = {pol: [abs(sum(np.sum(v) for v in fmm.asr_grating(*D1.values(), M, pol, 0.9)[1]) - 1) for M in (10, 40, 80)] for pol in "sp"}
print("stretched coordinate (eta = 0.9), dielectric grating, energy defect |sum R + sum T - 1| at M = 10, 40, 80: "
      + "; ".join(f"{pol}: " + ", ".join(f"{d:.0e}" for d in defect[pol]) for pol in "sp"))

# %% [markdown]
# Unlike the plain FMM (notebook 01), the stretched one does not conserve energy exactly, even for this lossless grating: its energy defect, printed above, falls with $M$ but is far above rounding.

# %% [markdown]
# ## 3. The gold grating, both polarizations
#
# References. With E along the grooves the exact modal method converges fast, as about $M^{-4}$, and fits $v_\infty+CM^{-p}$ through every triple of its values at $M=160$, 200, 240, 280 and 320 give the same limit to $2\times10^{-12}$; twice that spread is taken as the uncertainty. With H along the grooves it converges slowly, and the limit of a fit through three consecutive values ($M$, $M+80$, $M+160$) rises as later triples are used, in steps that shrink (printed). With the exact modes followed to $M=960$ (1921 certified zeros) the ratio of successive steps still rises, to 0.67 at the end, so the drift is closer to a power law than to a geometric series: the last four steps fall as about $M^{-4.8}$, which leaves about $2.6\times10^{-9}$ to come. The reference is the last limit plus that rest. That exponent is not settled: the same procedure stopped at $M=720$, 800 or 880 gives $-5.6$, $-5.2$ and $-4.9$, and a reference lower by $1.7\times10^{-9}$, $7.1\times10^{-10}$ and $2.5\times10^{-10}$ (printed), so the rest is probably a lower bound and the reference slightly low. Its uncertainty is taken as three times the rest, $8\times10^{-9}$, a judgment meant to cover that. Both uncertainties rest on the exact modes alone. The stretched coordinate, an independent method, is consistent with them, but only within its own error there, which is far larger. With E along the grooves at $\eta=0.98$ and $M=240$ it lies 1.2 to $2.5\times10^{-11}$ below the reference, about the truncation error left at that $M$ (its error in section 3 falls to $6.5\times10^{-11}$ at $M=160$, as about $M^{-2.8}$ from $M=80$, which would leave $2\times10^{-11}$ at 240, a few $10^{-11}$ either way given the scatter of the $M=160$ entry) and about the change that rounding-level changes of the input cause at $M=160$ (section 4). With H along the grooves at $\eta=0.999$ and $M=240$ it lies within $7\times10^{-8}$, about its scatter with the quadrature (both printed for three quadratures). The zeros are certified as in notebook 02, including the box to the right of the strips for both polarizations.

# %%
t0 = time.time()
N_ZEROS = {"s": 641, "p": 1921}
EMM_M = {"s": (160, 200, 240, 280, 320), "p": tuple(range(160, 961, 80))}
gold_lams, emm, R_ref, R_unc = {}, {}, {}, {}
for pol in "sp":
    Dg = lambda l, pol=pol: fmm.dispersion(l, G["eps_r"], G["eps_g"], G["fill"], G["period"], G["beta0"], pol)
    seeds = fmm.fmm_modes(G["eps_r"], G["eps_g"], G["fill"], G["period"], G["beta0"], 60, pol)[1]
    gold_lams[pol] = fmm.complex_modes(Dg, N_ZEROS[pol], seeds, hi=2000.0, y_max=200.0, width=400.0)[0]
    check(f"{pol}: zeros of D with 2000 < Re lam < 2e5, |Im lam| < 2e4 (two samplings)",
          zeros_in(Dg, [complex(2000, -2e4), complex(2e5, -2e4), complex(2e5, 2e4), complex(2000, 2e4)]), 1e-6)
    emm[pol] = {M: fmm.grating(*G.values(), M, pol, method="emm", lams=gold_lams[pol])[1][0][M] for M in EMM_M[pol]}
    print(f"{pol}: {len(gold_lams[pol])} certified zeros; exact modal method, R0 at M = {', '.join(map(str, EMM_M[pol]))}:")
    print("   " + ", ".join(f"{v:.12f}" for v in emm[pol].values()))
# E along the grooves: the exact modes converge as about M^-4, and every triple gives the same limit
fits_s = [tail(tri, [emm["s"][M] for M in tri]) for tri in itertools.combinations(EMM_M["s"], 3)]
lim_s = np.array([f[1] for f in fits_s])
R_ref["s"], R_unc["s"] = lim_s.mean(), 2 * np.ptp(lim_s)
print(f"s: tail fits through all {len(fits_s)} triples: p = {min(f[0] for f in fits_s):.2f} .. {max(f[0] for f in fits_s):.2f}, "
      f"limits spread over {np.ptp(lim_s):.1e}; reference {R_ref['s']:.13f} +- {R_unc['s']:.0e} (twice the spread)")
asr_s = [fmm.asr_grating(*G.values(), 240, "s", 0.98, q=q_)[1][0][240] for q_ in (2880, 4320, 5760)]
print("   check: the stretched coordinate, eta = 0.98, M = 240, with 2880, 4320 and 5760 quadrature nodes per segment, lies "
      + ", ".join(f"{v - R_ref['s']:+.1e}" for v in asr_s) + f" from it; the exact modes at M = 320 lie {emm['s'][320] - R_ref['s']:+.1e}")
# H along the grooves: fits through consecutive triples rise toward a limit; extrapolate the shrinking steps
Mp = EMM_M["p"]
tri_p = [tail(Mp[i:i + 3], [emm["p"][M] for M in Mp[i:i + 3]]) for i in range(len(Mp) - 2)]
lims = np.array([f[1] for f in tri_p])
print("p: tail fits through consecutive triples (160, 240, 320) ... (800, 880, 960):")
print("   p = " + ", ".join(f"{f[0]:.2f}" for f in tri_p))
print("   limit - last limit: " + ", ".join(f"{v - lims[-1]:+.1e}" for v in lims))
d = np.diff(lims)                                   # steps between successive limits
print("   ratios of successive steps: " + ", ".join(f"{x:.2f}" for x in d[1:] / d[:-1]))


def power_law_rest(n):
    """The steps still to come after the exact modes up to Mp[n - 1], if the last four steps keep falling as a power
    of M (each step placed at the largest M of its later triple); returns that rest and the exponent."""
    d_n, M_n = np.diff(lims[:n - 2]), np.array(Mp[3:n], float)
    slope, c = np.polyfit(np.log(M_n[-4:]), np.log(d_n[-4:]), 1)
    future = M_n[-1] + 80.0 * np.arange(1, 200001)
    return np.sum(np.exp(c) * future ** slope), slope


rest_pl, slope_d = power_law_rest(len(Mp))
rest_geo = d[-1] * (d[-1] / d[-2]) / (1 - d[-1] / d[-2])
R_ref["p"], R_unc["p"] = lims[-1] + rest_pl, 3 * rest_pl
print(f"   the ratios rise, so the drift is closer to a power law than to a geometric series: the last four steps fall as M^{slope_d:.1f}, "
      f"which leaves {rest_pl:.1e} to come (a constant last ratio would leave {rest_geo:.1e})")
earlier = [(Mp[n - 1], lims[n - 3] + power_law_rest(n)[0], power_law_rest(n)[1]) for n in range(8, len(Mp) + 1)]
print("   the same procedure stopped at M = " + ", ".join(str(m) for m, _, _ in earlier) + ": exponent " + ", ".join(f"{e:.1f}" for _, _, e in earlier)
      + "; reference minus the final one " + ", ".join(f"{r - R_ref['p']:+.1e}" for _, r, _ in earlier))
print(f"   reference {R_ref['p']:.10f} +- {R_unc['p']:.0e} (three times that rest, a judgment); the exact modes at M = 320 lie {emm['p'][320] - R_ref['p']:+.1e} from it")
asr_p = [fmm.asr_grating(*G.values(), 240, "p", 0.999, q=q_)[1][0][240] for q_ in (2880, 3840, 4320)]
print("   check: the stretched coordinate, eta = 0.999, M = 240, with 2880, 3840 and 4320 quadrature nodes per segment, lies "
      + ", ".join(f"{v - R_ref['p']:+.1e}" for v in asr_p) + " from it")
check("s: uncertainty of the reference", R_unc["s"], 1e-11)
check("p: uncertainty of the reference", R_unc["p"], 2e-8)
check_range("s: stretched coordinate at M = 240 against the reference, the farthest of three quadratures", max(abs(v - R_ref["s"]) for v in asr_s), hi=1e-10)
check_range("p: stretched coordinate at M = 240 against the reference, the farthest of three quadratures", max(abs(v - R_ref["p"]) for v in asr_p), hi=1.5e-7)
print(f"{time.time() - t0:.1f} s")

Ms = [5, 10, 20, 40, 80, 160]
ETAS = (0.0, 0.5, 0.8, 0.95, 0.98)
errs = {}
t0 = time.time()
for pol in "sp":
    for eta in ETAS:
        errs[(pol, eta)] = np.array([abs(fmm.asr_grating(*G.values(), M, pol, eta)[1][0][M] - R_ref[pol]) for M in Ms])
    errs[(pol, "emm")] = np.array([abs(fmm.grating(*G.values(), M, pol, method="emm", lams=gold_lams[pol])[1][0][M] - R_ref[pol]) for M in Ms])
print(f"{time.time() - t0:.1f} s")
print("error of R0:      M = " + "  ".join(f"{M:7d}" for M in Ms))
for pol in "sp":
    for key in ETAS + ("emm",):
        lab = f"eta = {key}" if key != "emm" else "exact modes"
        print(f"  {pol}, {lab:13s}    " + "  ".join(f"{e:7.1e}" for e in errs[(pol, key)]))
print("H along the grooves, two-point slopes between the table's even truncations 10-20, 20-40, 40-80, 80-160 (not rates: see the scans below):")
for key in ETAS + ("emm",):
    e_ = errs[("p", key)]
    print(f"  {str(key):12s}" + "  ".join(f"{np.log(e_[i + 1] / e_[i]) / np.log(2):6.2f}" for i in range(1, 5)))

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
for ax, pol, title in ((axes[0], "s", "E along the grooves"), (axes[1], "p", "H along the grooves")):
    for eta, c in zip(ETAS, (CAT[1], CAT[3], CAT[4], CAT[2], CAT[0])):
        ax.loglog(Ms, np.maximum(errs[(pol, eta)], 1e-17), "o-", color=c, label="plain FMM" if eta == 0 else f"stretched, $\\eta={eta}$")
    ax.loglog(Ms, np.maximum(errs[(pol, "emm")], 1e-17), "s--", color=INK, label="exact modes")
    e0, p0 = (errs[(pol, 0.0)][3], -3.0) if pol == "s" else (errs[(pol, 0.0)][2], -1.3)
    M0 = 40 if pol == "s" else 20
    ax.loglog(Ms, e0 * (np.array(Ms) / M0) ** p0, color=INK2, lw=0.8, ls=":", label=f"$\\propto M^{{{p0:g}}}$")
    ax.axhspan(1e-14, R_unc[pol], color=GRID, alpha=0.6, lw=0, label="uncertainty of the reference")
    ax.set(xlabel="truncation $M$", title=f"Gold grating, {title}", ylim=(1e-12, 1))
axes[0].set_ylabel(r"$|R_0-R_0^{\rm ref}|$")
axes[0].legend(fontsize=7, loc="lower left")
axes[1].legend(fontsize=7, loc="lower left")
plt.show()

i40 = Ms.index(40)
gain_s = errs[("s", 0.0)][i40] / errs[("s", 0.98)][i40]
gains_p = errs[("p", 0.0)] / errs[("p", 0.98)]
ratio_emm = errs[("p", 0.98)] / errs[("p", "emm")]
print(f"E along the grooves, M = 40: plain {errs[('s', 0.0)][i40]:.1e}, eta = 0.98 {errs[('s', 0.98)][i40]:.1e} "
      f"(uncertainty of the reference {R_unc['s']:.1e}); gain {gain_s:.1e}")
print("H along the grooves, gain of eta = 0.98 over the plain FMM at M = 5..160:", " ".join(f"{g:.0f}" for g in gains_p))
print("H along the grooves, error of eta = 0.98 over that of the exact modes at M = 5..160:", " ".join(f"{g:.2f}" for g in ratio_emm))
check("E along the grooves, plain FMM: slope for M = 40..160", np.polyfit(np.log(Ms[3:]), np.log(errs[("s", 0.0)][3:]), 1)[0], 0.1, -3.0)
check_range("E along the grooves: gain of eta = 0.98 over the plain FMM at M = 40", gain_s, lo=1e5)
check_range("H along the grooves: smallest gain of eta = 0.98 over the plain FMM at the table's truncations M = 10, 20, 40, 80, 160", min(gains_p[1:]), lo=50.0)

# %%
t0 = time.time()
M_FINE = np.arange(10, 61)                                       # every truncation, even and odd
fine = {eta: np.array([fmm.asr_grating(*G.values(), int(M), "p", eta)[1][0][int(M)] - R_ref["p"] for M in M_FINE]) for eta in (0.0, 0.98, 0.999)}
sign_changes = {eta: int(np.sum(np.sign(fine[eta][1:]) != np.sign(fine[eta][:-1]))) for eta in fine}
print("H along the grooves, every truncation from M = 10 to 60: changes of sign of R0 - reference between neighboring M, and range of the gain over the plain FMM")
print(f"  plain FMM: {sign_changes[0.0]} changes of sign")
for eta in (0.98, 0.999):
    g = np.abs(fine[0.0]) / np.abs(fine[eta])
    print(f"  eta = {eta}: {sign_changes[eta]} changes of sign; gain {g.min():.0f} (M = {M_FINE[g.argmin()]}) to {g.max():.0f} (M = {M_FINE[g.argmax()]})")
    if eta == 0.98:
        late = M_FINE >= 20
        print(f"  eta = 0.98, M = 20 to 60: gain {g[late].min():.0f} (M = {M_FINE[late][g[late].argmin()]}) to {g[late].max():.0f} (M = {M_FINE[late][g[late].argmax()]}); "
              "signed R0 - reference at M = 10..16: " + ", ".join(f"{fine[0.98][M_FINE == M][0]:+.2e}" for M in range(10, 17)))
M_BIG = np.array([80, 100, 120, 140, 160, 180, 200, 240, 320])    # even truncations, each with the odd one next to it
big = {eta: np.array([[fmm.asr_grating(*G.values(), int(M) + k, "p", eta)[1][0][int(M) + k] - R_ref["p"] for k in (0, 1)] for M in M_BIG]) for eta in (0.0, 0.98, 0.995)}
print("H along the grooves, |R0 - reference| at the even truncations M = " + ", ".join(map(str, M_BIG)) + " and, below, at M + 1:")
for eta in (0.0, 0.98, 0.995):
    lab = "plain FMM" if eta == 0 else f"eta = {eta}"
    print(f"  {lab:12s} even " + "  ".join(f"{abs(x):.2e}" for x in big[eta][:, 0]))
    print(f"  {'':12s} odd  " + "  ".join(f"{abs(x):.2e}" for x in big[eta][:, 1]))


def two_point(e, Ms_, i, j):
    """Two-point slope of |e| between the truncations Ms_[i] and Ms_[j]."""
    return np.log(np.abs(e[j]) / np.abs(e[i])) / np.log(Ms_[j] / Ms_[i])


print("two-point slopes of the error, even and odd truncations: 80 to 160 (81 to 161), and 200 to 320 (201 to 321)")
for eta in (0.0, 0.98, 0.995):
    ev, od = big[eta][:, 0], big[eta][:, 1]
    print(f"  {'plain FMM' if eta == 0 else f'eta = {eta}':12s} 80-160: even {two_point(ev, M_BIG, 0, 4):+.2f}, odd {two_point(od, M_BIG + 1, 0, 4):+.2f}; "
          f"200-320: even {two_point(ev, M_BIG, 6, 8):+.2f}, odd {two_point(od, M_BIG + 1, 6, 8):+.2f}")
print("gain of eta = 0.98 over the plain FMM at the even truncations " + ", ".join(map(str, M_BIG)) + ": " + " ".join(f"{g:.0f}" for g in np.abs(big[0.0][:, 0]) / np.abs(big[0.98][:, 0])))
print("  and at the odd truncations " + ", ".join(map(str, M_BIG + 1)) + ": " + " ".join(f"{g:.0f}" for g in np.abs(big[0.0][:, 1]) / np.abs(big[0.98][:, 1])))
for eta in (0.0, 0.98, 0.995):
    a_, b_ = np.abs(big[eta][:, 0]), np.abs(big[eta][:, 1])
    lab = "plain FMM" if eta == 0 else f"eta = {eta}"
    print(f"  {lab:12s} errors of the pair (M, M + 1): the larger over the smaller, minus 1, in percent: " + " ".join(f"{x:.0f}" for x in 100 * (np.maximum(a_, b_) / np.minimum(a_, b_) - 1)))
for eta in (0.0, 0.98):
    lab = "plain FMM" if eta == 0 else f"eta = {eta}"
    print(f"  {lab:12s} slopes between the successive truncations 160, 180, 200, 240, 320 (even) " + " ".join(f"{two_point(big[eta][:, 0], M_BIG, i, i + 1):+.2f}" for i in range(4, 8))
          + " and 161, 181, 201, 241, 321 (odd) " + " ".join(f"{two_point(big[eta][:, 1], M_BIG + 1, i, i + 1):+.2f}" for i in range(4, 8)))
nu_g = nus[EPS_M][0].real
for eta in (0.98, 0.995):
    r_ = (np.abs(big[0.0]) / np.abs(big[eta])) * (1 - eta) ** (2 * nu_g)
    print(f"  eta = {eta}: gain over the plain FMM divided by (1 - eta)^(-2 nu), nu = {nu_g:.4f} of section 1, at M = 80 to 321, even and odd: from {r_.min():.2f} to {r_.max():.2f}")
print("  eta = 0.999, signed R0 - reference at odd M = 41, 45, 49, 53, 55, 57, 59: "
      + ", ".join(f"{fine[0.999][M_FINE == M][0]:+.2e}" for M in (41, 45, 49, 53, 55, 57, 59)))
print("  eta = 0.999, odd M = 53, 55, 57, 59: |R0 - reference| and, in brackets, the gain over the plain FMM: "
      + ", ".join(f"{abs(fine[0.999][M_FINE == M][0]):.1e} ({abs(fine[0.0][M_FINE == M][0]) / abs(fine[0.999][M_FINE == M][0]):.0f})" for M in (53, 55, 57, 59)))
print(f"{time.time() - t0:.1f} s")
slope_end = {(eta, par): two_point(big[eta][:, par], M_BIG + par, 6, 8) for eta in (0.0, 0.98) for par in (0, 1)}
check_range("H along the grooves, M = 200 to 320: largest difference between the two-point slopes of the plain FMM and of eta = 0.98, even and odd M",
            max(abs(slope_end[(0.0, p)] - slope_end[(0.98, p)]) for p in (0, 1)), hi=0.05)
gain_end = {p: np.abs(big[0.0][[6, 7, 8], p]) / np.abs(big[0.98][[6, 7, 8], p]) for p in (0, 1)}
check_range("H along the grooves, eta = 0.98: largest change of the gain over M = 200, 240, 320 (even) and 201, 241, 321 (odd), percent",
            max(g.max() / g.min() - 1 for g in gain_end.values()) * 100, hi=5.0)
print("  eta = 0.98: gain over M = 200, 240, 320 and 201, 241, 321, largest over smallest, minus 1, in percent: "
      + ", ".join(f"{'even' if p == 0 else 'odd'} {100 * (g.max() / g.min() - 1):.1f}" for p, g in gain_end.items()))
check_range("eta = 0.999, H along the grooves: changes of sign of R0 - reference over M = 10..60", sign_changes[0.999], lo=20)

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax = axes[0]
for eta, c, lab in ((0.0, CAT[1], "plain FMM"), (0.98, CAT[0], r"stretched, $\eta=0.98$"), (0.999, CAT[6], r"stretched, $\eta=0.999$")):
    e_ = np.abs(fine[eta])
    for par in (0, 1):
        sel = M_FINE % 2 == par
        ax.semilogy(M_FINE[sel], e_[sel], "o-", ms=3.5, lw=0.8, color=c, mfc=c if par == 0 else "none", label=lab if par == 0 else None)
ax.axhspan(1e-14, R_unc["p"], color=GRID, alpha=0.6, lw=0, label="uncertainty of the reference")
ax.set(xlabel="truncation $M$ (filled: even, open: odd)", ylabel=r"$|R_0-R_0^{\rm ref}|$", title="H along the grooves, every $M$", ylim=(1e-9, 1e-1))
ax.legend(fontsize=7, loc="upper right")
ax = axes[1]
for eta, c, lab in ((0.0, CAT[1], "plain FMM"), (0.98, CAT[0], r"stretched, $\eta=0.98$"), (0.995, CAT[5], r"stretched, $\eta=0.995$")):
    ax.loglog(M_BIG, np.abs(big[eta][:, 0]), "o-", ms=4, lw=1.1, color=c, label=lab)
    ax.loglog(M_BIG + 1, np.abs(big[eta][:, 1]), "o--", ms=4, lw=0.8, color=c, mfc="none")
ax.axhspan(1e-14, R_unc["p"], color=GRID, alpha=0.6, lw=0)
ax.set(xlabel="truncation $M$ (filled: even $M$, open: odd $M+1$)", title="H along the grooves, larger $M$", ylim=(1e-8, 1e-2))
ax.legend(fontsize=7, loc="lower left")
plt.show()

# %% [markdown]
# With E along the grooves (left), the plain FMM gives $R_0$ an absolute error of about 0.12 at $M=5$, nearly the whole of its value, reaches $10^{-3}$ only between $M=20$ and $40$, and then follows $M^{-3}$, the rate of the dielectric grating of notebook 01 in this polarization. The long first stretch is consistent with the skin depth: inside the gold the field decays over $1/\mathrm{Im}\,\kappa\approx1/42$ of a wavelength from each wall, and a Fourier series follows such a decay only with wavenumbers well above $\mathrm{Im}\,\kappa$, that is with orders well beyond $|m|\approx\Lambda\,\mathrm{Im}\,\kappa/2\pi\approx7$. Stretching the coordinate near the walls puts those orders where they are needed: at $\eta=0.98$ the error at $M=40$ is $2\times10^{-9}$, smaller by a factor of about $3\times10^5$ (printed), and it keeps falling, to $6.5\times10^{-11}$ at $M=160$, about 17 times the uncertainty of the reference, though rounding-level changes of the input move that entry by $4\times10^{-11}$ (section 4). The exact modes, which contain the skin depth by construction, are better than every stretched variant only at $M=5$ and comparable at $M=10$; from $M=20$ on the stretched coordinate with $\eta\ge0.95$ is better.
#
# With H along the grooves (right), the table and this figure hide most of what happens, so the second figure and the scan printed above it look at every truncation from $M=10$ to 60, and at even and odd truncations up to 321, for this half-filled grating. The error of the stretched FMM is not monotone in $M$ and depends on its parity, and neither the table nor these scans establish a rate. Between $M=10$ and 60 $R_0-R_0^{\rm ref}$ changes sign 0 times for the plain FMM, 3 times at $\eta=0.98$ and 37 times at $\eta=0.999$ (printed). The gain over the plain FMM at $\eta=0.98$, 6 at $M=5$ and 56 to 188 at the table's other truncations from $M=10$ on, is 50 to 161 over every $M$ from 20 to 60 and 40 (at $M=15$) to 317 (at $M=14$) over every $M$ from 10, where the 317 lies next to a zero crossing of the even error between $M=12$ and 14 (the signed errors at $M=10$ to 16 are printed); at $\eta=0.999$ it is 69 to $5\times10^4$, the upper end at $M=57$, a truncation where the signed error passes through zero (between 55 and 57, printed) and its magnitude is about $2\times10^{-8}$, a few times the uncertainty of the reference, so that end is not a measure of accuracy. At $M=80$ to 321 the two errors of a pair ($M$, $M+1$) differ by 9 to 29 percent at $\eta=0.98$, by 3 to 56 percent at $\eta=0.995$, and by at most 7 percent for the plain FMM (printed). At even $M$ the error at $\eta=0.98$ has a minimum near $M=140$ and is 11 percent larger at 180, and at odd $M$ it falls at every step printed; at $\eta=0.995$ neither does.
#
# Slopes between two truncations are therefore not rates, and earlier versions of this notebook read them as rates: at the table's even truncations they are $-2.4$ and $-2.1$ (20 to 40 and 40 to 80) and $-1.1$ (80 to 160) at $\eta=0.98$, but $-1.6$ between the odd truncations 81 and 161; and $-2.6$ (40 to 80) and $-1.0$ (80 to 160) at $\eta=0.995$, but $-1.8$ between 81 and 161. Slopes between successive truncations from 160 to 320 (printed) steepen throughout, for the plain FMM and for $\eta=0.98$. From $M=200$ to 320 the two-point slopes of the two, taken end to end, agree within 0.03 for even and odd truncations ($-1.13$ and $-1.16$, $-1.22$ and $-1.22$), although between the printed truncations 200, 240 and 320 they differ by up to 0.1, with opposite signs in the two halves, so the agreement belongs to that window; and the gain of $\eta=0.98$, 188 to 212 at even $M=80$ to 120, moves by 3 percent at even and 1.6 percent at odd truncations (it is 133 to 137 and 162 to 164 there). Truncations beyond 321 were not computed, so whether the stretched FMM converges at the rate of the plain one is not established, nor is the rate of the plain one. The exact modal method is worse than the stretched FMM at $\eta=0.98$ at the table's even truncations up to $M=20$, better by a factor of 2.6 at $M=40$, worse again at $M=80$ and 160 (the ratios printed), and better again at $M=240$ and 320 ($1.2\times10^{-6}$ and $7.2\times10^{-7}$ against $1.3\times10^{-6}$ and $9.0\times10^{-7}$, printed above); the ratios belong to those truncations. Its error falls irregularly, by a factor of about 90 from $M=20$ to 40 and then only slowly, and at $M=320$ it still lies $7.2\times10^{-7}$ above the reference. That its slow convergence comes from matching at interfaces that end in corners is a conjecture, not tested here.

# %% [markdown]
# ## 4. How far the stretch can go
#
# A map with $x'=0$ at the walls ($\eta=1$) would turn $r^{\nu}$ into $u^{3\nu}$ near a corner, a smoother function, and one could hope for a better rate. But then $1/x'$ is not integrable, and $[\![1/x']\!]$, which the operator for E along the grooves needs, does not exist; the operator for H along the grooves uses only $[\![x']\!]$, $[\![\varepsilon x']\!]$ and their inverses, which do. The condition number of $[\![x']\!]$ and the error of $R_0$ for $\eta$ close to 1 up to $M=160$, and how the result changes with the number of quadrature nodes per segment (E along the grooves: $\eta=0.995$ at $M=40$, 80 and 160, $\eta=0.999$ at 40 and 80, $\eta=1$ at 80; H along the grooves: $\eta=0.995$, 0.999 and 1 at $M=80$ and 160), followed by the Toeplitz matrices compared between quadratures, a test of how the result changes when the permittivity of the gold is changed at the level of rounding (ten values), the error at finer even truncations for $\eta=0.999$, and the gain at $M=80$ against $(1-\eta)^{-2\nu}$:

# %%
ETA4, M4, QS, Q3 = (0.98, 0.995, 0.999, 1.0), (20, 40, 80, 160), (960, 1440, 1920, 2880, 3840), (1920, 2880, 3840)
print("   eta   cond [[x']]        error of R0, E along the grooves                  error of R0, H along the grooves")
print("         (M = 80)         M = 20     M = 40     M = 80    M = 160          M = 20     M = 40     M = 80    M = 160")
e4 = {}
t0 = time.time()
for eta in ETA4:
    st = fmm.Stretch(G["fill"], G["period"], eta)
    cond = np.linalg.cond(fmm.stretch_toeplitz(st, lambda j, x, xp: xp, 80))
    for pol in "sp":
        e4[(pol, eta)] = np.array([abs(fmm.asr_grating(*G.values(), M, pol, eta)[1][0][M] - R_ref[pol]) for M in M4])
    print(f"{eta:6.3f} {cond:11.2e}     " + "  ".join(f"{x:9.1e}" for x in e4[("s", eta)]) + "       " + "  ".join(f"{x:9.1e}" for x in e4[("p", eta)]))
print(f"uncertainty of the references: E along the grooves {R_unc['s']:.0e}, H along the grooves {R_unc['p']:.0e}")
SCANS = [("s", 0.995, 40, QS), ("s", 0.995, 80, QS), ("s", 0.995, 160, Q3), ("s", 0.999, 40, QS), ("s", 0.999, 80, QS), ("s", 1.0, 80, QS),
         ("p", 0.995, 80, QS), ("p", 0.995, 160, Q3), ("p", 0.999, 80, QS), ("p", 0.999, 160, Q3), ("p", 1.0, 80, QS), ("p", 1.0, 160, Q3)]
spread = {}
for pol, eta, M, qs in SCANS:
    v = np.array([fmm.asr_grating(*G.values(), M, pol, eta, q=q_)[1][0][M] for q_ in qs])
    spread[(pol, eta, M)] = np.ptp(v)
    print(f"{pol}, eta = {eta}, M = {M}, quadrature nodes per segment {', '.join(map(str, qs))}: R0 - reference " + ", ".join(f"{x - R_ref[pol]:+.1e}" for x in v))
print(f"{time.time() - t0:.1f} s")
for eta in (0.98, 0.995, 0.999):
    st = fmm.Stretch(G["fill"], G["period"], eta)
    T1, T2 = (fmm.stretch_toeplitz(st, lambda j, x, xp: 1 / xp, 80, q=q_) for q_ in (960, 1920))
    print(f"eta = {eta}, M = 80, E along the grooves: [[1/x']] with 960 and 1920 nodes differs by a relative {np.abs(T1 - T2).max() / np.abs(T1).max():.0e}; "
          f"its largest entry {np.abs(T1).max():.1f}")
for eta in (0.999, 1.0):
    st = fmm.Stretch(G["fill"], G["period"], eta)
    rel = []
    for g_ in (lambda j, x, xp: xp, lambda j, x, xp: xp * (G["eps_r"], G["eps_g"])[j]):
        T1, T2 = (fmm.stretch_toeplitz(st, g_, 80, q=q_) for q_ in (960, 1920))
        rel.append(np.abs(T1 - T2).max() / np.abs(T1).max())
    A1 = fmm.asr_operator(st, (G["eps_r"], G["eps_g"]), 80, fmm.kx_orders(G["beta0"], G["period"], 80), "p", q=960)[0]
    print(f"eta = {eta}, M = 80, H along the grooves: [[x']] and [[eps x']] with 960 and 1920 nodes differ by a relative {rel[0]:.0e} and {rel[1]:.0e}; "
          f"condition number of [[eps x']] {np.linalg.cond(T1):.1e}; largest entry of the operator {np.abs(A1).max():.1e}, its 2-norm {np.linalg.norm(A1, 2):.1e}")
print("perturbation test: R0 with eps of the gold (ridge and substrate) multiplied by 1 + k 1e-14, k = 0..9, spread of R0:")
pert, pert_v = {}, {}
for pol, eta, M in (("p", 0.98, 80), ("p", 0.999, 80), ("p", 1.0, 80), ("p", 0.999, 160), ("s", 0.98, 160), ("s", 0.999, 40), ("s", 0.999, 80)):
    v = [fmm.asr_grating(G["eps_a"], G["eps_r"] * (1 + k * 1e-14), G["eps_g"], G["eps_b"] * (1 + k * 1e-14), G["fill"], G["period"],
                         G["depth"], G["beta0"], M, pol, eta)[1][0][M] for k in range(10)]
    pert[(pol, eta, M)], pert_v[(pol, eta, M)] = np.ptp(v), np.array(v)
    print(f"  {'H' if pol == 'p' else 'E'} along the grooves, eta = {eta}, M = {M}: {pert[(pol, eta, M)]:.1e}")
gp = errs[("p", 0.0)][Ms.index(80)] / np.abs(pert_v[("p", 0.999, 80)] - R_ref["p"])
print(f"  gain of eta = 0.999 over the plain FMM at M = 80, H along the grooves, under the perturbation: {gp.min():.0f} to {gp.max():.0f}")
M_T = np.array([40, 44, 48, 52, 56, 60, 64, 72, 80])
e_T = {eta: np.array([abs(fmm.asr_grating(*G.values(), int(M), "p", eta)[1][0][int(M)] - R_ref["p"]) for M in M_T]) for eta in (0.0, 0.999)}
print("H along the grooves, eta = 0.999, even truncations: error of R0, gain over the plain FMM, two-point slope from the previous M")
for i, M in enumerate(M_T):
    s_ = "" if i == 0 else f", slope {np.log(e_T[0.999][i] / e_T[0.999][i - 1]) / np.log(M_T[i] / M_T[i - 1]):+.2f}"
    print(f"   M = {M}: {e_T[0.999][i]:.2e}, gain {e_T[0.0][i] / e_T[0.999][i]:.0f}{s_}")
print("H along the grooves, eta = 1, R0 - reference at even and odd neighbors: " + ", ".join(f"M = {M}: {fmm.asr_grating(*G.values(), M, 'p', 1.0)[1][0][M] - R_ref['p']:+.1e}" for M in (20, 21, 40, 41)))
nu_g = nus[EPS_M][0].real
gain80 = {}
for eta in (0.5, 0.8, 0.9, 0.95, 0.98, 0.995, 0.999):
    if eta in (0.5, 0.8, 0.95, 0.98):
        e_ = errs[("p", eta)][Ms.index(80)]
    elif eta in (0.995, 0.999):
        e_ = e4[("p", eta)][M4.index(80)]
    else:
        e_ = abs(fmm.asr_grating(*G.values(), 80, "p", eta)[1][0][80] - R_ref["p"])
    gain80[eta] = errs[("p", 0.0)][Ms.index(80)] / e_
print(f"H along the grooves, M = 80: gain over the plain FMM against (1 - eta)^(-2 nu), nu = {nu_g:.4f} of section 1: "
      + ", ".join(f"eta = {eta}: {g:.0f} / {(1 - eta) ** (-2 * nu_g):.0f} = {g * (1 - eta) ** (2 * nu_g):.2f}" for eta, g in gain80.items()))
r80 = {eta: g * (1 - eta) ** (2 * nu_g) for eta, g in gain80.items()}
check_range("H along the grooves, M = 80: gain over the plain FMM relative to (1 - eta)^(-2 nu), six eta from 0.5 to 0.995: smallest", min(v for e, v in r80.items() if e != 0.999), lo=0.8)
check_range("H along the grooves, M = 80: gain over the plain FMM relative to (1 - eta)^(-2 nu), six eta from 0.5 to 0.995: largest", max(v for e, v in r80.items() if e != 0.999), hi=1.25)
check_range("H along the grooves, M = 80: gain over the plain FMM relative to (1 - eta)^(-2 nu), eta = 0.999", r80[0.999], lo=0.75, hi=1.3)
check_range("eta = 0.999, E along the grooves, M = 80: spread over the quadratures", spread[("s", 0.999, 80)], hi=1e-9)
h_ = 1e-3
sens = {}
for eta in (0.98, 1.0):
    v_ = [fmm.asr_grating(G["eps_a"], G["eps_r"] * (1 + s_ * h_), G["eps_g"], G["eps_b"] * (1 + s_ * h_), G["fill"], G["period"], G["depth"], G["beta0"], 80, "p", eta)[1][0][80] for s_ in (-1, 1)]
    sens[eta] = (v_[1] - v_[0]) / (2 * h_)
print("dR0 / d ln(eps of the gold), H along the grooves, M = 80, central difference with step 1e-3 (the smooth sensitivity): "
      + ", ".join(f"eta = {eta}: {v_:.3f}" for eta, v_ in sens.items()))
check_range("perturbation of eps by up to 9e-14, H along the grooves, M = 80: spread at eta = 1 over that at eta = 0.98", pert[("p", 1.0, 80)] / pert[("p", 0.98, 80)], lo=100.0)
check_range("eta = 1, E along the grooves, M = 80: spread over the quadratures", spread[("s", 1.0, 80)], lo=1e-6)
check_range("eta = 0.999, H along the grooves, M = 80: spread over the quadratures", spread[("p", 0.999, 80)], hi=5e-8)
check_range("eta = 1, H along the grooves, M = 80: spread over the quadratures", spread[("p", 1.0, 80)], lo=1e-7)
check_range("eta = 0.999, H along the grooves, M = 80: error over that of the plain FMM", e4[("p", 0.999)][2] / errs[("p", 0.0)][Ms.index(80)], hi=1 / 5000)
check_range("eta = 0.995, H along the grooves, M = 160: spread over the quadratures, relative to the error", spread[("p", 0.995, 160)] / e4[("p", 0.995)][3], hi=0.2)

# %% [markdown]
# For H along the grooves, pushing the stretch toward its limit keeps paying at $M=80$: the error falls from $3.4\times10^{-6}$ at $\eta=0.98$ to $6.0\times10^{-7}$ at 0.995 and to $8.5\times10^{-8}$ at 0.999, some 7500 times below the $6.4\times10^{-4}$ of the plain FMM (7400 to 9400 over the five quadratures, 6700 to 8200 under rounding-level changes of the input; printed), and at $\eta=0.999$ the result at $M=80$ changes with the quadrature by only $2\times10^{-8}$. At even truncations the $\eta=0.999$ error (printed) falls steeply up to about $M=52$, by a factor of 15 from $M=40$, and from there to $M=80$ the gain over the plain FMM is 7500 to 8600 in single runs (rounding-level changes of the input move the $M=80$ value between 6700 and 8200), within 10 percent of $(1-\eta)^{-2\nu}=7930$, with two-point slopes between $-0.6$ and $-1.7$ from $M=56$ on (the step from 52 to 56 is $-2.2$); at odd truncations the error falls as steeply up to about $M=52$ (by a factor of 14 from $M=41$ to 53), and the signed error changes sign between $M=55$ and 57 (printed in section 3; $9\times10^{-8}$ at 53, $-5.5\times10^{-8}$ at 59), where the gains up to $5\times10^4$ are. At $M=80$ the gain over the plain FMM is 0.95 to 1.19 times $(1-\eta)^{-2\nu}$ with the corner exponent $\nu=0.65$ of section 1, for all seven $\eta$ tried from 0.5 to 0.999 (printed). That is one metal, computed for seven $\eta$ at $M=80$; at $\eta=0.999$ it also holds within 10 percent at the even truncations from 52 to 80, and at $\eta=0.98$ the odd truncations from 101 to 321 give 1.00 to 1.19 times it, but over $M=80$ to 321 the ratio runs from 0.82 to 1.31 at $\eta=0.98$ and from 0.69 to 1.46 at 0.995 (even and odd, printed in section 3), and for the dielectric grating of section 2 ($\eta=0.9$) the gain in the error of $T_0$ is 9 and 12 at $M=40$ and 80, against $(1-\eta)^{-2\nu}=57$ for its $\nu=0.88$. A reading, not derived, of the gold case: the singular part of $H_y$ near a corner goes as $r^\nu$, and near a wall distances in $x$ are $(1-\eta)$ times those in $u$, so the stretch scales that part by $(1-\eta)^\nu$, and the error of $R_0$, if it is quadratic in the field error, by $(1-\eta)^{2\nu}$; the same scaling would give the plain method a rate $M^{-2\nu}=M^{-1.3}$, which its slopes over $M=200$ to 320 ($-1.1$ to $-1.2$, still steepening) do not reach. At $\eta=0.995$ the quadrature moves the $M=160$ entry by only about 3 percent (the last check of this section) and the $M=80$ entries agree to the digits printed, so the entries are resolved, but the slopes of $-2.6$ between 40 and 80 and $-1.0$ between 80 and 160 belong to those pairs of even truncations and are not rates (section 3).
#
# At $M=160$ the results for $\eta=0.999$ and 1 scatter with the quadrature by at least $1.6\times10^{-7}$ and $1.2\times10^{-6}$ (three quadratures), about as much as their errors or more, so those two entries of the table are not resolved; at $\eta=1$ the scatter is already $5.7\times10^{-7}$ at $M=80$, against an error of $3\times10^{-7}$. The quadrature itself is not the cause: the Toeplitz matrices of $x'$ and $\varepsilon x'$ agree between quadratures to a relative $6\times10^{-14}$ (printed). Nor is an amplification of the input: changing the permittivity of the gold by up to nine parts in $10^{14}$ (ten values) moves the computed $R_0$ at $M=80$ by $7\times10^{-11}$ at $\eta=0.98$, $2\times10^{-8}$ at 0.999 and $4\times10^{-7}$ at $\eta=1$, and at $\eta=0.999$ and $M=160$ by $2\times10^{-7}$, about its scatter with the quadrature there (printed), while $R_0$ itself changes smoothly with the permittivity, by only about 0.1 per unit of $\ln\varepsilon$ (printed), so that nine parts in $10^{14}$ can move it by $10^{-14}$. The scatter is the rounding of the computation, which perturbing the input only re-randomizes: the code finds the modes by an eigenvalue solve of the explicitly formed stretched operator, whose entries reach $1.6\times10^{10}$ and $8.8\times10^{10}$ (2-norms of $2\times10^{11}$ and $2\times10^{12}$) and whose $[\![\varepsilon x']\!]$ has a condition number of $2.5\times10^4$ to $7\times10^4$. That is a property of this implementation; whether a better-conditioned formulation of the same truncated problem avoids it was not examined here. For H along the grooves, $\eta=1$ is a defined formulation whose error falls by a factor of 15 from $M=20$ to 40, but at odd truncations the same range gives a different factor (the error alternates with the parity of $M$: at $M=20$, 21, 40 and 41 it is $-3.5\times10^{-5}$, $-1.3\times10^{-6}$, $-2.3\times10^{-6}$ and $+1.8\times10^{-6}$), so the fall is not a rate, and, at the truncations scanned ($M=80$ and 160), the computation loses digits to its rounding.
#
# For E along the grooves, $\eta=0.995$ reaches an error of $1.2\times10^{-11}$ at $M=40$, where the quadrature changes the result by about $5\times10^{-12}$ (printed, some 40 percent of the entry, and the uncertainty of the reference is of the same size), so it is known only to about 40 percent; from $M=80$ on its result scatters with the quadrature by 4 to $5\times10^{-11}$, so the larger entries there are not resolved. At $\eta=0.999$ the scatter is already $3.4\times10^{-11}$ at $M=40$, twice that entry, and about $5\times10^{-10}$ at $M=80$, so no entry of that row from $M=40$ on is resolved. The perturbation test gives changes of the same size or larger ($8\times10^{-11}$ and $7\times10^{-10}$ there, and $4\times10^{-11}$ at $\eta=0.98$ and $M=160$; printed), so for E along the grooves too the computed $R_0$ scatters, at the level that changes of the input at the level of rounding move it, which is the rounding of the computation; $[\![1/x']\!]$, which only this polarization needs, also differs between quadratures more than $[\![x']\!]$ does (by a relative $7\times10^{-13}$ to $3\times10^{-12}$ for $\eta=0.98$ to 0.999, printed, against $6\times10^{-14}$). At $\eta=1$, where $[\![1/x']\!]$ does not exist, it scatters by $10^{-4}$ and its error grows with $M$, to $10^{-3}$ at $M=160$: it is not a defined number. The condition numbers of $[\![x']\!]$ stay moderate throughout. Maps that vanish at the walls in a controlled way, and formulations that avoid $1/x'$, are the subject of later work (for instance the matched coordinates of Weiss and coworkers, 2009), not tried here.

# %% [markdown]
# ## Summary
#
# - At the corners of the gold grating the quasi-static field with H along the edge goes as $r^{-0.35}$, with the same exponent at the top of a ridge and the bottom of a groove when ridge and substrate are one material. At the top of a ridge this is close to the $r^{-1/3}$ of a perfect conductor; at the bottom of a groove the perfect-conductor limit has no singularity, and how strongly the gold grating excites the singular mode there was not examined. For E along the edge there is no such singularity.
# - E along the grooves: the gold grating converges as $M^{-3}$ but only after the Fourier series resolves the field near the metal. Adaptive spatial resolution shortens that stretch dramatically, with an error at $M=40$ about $3\times10^5$ times smaller at $\eta=0.98$; at $\eta=0.995$ the error is $1.2\times10^{-11}$ at $M=40$, and beyond that the result scatters with the quadrature by a few $10^{-11}$.
# - H along the grooves, for this half-filled grating: with the stretched coordinate the error is not monotone in $M$ and depends on its parity, so slopes between truncations are not rates, and no rate was established, for the plain FMM either; from $M=200$ to 321 the two-point slopes of the plain FMM and of $\eta=0.98$, taken end to end, agree within 0.03, and the gain of $\eta=0.98$, 133 to 137 at even and 162 to 164 at odd truncations, moves by 3 and 1.6 percent. Over every $M$ from 20 to 60 the gain at $\eta=0.98$ is 50 to 161 (40 to 317 from $M=10$, the 317 next to a zero crossing of the even error). At $M=80$ the gain over the plain FMM is 0.95 to 1.19 times $(1-\eta)^{-2\nu}$ with the corner exponent $\nu$ of section 1, for seven $\eta$ from 0.5 to 0.999 at one metal, and at $\eta=0.98$ and the odd truncations 201 to 321 it is within 2 percent of it; the dielectric of section 2 does not follow it. Closer to the limit the gain grows: at $\eta=0.999$ the error at $M=80$ is about $8.5\times10^{-8}$, some 7500 times below the plain FMM's (7400 to 9400 over five quadratures, 6700 to 8200 under rounding-level changes of the input); the error is steep up to about $M=52$ at even and odd truncations, and at odd ones it changes sign between $M=55$ and 57. At $\eta=1$ the formulation for E along the grooves is not defined, and the one for H along the grooves has an error that alternates with the parity of $M$ and, at $M=80$ and 160, loses digits to the rounding of its eigenvalue solve (a property of this implementation).
#
# ## Caveats and open ends
#
# - One metallic grating, one angle, one map (Granet's sine map with the same $\eta$ on both segments, breakpoints at the walls).
# - The exponent $\nu$ is that of the quasi-static problem for an isolated wedge, used here to explain, not to predict, the rates. The gain of the stretched coordinate at $M=80$ is close to $(1-\eta)^{-2\nu}$ for gold only (one metal, and at $\eta=0.98$ also at the odd truncations 201 to 321; the dielectric of section 2 does not follow it), and no relation was found between $\nu$ and the measured slopes.
# - The references rest on fits to the tail of the exact modal method alone: $4\times10^{-12}$ for E and $8\times10^{-9}$ for H along the grooves. For H the fitted limit drifts with the choice of points (printed), and its uncertainty rests on extrapolating that drift as a power law whose exponent is itself still changing, with a factor of three as a judgment. The stretched coordinate agrees with both references within its own error (truncation and rounding), which is far larger than these uncertainties, so it does not test them. Errors below the uncertainties are not resolved.
# - With H along the grooves the error of the stretched coordinate depends on the parity of $M$ and is not monotone; statements about it hold at the truncations computed (up to 321), for this half-filled grating only, and no rate was established.
# - The tolerances of the checks were set with the results in view; the checks that require a large scatter at $\eta=1$ test this implementation, not the formulation.
