# %% [markdown]
# # Explicit concentric layers: where the interfaces matter
#
# A cylindrical tensor is a compact description of a material. An actual layered
# device contains many interfaces. Does the compact description preserve the
# complex fields, the work done by the sources, and the radiation that escapes?
# This notebook compares the two descriptions while holding the geometry,
# constituents, and excitation fixed.
#
# We first derive the radial equations and the effective tensor, then validate a
# normalized layer solver independently. Finally we examine two finite layer
# counts, both material terminations, the fields inside the stack, and the complete
# power budget. Agreement with an effective medium is a **model comparison**;
# numerical convergence and image resolution are different questions.
#
# **Scope:** monochromatic, two-dimensional $H_z$ polarization; infinite axial
# length; isotropic passive layers; vacuum core and exterior. The physical family
# uses published silver and isotropic alumina dispersion models at 365 nm, not a
# new material fit. Finite-height devices and a defined imaging operator come later.
# The calculation requires no private files or network access.

# %%
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import simpson
from scipy.special import hankel1, jv
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Wedge
from IPython.display import display, Markdown, Image

from layers import solve_layered_mode, make_bilayer_stack, effective_tensor
from hyperlens import solve_shell_mode
from angular import reconstruct
from materials import constituents, provenance, LAMBDA_UM

ROOT = Path.cwd()
FIGURES, RESULTS = ROOT/"figures", ROOT/"results"
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
K0, A, B, RHO, THETA, M = 2*np.pi, 1.0, 3.0, .85, .13, 120
EA, EB = map(complex, constituents())
ER, EP = effective_tensor(EA, EB, .5)
BLUE, ORANGE, GREEN, PURPLE, GOLD = "#2467a6", "#d56b36", "#168479", "#8257a6", "#aa8329"
PAPER, INK = "#fbfaf7", "#253444"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10.5,
    "axes.titlesize": 12, "axes.labelsize": 10.5,
    "figure.constrained_layout.use": True,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .18, "legend.frameon": False,
})
plt.ioff()
checks, figures, timings = [], [], {}


def check(name, error, tolerance):
    value = float(np.max(abs(error)))
    good = bool(np.isfinite(value) and value <= tolerance)
    checks.append({"name": name, "error": value, "tolerance": tolerance, "passed": good})
    print(f"{'PASS' if good else 'FAIL'} {name}: {value:.3e} <= {tolerance:.2e}")
    assert good, name


def relative(value, reference):
    return float(np.max(abs(np.asarray(value)-reference))/max(float(np.max(abs(reference))), 1e-300))


def save_figure(fig, stem, description):
    for extension in ("png", "svg"):
        path = FIGURES/f"04_{stem}.{extension}"
        fig.savefig(path)
        if extension == "svg":
            path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines())+"\n")
        figures.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    display(Image(filename=str(FIGURES/f"04_{stem}.png")),
            metadata={"image/png": {"alt": description}, "alt": description})


orders = np.arange(-M, M+1)
S = 2*jv(abs(orders), K0*RHO)*np.cos(orders*THETA)
CASES = {
    "vacuum": {"label": "Vacuum", "color": BLUE, "style": "-"},
    "effective": {"label": "Effective tensor", "color": INK, "style": "-"},
    "A16": {"label": "16 periods · Ag first", "periods": 16, "term": "A", "color": ORANGE, "style": "-"},
    "B16": {"label": "16 periods · alumina first", "periods": 16, "term": "B", "color": GREEN, "style": "-"},
    "A24": {"label": "24 periods · Ag first", "periods": 24, "term": "A", "color": ORANGE, "style": "--"},
    "B24": {"label": "24 periods · alumina first", "periods": 24, "term": "B", "color": GREEN, "style": "--"},
}
print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}")
print("exp(-i omega t); float64/complex128; one library thread")

# %% [markdown]
# ## 1. The same material experiment, with two terminations
#
# Distances are in $L_0=\lambda_0=0.365\,\mu\mathrm m$, so $k_0=2\pi$.
# The shell extends from $a=1$ to $b=3$. A unit cell has radial thickness
# $d=(b-a)/N$ and equal radial thicknesses of silver and alumina. **Ag first**
# means that a ray moving outward from the core encounters silver first;
# **alumina first** reverses each cell. Both choices have the same total radial
# filling fraction, shell thickness, and constituent values.
#
# A radial filling fraction is not an annular area fraction: outer layers have
# more area. The leading local laminate average uses radial thickness. Curvature
# and finite termination corrections are part of the discrepancy we are testing.
#
# The silver model reuses the published Rakic Lorentz–Drude parameters; alumina
# uses the isotropic single-pole model distributed with Meep. This is not a
# measured sample, crystalline sapphire's tensor, or a verified ultrathin-film
# model. Loss is retained. The exact frozen choices and future measurement
# operator are recorded in `EXPERIMENT_CONTRACT.md`.

# %%
material_rows = [("Silver", EA), ("Isotropic alumina", EB),
                 ("Effective radial", ER), ("Effective tangential", EP)]
display(Markdown("| Quantity at 365 nm | Relative permittivity |\n|---|---:|\n"+
                 "\n".join(f"| {name} | {e.real:.8f} + {e.imag:.8f}i |" for name, e in material_rows)))
fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.25]})
for ax, term, title in zip(axes[:2], ("A", "B"), ("Ag first", "Alumina first")):
    edges, eps = make_bilayer_stack(A, B, 16, EA, EB, termination=term)
    for i, e in enumerate(eps):
        ax.add_patch(Wedge((0, 0), edges[i+1], 0, 360, width=edges[i+1]-edges[i],
                           facecolor=ORANGE if e == EA else "#9fc9e2", edgecolor="none"))
    for r in (A, B):
        ax.add_patch(Circle((0, 0), r, fill=False, edgecolor=INK, lw=.7))
    ax.scatter(RHO*np.cos([-THETA, THETA]), RHO*np.sin([-THETA, THETA]), c=INK, s=15)
    ax.text(-.1, .42, "vacuum\ncore", ha="center", fontsize=9)
    ax.set(aspect="equal", xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), title=title)
    ax.set_axis_off()
edges, eps = make_bilayer_stack(A, B, 16, EA, EB)
axes[2].stairs(eps.real, edges, color=ORANGE, label=r"Re $\varepsilon$", lw=1.5)
axes[2].stairs(eps.imag, edges, color=GREEN, label=r"Im $\varepsilon$", lw=1.5)
axes[2].axhline(ER.real, color=INK, ls="--", label=r"Re $\varepsilon_r^{\rm eff}$")
axes[2].axhline(EP.real, color=BLUE, ls=":", label=r"Re $\varepsilon_\phi^{\rm eff}$")
axes[2].set(xlabel=r"Radius $r/\lambda_0$", ylabel="Relative permittivity", title="32 layers become one tensor?")
axes[2].legend(fontsize=8.5)
save_figure(fig, "geometry", "Two 16-period concentric stacks with identical radial filling, reversed inner terminations, and the actual constituent permittivity profile.")

# %% [markdown]
# ## 2. Derive the tensor, then retain every interface
#
# In the locally flat, small-period limit, tangential $E_\phi$ is approximately
# constant across a cell. Averaging $D_\phi=\varepsilon E_\phi$ gives
#
# $$\varepsilon_\phi^{\rm eff}=f\varepsilon_A+(1-f)\varepsilon_B.$$
#
# Normal $D_r$ is approximately constant, whereas $E_r=D_r/\varepsilon$ changes
# between materials. Therefore
#
# $$\frac1{\varepsilon_r^{\rm eff}}=\frac f{\varepsilon_A}+
# \frac{1-f}{\varepsilon_B}.$$
#
# These are complex averages. The signs of their real parts are opposite in this
# example, but loss is substantial; a lossless hyperbola is only a qualitative
# guide. Nothing in the averaging derivation guarantees finite-device transmission.
#
# In every isotropic layer write $H_z=h_m(r)e^{im\phi}$, suppressing
# $e^{-i\omega t}$. Maxwell's equations give, with electric fields in $Z_0H_\star$,
#
# $$E_r=-\frac{m h}{k_0\varepsilon r},\qquad
# E_\phi=-\frac{i h'}{k_0\varepsilon}=-\frac{i q}{k_0r},\qquad
# q=\frac r\varepsilon h'.$$
#
# In logarithmic radius $x=\ln r$ the state evolves as
#
# $$\frac{d}{dx}\begin{pmatrix}h\\q\end{pmatrix}=
# \begin{pmatrix}0&\varepsilon\\m^2/\varepsilon-k_0^2r^2&0\end{pmatrix}
# \begin{pmatrix}h\\q\end{pmatrix}.$$
#
# Across every interface, $h$ and $q$ are continuous: these are $H_z$ and
# tangential $E_\phi$. Normal $D_r$ is also continuous. Normal $E_r$ generally
# jumps, and its one-sided values must use the corresponding material.
# Concentric layers retain continuous rotational symmetry, so they do not mix
# angular orders. Off-axis sources excite many independent orders instead.
#
# We impose an outgoing Hankel wave in exterior vacuum and integrate inward.
# Its normalization is $h(b)=1$, with $q(b)=b k_0H_m^{(1)\prime}(k_0b)/H_m^{(1)}(k_0b)$.
# The tiny imaginary part is supplied by the exact positive Wronskian current
# $J_b=2/[\pi|H_m^{(1)}(k_0b)|^2]$. After each layer the two-component state is
# divided by its largest magnitude and its logarithmic scale is retained.
# This avoids an unscaled transfer-matrix product. It does not eliminate true
# resonances or cancellation when a tiny net current lies beneath large fields.

# %% [markdown]
# ## 3. Keep the source definition fixed
#
# Outside the source locations, but inside the vacuum core, each channel is
#
# $$h_m=S_mH_{|m|}^{(1)}(k_0r)+B_mJ_{|m|}(k_0r).$$
#
# $S_m$ describes prescribed source strength and $B_m$ is the regular response
# reflected by the device. If $(h_a,q_a)$ is the outgoing-normalized stack state,
# matching both interfaces yields
#
# $$D_m=J_{|m|}(k_0a)q_a-a k_0J_{|m|}'(k_0a)h_a,\qquad
# C_m=\frac{2iS_m}{\pi D_m}.$$
#
# The whole stack/exterior field is $C_m(h_m,q_m)$. For two equal coherent
# scalar $H_0^{(1)}$ line sources at $(\rho_s,\pm\theta_s)$,
#
# $$S_m=2J_{|m|}(k_0\rho_s)\cos(m\theta_s),\quad
# \rho_s=0.85,\quad\theta_s=0.13.$$
#
# This is the same magnetic-source interpretation of the scalar $H_z$ Green
# function as in Notebook 03. The source vector is held fixed, including its
# relative phase. The work done by that source may change because $B_m$ changes.
# Separately imposing the *total* boundary field $h(a)$ gives
# $T_D=1/h_a$, a different experiment. We show both transfers so the two
# conditions are not silently interchanged.

# %%
modes, coefficients_c, coefficients_b = {}, {}, {}
for key, case in CASES.items():
    start = time.perf_counter()
    if key == "vacuum":
        values = [solve_layered_mode(m, K0, [A, B], [1]) for m in range(M+1)]
    elif key == "effective":
        values = [solve_shell_mode(m, K0, A, B, ER, EP) for m in range(M+1)]
    else:
        edges, eps = make_bilayer_stack(A, B, case["periods"], EA, EB, termination=case["term"])
        case["edges"], case["eps"] = edges, eps
        values = [solve_layered_mode(m, K0, edges, eps) for m in range(M+1)]
    modes[key] = values
    cb = [values[abs(m)].source_coefficients(s) for m, s in zip(orders, S)]
    coefficients_c[key] = np.asarray([v[0] for v in cb])
    coefficients_b[key] = np.asarray([v[1] for v in cb])
    timings[key] = time.perf_counter()-start
    print(f"{case['label']}: {M+1} channels, {timings[key]:.2f} s")


def state_coefficients(key, radii):
    radii = np.asarray(radii, dtype=float)
    mode_list, c = modes[key], coefficients_c[key]
    if key == "effective":
        state = np.array([mode.profile(radii) for mode in mode_list]).transpose(1, 2, 0)
        return tuple(component[:, abs(orders)]*c for component in state)
    result = [mode_list[abs(m)].profile(radii, amplitude) for m, amplitude in zip(orders, c)]
    state = np.asarray(result).transpose(1, 2, 0)
    return state[0], state[1]


def field_coefficients(key, radii):
    radii = np.asarray(radii, dtype=float)
    h, q = state_coefficients(key, radii)
    eps_r = (np.where(radii <= B, ER, 1) if key == "effective"
             else modes[key][0].permittivity(radii))
    return h, -orders[None, :]*h/(K0*eps_r[:, None]*radii[:, None]), -1j*q/(K0*radii[:, None])

# %% [markdown]
# ## 4. Independent numerical controls before interpreting a layer effect
#
# Three controls test different potential errors. Splitting one homogeneous
# material into artificial layers should change nothing. Independent integration
# methods should produce the same complex matched field. Finally, a special-function
# construction should agree without using the ODE at all.
#
# In an isotropic layer the independent basis is
# $J_{|m|}(k_0\sqrt\varepsilon r),Y_{|m|}(k_0\sqrt\varepsilon r)$.
# We match this basis at each interface in arbitrary precision, then solve the
# two core continuity equations directly. The small selected examples below are
# accompanied by broader tests through $|m|=48$ in the test suite.
# Continuity residuals alone cannot validate a solver that imposes continuity by
# construction; these independent field comparisons are essential.

# %%
control_rows = []
rr = np.linspace(A, B, 71)
for e in (1.0, 2.4+.08j):
    for m in (0, 8, 32):
        reference = solve_shell_mode(m, K0, A, B, e, e, rtol=2e-12, atol=2e-14)
        reference_c, _ = reference.source_coefficients(jv(m, K0*RHO))
        reference_state = np.asarray(reference.profile(rr))*reference_c
        for count in (1, 13, 31):
            candidate = solve_layered_mode(m, K0, np.linspace(A, B, count+1),
                                            np.full(count, e))
            cc, _ = candidate.source_coefficients(jv(m, K0*RHO))
            value = np.asarray(candidate.profile(rr, cc))
            error = max(relative(v, ref) for v, ref in zip(value, reference_state))
            check(f"subdivision eps={e}, m={m}, layers={count}", error, 2e-8)
            control_rows.append({"type": "subdivision", "m": m, "layers": count, "error": error})

solver_rows = []
for key in ("A16", "B16", "A24", "B24"):
    c = CASES[key]
    for m in (0, 8, 20, 32, 96):
        source = jv(m, K0*RHO)
        production = modes[key][m]
        cp, _ = production.source_coefficients(source)
        reference = solve_layered_mode(m, K0, c["edges"], c["eps"],
                                        method="RK45", rtol=2e-12, atol=2e-14, max_step=.01)
        cr, _ = reference.source_coefficients(source)
        error = max(relative(v, ref) for v, ref in zip(production.profile(rr, cp), reference.profile(rr, cr)))
        check(f"independent RK45 {key}, m={m}", error, 3e-8)
        solver_rows.append({"case": key, "m": m, "relative_state_error": error})

# %%
import mpmath as mp


def bessel_reference(m, edges, eps, radii, source, digits):
    with mp.workdps(digits):
        k = mp.mpf(float(K0))
        radii_mp = [mp.mpf(float(r)) for r in edges]
        eps_mp = [mp.mpc(complex(e)) for e in eps]

        def basis(r, e):
            z = k*mp.sqrt(e)*r
            return mp.matrix([[mp.besselj(m, z), mp.bessely(m, z)],
                              [z/e*(mp.besselj(m-1, z)-mp.besselj(m+1, z))/2,
                               z/e*(mp.bessely(m-1, z)-mp.bessely(m+1, z))/2]])

        z = k*radii_mp[-1]
        y = mp.matrix([1, z*(mp.hankel1(m-1, z)-mp.hankel1(m+1, z))/(2*mp.hankel1(m, z))])
        weights = [None]*len(eps)
        for i in range(len(eps)-1, -1, -1):
            weights[i] = mp.lu_solve(basis(radii_mp[i+1], eps_mp[i]), y)
            y = basis(radii_mp[i], eps_mp[i])*weights[i]
        z = k*radii_mp[0]
        ja, ha = mp.besselj(m, z), mp.hankel1(m, z)
        qja = z*(mp.besselj(m-1, z)-mp.besselj(m+1, z))/2
        qha = z*(mp.hankel1(m-1, z)-mp.hankel1(m+1, z))/2
        cc, bb = mp.lu_solve(mp.matrix([[y[0], -ja], [y[1], -qja]]),
                             mp.mpc(complex(source))*mp.matrix([ha, qha]))
        state = []
        for r in radii:
            i = min(np.searchsorted(edges, r, side="right")-1, len(eps)-1)
            state.append(basis(mp.mpf(float(r)), eps_mp[i])*weights[i])
        return np.asarray([[complex(v[0]), complex(v[1])] for v in state]).T, complex(cc), complex(bb)


bessel_rows = []
for term, m in (("A", 0), ("B", 12)):
    edges, eps = make_bilayer_stack(A, B, 6, EA, EB, termination=term)
    probe = np.r_[A, (edges[:-1]+edges[1:])/2, B]
    source = jv(m, K0*RHO)
    low = bessel_reference(m, edges, eps, probe, source, 75)
    high = bessel_reference(m, edges, eps, probe, source, 110)
    precision_error = max(relative(low[0], high[0]), abs(low[1]-high[1])/abs(high[1]))
    check(f"Bessel precision refinement {term}, m={m}", precision_error, 2e-13)
    value = solve_layered_mode(m, K0, edges, eps)
    c, b = value.source_coefficients(source)
    error = max(*(relative(v, ref) for v, ref in zip(value.profile(probe), high[0])),
                abs(c-high[1])/abs(high[1]), abs(b-high[2])/max(abs(high[2]), 1e-100))
    check(f"independent Bessel matching {term}, m={m}", error, 2e-8)
    bessel_rows.append({"termination": term, "m": m, "periods": 6,
                       "digits": [75, 110], "precision_error": precision_error, "solver_error": error})

interface_rows = []
for key in ("A16", "B16", "A24", "B24"):
    for m in range(33):
        error = float(modes[key][m].interface_residuals().max())
        interface_rows.append({"case": key, "m": m, "relative_h_q_residual": error})
    check(f"all internal interfaces {key}", max(row["relative_h_q_residual"] for row in interface_rows if row["case"] == key), 1e-12)

fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.1))
for key in ("A16", "B16", "A24", "B24"):
    case = CASES[key]
    rows = [r for r in interface_rows if r["case"] == key]
    axes[0].semilogy([r["m"] for r in rows], [max(r["relative_h_q_residual"], 1e-17) for r in rows],
                     case["style"], color=case["color"], label=case["label"])
    rows = [r for r in solver_rows if r["case"] == key]
    axes[1].semilogy([r["m"] for r in rows], [r["relative_state_error"] for r in rows],
                     "o"+case["style"], color=case["color"], ms=4)
axes[0].set(xlabel="Angular order", ylabel="Scaled interface residual", title="Both continuous Maxwell traces")
axes[0].legend(fontsize=8)
axes[1].set(xlabel="Angular order", ylabel="Relative matched-state error", title="Independent RK45 versus production DOP853")
save_figure(fig, "numerical_validation", "Interface continuity and independent radial-method comparisons for both terminations and both layer counts.")

# %% [markdown]
# ## 5. Complex transfer: termination is part of the device
#
# We compare $T_D$ with the fixed-source response normalized by the *incident*
# inner trace, $T_S=C_m/[S_mH_{|m|}^{(1)}(k_0a)]$. The latter is computed with
# $S_m=1$ and is independent of the two-source spectral weighting. Neither
# quantity is a power transmission coefficient.
#
# Magnitude alone is incomplete: relative phases determine how channels
# interfere. Phase is displayed only above $10^{-10}$ of the maximum transfer
# magnitude in each plotted curve; dark-channel differences are evaluated using
# complex amplitudes, not an unstable phase.

# %%
band = np.arange(33)
transfers = {}
fig, axes = plt.subplots(2, 2, figsize=(12, 7.1), sharex=True)
for key in ("effective", "A16", "B16", "A24", "B24"):
    case = CASES[key]
    td = np.array([modes[key][m].transfer_dirichlet for m in band])
    ts = np.array([modes[key][m].source_coefficients(1)[0]/hankel1(m, K0*A) for m in band])
    transfers[key] = {"dirichlet": td, "source_trace": ts}
    for column, value in enumerate((td, ts)):
        axes[0, column].semilogy(band, abs(value), case["style"], color=case["color"], label=case["label"])
        phase = np.unwrap(np.angle(value))
        phase[abs(value) < 1e-10*np.max(abs(value))] = np.nan
        axes[1, column].plot(band, phase, case["style"], color=case["color"])
axes[0, 0].set(title="Imposed total inner field", ylabel=r"$|T_D|$")
axes[0, 1].set(title="Fixed source, incident-trace normalization", ylabel=r"$|T_S|$")
axes[0, 0].legend(fontsize=8.5)
for ax in axes[1]:
    ax.set(xlabel=r"Angular order $|m|$", ylabel="Unwrapped phase (rad)")
save_figure(fig, "complex_transfer", "Magnitude and phase of fixed-boundary and fixed-source transfers; the effective medium and two layer counts use the same constituents and filling.")

# %% [markdown]
# A positive-permittivity control checks that the comparison is not restricted
# to a negative-permittivity mechanism. We use the explicitly mathematical pair
# $(2.25,4)$, the same geometry and equal radial filling, and 16 periods in both
# terminations. Its local effective tensor is elliptic. Numerical validation
# does not require this finite stack to agree perfectly with the average.

# %%
positive = {}
positive_er, positive_ep = effective_tensor(2.25, 4, .5)
for key in ("effective", "A", "B"):
    if key == "effective":
        values = [solve_shell_mode(m, K0, A, B, positive_er, positive_ep) for m in band]
    else:
        e, p = make_bilayer_stack(A, B, 16, 2.25, 4, termination=key)
        values = [solve_layered_mode(m, K0, e, p) for m in band]
    positive[key] = np.array([v.source_coefficients(1)[0]/hankel1(v.m, K0*A) for v in values])
fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.0))
for key, color, label in (("effective", INK, "Effective tensor"), ("A", ORANGE, "2.25 first"), ("B", GREEN, "4 first")):
    value = positive[key]
    axes[0].semilogy(band, abs(value), color=color, label=label)
    phase = np.unwrap(np.angle(value))
    phase[abs(value) < 1e-10*np.max(abs(value))] = np.nan
    axes[1].plot(band, phase, color=color)
axes[0].set(xlabel="Angular order", ylabel=r"$|T_S|$", title="Positive constituent control")
axes[0].legend()
axes[1].set(xlabel="Angular order", ylabel="Phase (rad)", title="Its phase also depends on interfaces")
save_figure(fig, "positive_control", "A positive-permittivity bilayer control compares its own derived elliptic average with both finite terminations.")

# %% [markdown]
# ## 6. Inside the stack: continuous magnetic field, changing slopes
#
# The next profiles use the actual two-source coefficient for one angular
# channel at a time. The gray bands mark silver layers in the Ag-first stack.
# $H_z$ is continuous but its derivative changes because $h'=\varepsilon q/r$.
# The microscopic oscillations are physical solutions of the declared layered
# problem; they should not be dismissed as numerical noise merely because a
# smooth effective-medium profile lacks them.

# %%
radial_r = np.linspace(A, B, 1801)
radial_profiles = {}
fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True)
for row, m in enumerate((4, 20)):
    source = 2*jv(m, K0*RHO)*np.cos(m*THETA)
    for key in ("effective", "A16", "B16"):
        mode, case = modes[key][m], CASES[key]
        c, _ = mode.source_coefficients(source)
        h = (mode.profile(radial_r)[0]*c if key == "effective" else mode.profile(radial_r, c)[0])
        radial_profiles[f"{key}_m{m}"] = h
        axes[row, 0].plot(radial_r, abs(h), color=case["color"], label=case["label"], lw=1.5)
        phase = np.unwrap(np.angle(h))
        phase[abs(h) < 1e-10*max(abs(h))] = np.nan
        axes[row, 1].plot(radial_r, phase, color=case["color"], lw=1.5)
    for ax in axes[row]:
        edges, eps = CASES["A16"]["edges"], CASES["A16"]["eps"]
        for i, e in enumerate(eps):
            if e == EA:
                ax.axvspan(edges[i], edges[i+1], color=INK, alpha=.045, zorder=0)
    axes[row, 0].set(ylabel=r"$|h_m|$", title=f"Angular channel m={m}: amplitude")
    axes[row, 1].set(ylabel="Phase (rad)", title=f"Angular channel m={m}: phase")
axes[0, 0].legend(fontsize=8.5)
for ax in axes[1]:
    ax.set_xlabel(r"Radius $r/\lambda_0$")
save_figure(fig, "radial_fields", "Actual channel amplitudes and phases inside the 16-period stack; shaded bands identify silver in the Ag-first termination.")

# %% [markdown]
# ## 7. The same coherent source pair on a common field scale
#
# These are full angular reconstructions, not a single selected mode. All panels
# share one absolute color scale. The blank core excludes the source singularities
# and is not a zero-field prediction. The exterior field is shown through
# $r=4.2$. We do not identify $|H_z|$ with detector intensity or label two bright
# features as resolved images. Notebook 06 applies the separately declared
# collection and pixel measurement.

# %%
map_edges_r = np.linspace(A, 4.2, 221)
map_edges_phi = np.linspace(0, 2*np.pi, 641)
map_r = (map_edges_r[:-1]+map_edges_r[1:])/2
map_phi = (map_edges_phi[:-1]+map_edges_phi[1:])/2
map_keys = ("vacuum", "effective", "A16", "B16")
map_h = {key: reconstruct(state_coefficients(key, map_r)[0], orders, map_phi) for key in map_keys}
maximum = max(float(np.max(abs(h))) for h in map_h.values())
norm = LogNorm(vmin=maximum*1e-4, vmax=maximum)
xx, yy = map_edges_r[:, None]*np.cos(map_edges_phi), map_edges_r[:, None]*np.sin(map_edges_phi)
fig, axes = plt.subplots(2, 2, figsize=(10.9, 9.5))
for ax, key in zip(axes.flat, map_keys):
    artist = ax.pcolormesh(xx, yy, abs(map_h[key]), shading="flat", norm=norm, cmap="magma", rasterized=True)
    for r in (A, B):
        ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="#a4afb7", lw=.7))
    ax.scatter(RHO*np.cos([-THETA, THETA]), RHO*np.sin([-THETA, THETA]), color=ORANGE, s=13)
    ax.set(aspect="equal", title=CASES[key]["label"], xlim=(-4.2, 4.2), ylim=(-4.2, 4.2),
           xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$")
    ax.grid(False)
fig.colorbar(artist, ax=axes, shrink=.78, label=r"$|H_z|/H_\star$ · one common scale")
save_figure(fig, "source_fields", "Vacuum, derived effective medium, and both explicit terminations under identical coherent sources; all field panels share one absolute logarithmic scale.")

# %% [markdown]
# ## 8. Which layers absorb the source work?
#
# With $j_m=\mathrm{Im}(h_m^*q_m)$, the radial equations imply
#
# $$\frac{dj_m}{d\ln r}=-\mathrm{Im}\varepsilon
# \left(|q_m|^2+\frac{m^2}{|\varepsilon|^2}|h_m|^2\right).$$
#
# Integrate the positive right-hand loss density separately inside each layer
# and multiply by $\pi/k_0$ to obtain absorbed power per axial length in
# $Z_0H_\star^2L_0$. No quadrature interval crosses a material discontinuity.
# The stable outward power is $P_{\rm out}=(\pi/k_0)\sum_mJ_b|C_m|^2$.
# Independently, the complete matched core field gives
#
# $$P_{\rm source}=\frac2{k_0}\sum_m
# \left(|S_m|^2+\mathrm{Re}(S_mB_m^*)\right).$$
#
# The interference term includes backaction. We compare it with radiation plus
# integrated Joule heating. Tiny individual high-order currents can be lost to
# cancellation; the total over this converged source spectrum is what is checked.
# This is not a claim that every exponentially small individual flux is resolved.

# %%
power_rows, layer_power, quadrature_rows = [], {}, []
for key, case in CASES.items():
    c = coefficients_c[key]
    out = float(np.pi/K0*np.sum([modes[key][abs(m)].output_current(v) for m, v in zip(orders, c)]))
    estimates = []
    if key == "effective":
        for count in (501, 1001, 2001):
            x = np.linspace(np.log(A), np.log(B), count)
            r = np.exp(x)
            r[0], r[-1] = A, B
            h, q = state_coefficients(key, r)
            density = EP.imag*abs(q)**2 + orders[None, :]**2*ER.imag/abs(ER)**2*abs(h)**2
            estimates.append(float(np.pi/K0*simpson(np.sum(density, axis=1), x=x)))
        losses = np.array([estimates[-1]])
    else:
        for count in (12, 24, 40):
            losses = sum((modes[key][abs(m)].layer_absorption(v, count) for m, v in zip(orders, c)),
                         np.zeros(len(modes[key][0].eps)))
            estimates.append(float(losses.sum()))
    layer_power[key] = losses
    stable_input = out+estimates[-1]
    core = float(2/K0*np.sum(abs(S)**2+np.real(S*coefficients_b[key].conj())))
    budget_error = abs(core-stable_input)/stable_input
    quad_error = abs(estimates[-1]-estimates[-2])/stable_input
    check(f"source work = radiation + Joule loss: {key}", budget_error, 2e-7)
    check(f"independent loss quadrature: {key}", quad_error, 2e-7)
    power_rows.append({"case": key, "source_power_core": core, "source_power_stable": stable_input,
                       "output_power": out, "absorbed_power": estimates[-1],
                       "radiative_fraction": out/stable_input, "relative_budget_error": budget_error})
    quadrature_rows.append({"case": key, "absorbed_power_estimates": estimates, "relative_refinement_error": quad_error})
display(Markdown("| Device | Source work | Outward power | Absorbed power | Radiative fraction |\n"
                 "|---|---:|---:|---:|---:|\n"+"\n".join(
    f"| {CASES[r['case']]['label']} | {r['source_power_stable']:.7f} | {r['output_power']:.7f} | "
    f"{r['absorbed_power']:.7f} | {r['radiative_fraction']:.6f} |" for r in power_rows)))
fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.7))
for key in ("A16", "B16"):
    case = CASES[key]
    centers = (case["edges"][1:]+case["edges"][:-1])/2
    axes[0].bar(centers, layer_power[key], width=np.diff(case["edges"])*.83,
                color=case["color"], alpha=.78, label=case["label"])
axes[0].set(xlabel=r"Layer-center radius $r/\lambda_0$", ylabel="Absorbed power per axial length",
            title="Resolve the loss layer by layer")
axes[0].legend(fontsize=8.5)
positions = np.arange(len(power_rows))
out = np.array([r["output_power"] for r in power_rows])
loss = np.array([r["absorbed_power"] for r in power_rows])
axes[1].bar(positions, out, color=BLUE, label="Radiated")
axes[1].bar(positions, loss, bottom=out, color=ORANGE, label="Absorbed")
axes[1].scatter(positions, [r["source_power_core"] for r in power_rows], marker="_", c=INK, s=130, label="Direct source work")
axes[1].set(xticks=positions, xticklabels=["Vacuum", "EMA", "Ag16", "Al16", "Ag24", "Al24"],
            ylabel="Power per axial length", title="Fixed strengths do not fix source work")
axes[1].legend(fontsize=8.5)
save_figure(fig, "power_budget", "Layer-resolved Joule heating and the independently checked source-work budget; both terminations preserve the same complex source strengths.")

# %% [markdown]
# A second comparison rescales the **entire coherent source vector** to unit
# total work. All fields are multiplied by $1/\sqrt{P_{\rm source}}$ and all
# powers by $1/P_{\rm source}$. We do not normalize the two emitters separately.
# This removes a change in source work as an explanation of a brighter output,
# while preserving the device's redistribution of that work. The resulting
# radiated fraction is still not collection efficiency or image resolution.

# %%
fig, ax = plt.subplots(figsize=(10.0, 4.0))
fractions = np.array([r["radiative_fraction"] for r in power_rows])
ax.bar(positions, fractions, color=BLUE, label="Radiated per unit source work")
ax.bar(positions, 1-fractions, bottom=fractions, color=ORANGE, alpha=.75, label="Absorbed per unit source work")
ax.set(xticks=positions, xticklabels=["Vacuum", "Effective", "Ag first · 16", "Al first · 16", "Ag first · 24", "Al first · 24"],
       ylim=(0, 1.05), ylabel="Fraction of total coherent source work", title="One global source rescaling")
ax.legend(loc="upper right", fontsize=8.5)
save_figure(fig, "fixed_work", "Radiated and absorbed fractions after one global coherent-source rescaling to unit work; no independent emitter normalization is performed.")

# %% [markdown]
# ## 9. Converge the reconstructed fields, not just total power
#
# The production reference retains $|m|\le120$. We compare cutoffs 64, 80, 96,
# and 112 on radii throughout every stack and in the exterior, at two angular
# grid offsets. Each complex field component uses its own maximum reference
# amplitude as the error scale. This catches a small component that would be
# hidden by normalizing everything to the largest magnetic field.
#
# This finite-reference comparison is a numerical Cauchy check, not an infinite-tail
# theorem. It is specific to the declared nonzero source gap. Layer count is a
# separate physical-model parameter; changing it is not a radial solver tolerance.

# %%
cutoff_rows = []
for key in CASES:
    radii = np.r_[np.linspace(A, B, 49), 3.15, 4.2]
    coeff = field_coefficients(key, radii)
    for cutoff in (64, 80, 96, 112):
        errors = []
        mask = abs(orders) > cutoff
        for offset in (0.0, .217):
            phi = 2*np.pi*np.arange(1024)/1024+offset
            for component in coeff:
                ref = reconstruct(component, orders, phi)
                tail = reconstruct(component[:, mask], orders[mask], phi)
                errors.append(float(np.max(abs(tail))/max(float(np.max(abs(ref))), 1e-300)))
        error = max(errors)
        cutoff_rows.append({"case": key, "cutoff": cutoff, "reference_cutoff": M,
                            "worst_relative_field_error": error})
    check(f"three-component angular truncation {key}", error, 5e-7)

fig, ax = plt.subplots(figsize=(10.0, 4.4))
for key, case in CASES.items():
    rows = [r for r in cutoff_rows if r["case"] == key]
    ax.semilogy([r["cutoff"] for r in rows], [r["worst_relative_field_error"] for r in rows],
                "o"+case["style"], color=case["color"], label=case["label"], ms=4)
ax.axhline(5e-7, color=INK, ls=":", lw=1, label="Declared numerical gate")
ax.set(xlabel="Retained angular cutoff", ylabel="Worst relative complex-field discrepancy",
       title="All field components, shell and exterior, two angular grid offsets")
ax.legend(ncols=2, fontsize=8.5)
save_figure(fig, "angular_convergence", "Angular-cutoff convergence of all reconstructed field components against the finite order-120 reference.")

# %% [markdown]
# ## 10. What this comparison establishes
#
# The explicit solver solves the same Maxwell interface problem with a different
# constitutive description. The constant-tensor model suppresses the microscopic
# field variation and retains only the leading local average. Reversing a finite
# stack's termination changes its response even though the tensor average is
# unchanged. That is a physical distinction once the numerical controls pass.
#
# The power table keeps source work, radiation, and positive material heating
# separate. The physical material model includes appreciable loss; a higher
# channel amplitude cannot be interpreted as inexpensive information transfer.
# Neither the sign of the effective tensor nor an exterior field map establishes
# a resolved image. These examples have not been selected to optimize imaging.
#
# **Verified here:** the specified layered model, source matching, internal
# continuity, homogeneous subdivision, selected independent Bessel and ODE
# comparisons, positive layer loss, the total source-work budget, and a finite
# angular-reference convergence check. The companion tests also check direct
# Maxwell residuals and an independent physical-radius Joule integral.
#
# **Not established:** sample-specific optical constants, atomically thin-film
# accuracy, nonlocal material response, a universal homogenization length scale,
# arbitrary high-order resonances, finite axial behavior, or camera resolution.
# Notebook 05 tests model discrepancy systematically along two layer-count
# sequences and both terminations. Notebook 06 applies the frozen measurement.
#
# ### Public references
#
# - Jacob, Alekseyev, and Narimanov, [Optical Hyperlens (2006), Section 4](https://arxiv.org/html/physics/0607277v1),
#   motivates the concentric-layer realization and its local effective tensor.
# - [Meep material documentation](https://meep.readthedocs.io/en/latest/Materials/)
#   states the passive dispersion convention; [Meep's constituent library](https://github.com/NanoComp/meep/blob/master/python/materials.py)
#   provides the published model parameters reused here. Silver provenance is
#   [Rakic et al., Applied Optics 37, 5271 (1998)](https://doi.org/10.1364/AO.37.005271).
# - [NIST DLMF, Bessel Wronskians §10.5](https://dlmf.nist.gov/10.5)
#   provides the identities behind outgoing current and the matching numerator.
#
# All equations and numerical controls needed for this notebook are stated here;
# the earlier notebooks provide a longer explanation of evanescence and angular
# representation labels.

# %%
summary = {
    "schema": "hyperlens-nb04-v1", "material_provenance": provenance(),
    "conventions": {"time": "exp(-i omega t)", "k0": K0, "length_unit_um": LAMBDA_UM,
                    "polarization": "Hz; no axial dependence; mu_r=1",
                    "power_per_axial_length_unit": "Z0 H_star^2 L0",
                    "source": "two equal coherent scalar H0 line sources; same magnetic-source interpretation as NB03"},
    "geometry": {"a": A, "b": B, "rho": RHO, "half_angle": THETA, "fill_a": .5},
    "eps_a": [EA.real, EA.imag], "eps_b": [EB.real, EB.imag],
    "effective_eps_r": [ER.real, ER.imag], "effective_eps_phi": [EP.real, EP.imag],
    "angular_reference_cutoff": M,
    "solver": {"method": "DOP853", "rtol": 1e-10, "atol": 1e-12, "max_log_step": .05,
               "normalization": "state scaled at every interface; logarithmic amplitude retained"},
    "checks": checks, "subdivision": control_rows, "independent_solver": solver_rows,
    "bessel_references": bessel_rows, "interface_residuals": interface_rows,
    "power_budget": power_rows, "loss_quadrature": quadrature_rows,
    "angular_cutoff": cutoff_rows, "channel_build_seconds": timings,
    "matching_condition_max": {key: max(v.matching_condition for v in values) for key, values in modes.items()},
    "map_amplitude_limits": [norm.vmin, norm.vmax], "figures": figures,
    "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                 "matplotlib": matplotlib.__version__, "mpmath": mp.__version__},
    "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (ROOT/"layers.py", ROOT/"materials.py", ROOT/"hyperlens.py",
                                   ROOT/"angular.py", ROOT/"evanescent.py", ROOT/"_build"/"nb04.py")},
}
(RESULTS/"nb04_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
arrays = {"orders": orders, "source_coefficients": S, "map_radius": map_r, "map_phi": map_phi,
          "radial_profile_radius": radial_r, "transfer_orders": band}
for key in CASES:
    arrays[f"{key}_outer_coefficients"] = coefficients_c[key]
    arrays[f"{key}_core_regular_coefficients"] = coefficients_b[key]
    arrays[f"{key}_layer_absorption"] = layer_power[key]
    if "edges" in CASES[key]:
        arrays[f"{key}_edges"] = CASES[key]["edges"]
        arrays[f"{key}_eps"] = CASES[key]["eps"]
    if key in transfers:
        for name, value in transfers[key].items():
            arrays[f"{key}_{name}_transfer"] = value
for key, value in map_h.items():
    arrays[f"{key}_map_hz"] = value
for key, value in radial_profiles.items():
    arrays[f"{key}_radial_hz"] = value
for key, value in positive.items():
    arrays[f"positive_{key}_transfer"] = value
np.savez_compressed(RESULTS/"nb04_fields.npz", **arrays)
display(Markdown(f"**Execution record:** {len(checks)} embedded checks passed. "
                 f"{len(figures)//2} figures saved as PNG and SVG; complex fields, transfers, "
                 "layer losses, convergence records, material provenance, versions, and source hashes are stored."))
