# %% [markdown]
# # The ideal hyperlens: a finite shell, real interfaces, and a power budget
#
# A fine angular pattern has a large wave number along a small circle. In vacuum, that can
# make its radial field mostly evanescent. A hyperbolic material changes the radial wave
# equation: the same angular pattern can oscillate inside the material. As the radius grows,
# its tangential wave number decreases. This is the appealing geometric idea of a hyperlens.
#
# But a material dispersion curve is not a complete device. What enters at the inner surface?
# What reflects? How much reaches the exterior? Does the relative phase of the angular
# components still describe the original pattern? We will answer these questions for a finite
# annulus with an ideal, local effective permittivity.
#
# **Route:** geometry and Maxwell's equations → angular channels → two ways of driving a shell
# → finite-shell transfer → two coherent sources → energy accounting → independent convergence.
#
# **Scope.** This is a monochromatic, two-dimensional Maxwell calculation for an infinitely
# long cylindrical shell. Its tensor follows the radial and azimuthal directions. The word
# *ideal* means that we assign a homogeneous local tensor; it does not mean reflectionless,
# lossless in every example, or a perfect imager. Explicit material layers, a finite axial
# length, illumination by an electric source, and a detector resolution criterion come later.
# No private reference files or network access are needed to run the notebook.

# %%
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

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
from matplotlib.patches import Circle, FancyBboxPatch
from IPython.display import display, Markdown, Image

from hyperlens import solve_shell_mode
from angular import reconstruct, project_uniform
from evanescent import cylindrical_current, cylindrical_profile

ROOT = Path.cwd()
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
K0, A, B = 2*np.pi, 1.0, 3.0
RHO, THETA, M = 0.85, 0.13, 120
BLUE, ORANGE, GREEN, PURPLE, GOLD = "#2467a6", "#d56b36", "#168479", "#8257a6", "#aa8329"
PAPER, INK = "#fbfaf7", "#253444"
CASES = {
    "vacuum": {"label": "Vacuum", "eps_r": 1, "eps_phi": 1, "color": BLUE},
    "elliptic": {"label": "Elliptic (1, 2)", "eps_r": 1, "eps_phi": 2, "color": PURPLE},
    "hyperbolic": {"label": "Hyperbolic (−1, 2)", "eps_r": -1, "eps_phi": 2, "color": ORANGE},
    "lossy": {"label": "Hyperbolic + loss", "eps_r": -1+0.03j, "eps_phi": 2+0.03j, "color": GREEN},
    "near_radial": {"label": "Near-radial (−20, 1)", "eps_r": -20, "eps_phi": 1, "color": GOLD},
}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10.5,
    "axes.titlesize": 12, "axes.labelsize": 10.5,
    "figure.constrained_layout.use": True,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.18, "legend.frameon": False,
})
plt.ioff()
checks, figure_paths, timings = [], [], {}


def check(name, error, tolerance):
    value = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(value) and value <= tolerance)
    checks.append({"name": name, "error": value, "tolerance": float(tolerance), "passed": passed})
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {value:.3e} <= {tolerance:.2e}")
    assert passed, name


def save_figure(fig, stem, description):
    for extension in ("png", "svg"):
        path = FIGURES/f"03_{stem}.{extension}"
        fig.savefig(path)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
        figure_paths.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    display(Image(filename=str(FIGURES/f"03_{stem}.png")),
            metadata={"image/png": {"alt": description}, "alt": description})


def scaled_error(value, reference):
    return float(np.max(abs(value-reference))/max(float(np.max(abs(reference))), 1e-300))


def source_spectrum(orders, angle=0.0):
    return 2*jv(abs(orders), K0*RHO)*np.cos(orders*THETA)*np.exp(-1j*orders*angle)


def build_channels(key):
    start = time.perf_counter()
    case = CASES[key]
    result = [solve_shell_mode(m, K0, A, B, case["eps_r"], case["eps_phi"])
              for m in range(M+1)]
    timings[key] = time.perf_counter()-start
    print(f"{case['label']}: {M+1} nonnegative channels in {timings[key]:.2f} s")
    return result


orders = np.arange(-M, M+1)
S = source_spectrum(orders)
modes = {}
print(f"Python {platform.python_version()}; NumPy {np.__version__}; SciPy {scipy.__version__}")
print("lambda0 = 1; exp(-i omega t); float64/complex128; one computational thread.")

# %% [markdown]
# ## 1. What curvature preserves, and what it changes
#
# Every field has time dependence $e^{-i\omega t}$, suppressed below. Lengths are in vacuum
# wavelengths, so $k_0=2\pi$. We use $H_z$ polarization, no $z$ dependence, and relative
# permeability one. The core $r<a=1$ and exterior $r>b=3$ are vacuum.
#
# Inside the shell,
#
# $$\boldsymbol\varepsilon=
# \varepsilon_r\,\mathbf e_r\mathbf e_r+
# \varepsilon_\phi\,\mathbf e_\phi\mathbf e_\phi+
# \varepsilon_z\,\mathbf e_z\mathbf e_z.$$
#
# Only the first two components enter this polarization. Their directions rotate with
# position; this is not a fixed Cartesian anisotropy. The whole device is rotationally
# symmetric, so an angular harmonic $e^{im\phi}$ stays in its own integer channel $m$.
# As in Notebook 02, these are the characters of SO(2). The local tangential wave number is
# $k_\phi=m/r$, even though $m$ itself does not change.
# The same conservation holds for explicit concentric **isotropic** layers: each interface
# respects rotations even though the permittivity jumps with radius. An off-axis source
# generally excites many $m$ sectors; this is source selection, not mixing of sectors by the
# device. The mirror symmetry discussed in Notebook 02 also relates opposite orders here.
# For the magnetic component the physical mirror is $h_z(r,\phi)\mapsto-h_z(r,-\phi)$,
# including its axial-vector sign. Diagonal passive loss does not remove this spatial symmetry.
# Our shared notation reserves $p$ for radial branches, $\nu$ for radial Bessel order, and
# $\beta$ for axial propagation; the present model has $\beta=0$.
#
# A local plane-wave substitution gives
#
# $$\frac{k_r^2}{\varepsilon_\phi}+
#   \frac{k_\phi^2}{\varepsilon_r}=k_0^2.$$
#
# Positive components give an ellipse. For $\varepsilon_r<0$ and $\varepsilon_\phi>0$,
# the curve is a hyperbola and admits real $k_r$ for arbitrarily large $|k_\phi|$ within
# this *local effective-medium model*. This is a statement about bulk propagation, not
# a promise that a finite device transmits every angular component.
#
# We declare five controls before inspecting their fields: vacuum $(1,1)$; an elliptic
# shell $(1,2)$; a sign-flipped hyperbolic shell $(-1,2)$; that shell with $+0.03i$ added
# to both components; and a near-radial comparison $(-20,1)$. The ordered pairs mean
# $(\varepsilon_r,\varepsilon_\phi)$. The last case reduces the angular dependence of
# $k_r$, but still has interfaces. These are single-frequency benchmark values, not
# fitted materials. Physical negative permittivity requires frequency dispersion; we
# make no broadband, energy-density, or group-speed claim from these constants.
# In the next notebook, actual isotropic constituent values and their layer fractions will
# determine a second set of effective tensors: radial permittivity is the harmonic mean,
# tangential permittivity the arithmetic mean. Those constituent-derived benchmarks will be
# compared with explicit stacks made from exactly the same constituents. They do not
# retroactively turn these five deliberately chosen mathematical controls into fabricated
# materials, nor require those controls to coincide with the later effective tensors.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0))
ax = axes[0]
ax.add_patch(Circle((0, 0), B, facecolor="#e6ddd0", edgecolor=INK, lw=1))
ax.add_patch(Circle((0, 0), A, facecolor=PAPER, edgecolor=INK, lw=1))
for angle in (-THETA, THETA):
    ax.plot([0, B*np.cos(angle)], [0, B*np.sin(angle)], "--", color=ORANGE, lw=1)
    ax.scatter(RHO*np.cos(angle), RHO*np.sin(angle), s=25, color=ORANGE, zorder=4)
ax.annotate("two sources", (RHO, 0), (-2.6, -1.1),
            arrowprops={"arrowstyle": "->", "color": INK}, fontsize=9)
ax.text(-0.15, 0.45, "vacuum\ncore", ha="center", fontsize=9)
ax.text(-1.75, 1.5, "tensor\nshell", ha="center", fontsize=9)
ax.text(0, 3.25, "outgoing vacuum", ha="center", fontsize=9)
ax.annotate("", (2.1, 1.2), (1.55, 0.89), arrowprops={"arrowstyle": "->", "color": ORANGE})
ax.annotate("", (1.25, 1.4), (1.55, 0.89), arrowprops={"arrowstyle": "->", "color": BLUE})
ax.text(2.15, 1.2, r"$\varepsilon_r$", color=ORANGE)
ax.text(0.95, 1.48, r"$\varepsilon_\phi$", color=BLUE)
ax.set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.65), aspect="equal", title="A finite annulus")
ax.set_axis_off()
t = np.linspace(0, 2*np.pi, 500)
axes[1].plot(np.cos(t), np.sin(t), color=BLUE, label="Vacuum")
axes[1].plot(np.cos(t), np.sqrt(2)*np.sin(t), color=PURPLE, label="Elliptic")
u = np.linspace(-2.3, 2.3, 500)
for sign in (-1, 1):
    axes[1].plot(u, sign*np.sqrt(2*(1+u*u)), color=ORANGE,
                 label="Hyperbolic" if sign == 1 else None)
axes[1].set(xlim=(-2.4, 2.4), ylim=(-3.5, 3.5), xlabel=r"$k_\phi/k_0$",
            ylabel=r"$k_r/k_0$", title="Local dispersion")
axes[1].legend(fontsize=9, loc="upper center")
r = np.linspace(A, 4.5, 500)
for key in ("vacuum", "elliptic", "hyperbolic"):
    c = CASES[key]
    kr2 = np.where(r <= B, c["eps_phi"]*(1-(12/(K0*r))**2/c["eps_r"]),
                   1-(12/(K0*r))**2)
    axes[2].plot(r, kr2, color=c["color"], label=c["label"])
axes[2].axhspan(-6, 0, color=BLUE, alpha=0.07)
axes[2].axhline(0, color=INK, lw=0.7)
axes[2].axvline(B, color=INK, ls=":", lw=1)
axes[2].set(xlim=(A, 4.5), ylim=(-6, 10), xlabel=r"Radius $r/\lambda_0$",
            ylabel=r"Local $k_r^2/k_0^2$", title=r"Same $m=12$, different media")
axes[2].text(1.1, -4.8, "local evanescent region", color=BLUE, fontsize=9)
axes[2].text(3.06, 8.2, "b", fontsize=9)
save_figure(fig, "geometry_dispersion", "Finite annulus geometry, elliptic and hyperbolic dispersion, and local radial wave-number squared for angular order twelve.")

# %% [markdown]
# ### Four questions, one matched field
#
# It helps to separate the *questions* asked of a hyperlens: which channels are excited,
# what happens through the shell, which channels escape into the exterior, and what is
# observed. These are not four independent transmission factors. Reflections alter the
# field acting back on the source, so the first three stages are solved as one boundary-value
# problem with the same source and outgoing condition. The last stage samples that already
# matched field. Here it is an observation circle; a calibrated detector model comes later.
# In particular, a large bulk radial wave number says little by itself about source work,
# exterior power, or the relative phases needed to preserve a two-feature pattern.

# %%
fig, ax = plt.subplots(figsize=(12.8, 3.15))
stage_x = [0.0, 3.15, 6.3, 9.45]
stage_titles = ["Source excitation", "Radial propagation", "Exterior extraction", "Observation"]
stage_details = ["fixed source strength\nmany angular sectors", "phase + attenuation\ninside the finite shell",
                 "outgoing vacuum\nbarrier + interface", "sample the matched field\ndetector model comes later"]
for x, title, detail, color in zip(stage_x, stage_titles, stage_details, (BLUE, ORANGE, GREEN, PURPLE)):
    ax.add_patch(FancyBboxPatch((x, .75), 2.65, 1.35, boxstyle="round,pad=.08",
                               facecolor=color, alpha=.1, edgecolor=color, lw=1.5))
    ax.text(x+1.325, 1.76, title, ha="center", va="center", fontsize=11, fontweight="bold", color=color)
    ax.text(x+1.325, 1.19, detail, ha="center", va="center", fontsize=10, linespacing=1.5)
for index in range(3):
    ax.annotate("", (stage_x[index+1]-.12, 1.43), (stage_x[index]+2.77, 1.43),
                arrowprops={"arrowstyle": "<->" if index < 2 else "->", "color": INK, "lw": 1.5})
ax.plot([0, 0, 8.95, 8.95], [.53, .42, .42, .53], color=INK, lw=1.2)
ax.text(4.48, .08, "One matched boundary-value problem: reflections couple excitation and extraction",
        ha="center", va="center", fontsize=10)
ax.set(xlim=(-.25, 12.35), ylim=(-.2, 2.4))
ax.set_axis_off()
save_figure(fig, "matched_problem", "Excitation, radial propagation, and exterior extraction belong to one matched boundary-value problem; observation samples its outgoing field.")

# %% [markdown]
# ## 2. Derive the radial problem from Maxwell's equations
#
# Write $H_z=h_m(r)e^{im\phi}$. Normalize magnetic field by a common $H_\star$ and
# electric field by $Z_0H_\star$, where $Z_0$ is the vacuum impedance.
# Ampère's law $\nabla\times\mathbf H=-i\omega\varepsilon_0
# \boldsymbol\varepsilon\mathbf E$ gives
#
# $$e_r=-\frac{m h_m}{k_0\varepsilon_r r},\qquad
#   e_\phi=-\frac{i h_m'}{k_0\varepsilon_\phi}.$$
#
# Substituting into the $z$ component of Faraday's law yields
#
# $$\frac1r\frac{d}{dr}\left(\frac r{\varepsilon_\phi}h_m'\right)
# +\left(k_0^2-\frac{m^2}{\varepsilon_r r^2}\right)h_m=0.$$
#
# For constant cylindrical tensor components,
#
# $$h_m''+\frac1r h_m'+
# \left(k_0^2\varepsilon_\phi-
#       \frac{m^2\varepsilon_\phi/\varepsilon_r}{r^2}\right)h_m=0.$$
#
# This is Bessel's equation after setting $z=k_0\sqrt{\varepsilon_\phi}\,r$ and
# $\nu^2=m^2\varepsilon_\phi/\varepsilon_r$. In a lossless hyperbolic shell $\nu$
# can be imaginary, while $m$ remains a real integer. **The radial special-function
# order is not the representation label of rotations.** They coincide in isotropic
# vacuum because there $\nu^2=m^2$.
#
# With no imposed surface currents, $H_z$ and tangential $E_\phi$ are continuous at
# each interface. The convenient state is
#
# $$q=\frac{r h_m'}{\varepsilon_\phi},\qquad x=\ln(r/a),\qquad
# \frac{d}{dx}\begin{pmatrix}h_m\\q\end{pmatrix}
# =\begin{pmatrix}0&\varepsilon_\phi\\
# m^2/\varepsilon_r-k_0^2r^2&0\end{pmatrix}
# \begin{pmatrix}h_m\\q\end{pmatrix}.$$
#
# Both $h_m$ and $q$ are continuous at a fixed interface radius. Normal $E_r$
# generally jumps; normal $D_r=\varepsilon_r E_r$ is continuous.
# This form also prepares the calculation for piecewise constant concentric layers.
#
# We integrate inward from $b$ with an outgoing exterior condition and $h_m(b)=1$:
#
# $$h_m(r)=\frac{H_{|m|}^{(1)}(k_0r)}{H_{|m|}^{(1)}(k_0b)}
# \quad(r\ge b),\qquad
# q(b)=b k_0\frac{H_{|m|}^{(1)\prime}(k_0b)}{H_{|m|}^{(1)}(k_0b)}.$$
#
# A Bessel Wronskian gives
# $\operatorname{Im}q(b)=2/(\pi|H_{|m|}^{(1)}(k_0b)|^2)>0$.
# We use that identity for the small outgoing current, avoiding cancellation in a
# numerical derivative ratio. The radial integration uses complex128 and adaptive
# DOP853 with relative tolerance $10^{-10}$, absolute tolerance $10^{-12}$, and a
# maximum log-radius step of $0.05$. Independent Bessel references and a different
# integration method will test these choices.

# %%
modes["vacuum"] = build_channels("vacuum")
modes["elliptic"] = build_channels("elliptic")

# %%
modes["hyperbolic"] = build_channels("hyperbolic")

# %%
modes["lossy"] = build_channels("lossy")
modes["near_radial"] = build_channels("near_radial")

# %% [markdown]
# ## 3. Two experiments that must not be confused
#
# The outgoing solution just computed is a basis, not yet a driven experiment.
#
# **A prescribed total inner field.** If we enforce $h_m(a)=f_m$, the outer field is
# $C_m=T_m^{D}f_m$, where $T_m^{D}=1/h_m^{\rm basis}(a)$.
# This matches the boundary-field convention of Notebook 02. Whatever produces that
# boundary field must adjust its work as the shell changes. A large $|T_m^D|$ is an
# amplitude response, not a passive power efficiency.
#
# **A fixed source in the vacuum core.** Outside the source radius but inside $a$,
# write
#
# $$h_m^{\rm core}(r)=S_m H_{|m|}^{(1)}(k_0r)+B_m J_{|m|}(k_0r).$$
#
# Here $S_m$ is the prescribed source coefficient. The regular term $B_mJ_{|m|}$
# is the reflected field, including its finite value back at the source. Let
# $h_a,q_a$ denote the outer-normalized shell basis at $a$, and define
#
# $$J_a=J_{|m|}(k_0a),\quad q_{J,a}=ak_0J_{|m|}'(k_0a),\quad
# D_m=J_aq_a-q_{J,a}h_a.$$
#
# Matching both fields at $a$, with the Bessel Wronskian, gives
#
# $$C_m=\frac{2iS_m}{\pi D_m},\qquad
# B_m=S_m\frac{h_aq_{H,a}-q_aH_a}{D_m},$$
#
# where $H_a=H_{|m|}^{(1)}(k_0a)$ and $q_{H,a}=ak_0H_{|m|}^{(1)\prime}(k_0a)$.
# The physical shell field is $C_m h_m^{\rm basis}$; the exterior is
# $C_mH_{|m|}^{(1)}(k_0r)/H_{|m|}^{(1)}(k_0b)$.
# This includes both interfaces and repeated reflections.
#
# To compare the two transfer conventions on a similar field scale, define
# $T_m^S=C_m/(S_m H_a)$: outer field per *incident core-field trace*.
# Its denominator is not the total inner field. In an all-vacuum control,
# $B_m=0$ and both transfers reduce to $H_{|m|}^{(1)}(k_0b)/H_{|m|}^{(1)}(k_0a)$.
# The helper applies that exact source reduction in vacuum; it still integrates
# the vacuum shell basis, which we compare independently below.

# %%
transfers_d, transfers_s, coefficients_c, coefficients_b = {}, {}, {}, {}
for key in CASES:
    transfers_d[key] = np.array([mode.transfer_dirichlet for mode in modes[key]])
    transfers_s[key] = np.array([
        mode.source_coefficients(1/hankel1(m, K0*A))[0]
        for m, mode in enumerate(modes[key])])
    pairs = [modes[key][abs(m)].source_coefficients(s) for m, s in zip(orders, S)]
    coefficients_c[key] = np.array([p[0] for p in pairs])
    coefficients_b[key] = np.array([p[1] for p in pairs])

vacuum_reference = np.array([cylindrical_profile(B, m, K0, A)[0] for m in range(M+1)])
check("integrated vacuum Dirichlet transfer", scaled_error(transfers_d["vacuum"], vacuum_reference), 2e-8)
check("fixed-source vacuum transfer", scaled_error(transfers_s["vacuum"], vacuum_reference), 2e-12)
check("vacuum reflected source coefficient", coefficients_b["vacuum"], 1e-14)
radial_grid = np.linspace(A, 5.0, 650)
fig, axes = plt.subplots(3, 2, figsize=(11.5, 9.4), sharex=True)
for row, order in enumerate((4, 12, 24)):
    for key in ("vacuum", "elliptic", "hyperbolic"):
        mode, c = modes[key][order], CASES[key]
        h, q = mode.profile(radial_grid)
        field = h*mode.transfer_dirichlet
        axes[row, 0].semilogy(radial_grid, abs(field), color=c["color"], label=c["label"])
        axes[row, 1].plot(radial_grid, np.unwrap(np.angle(field)), color=c["color"])
    for ax in axes[row]:
        ax.axvline(B, color=INK, ls=":", lw=1)
        if A < order/K0 < 5:
            ax.axvline(order/K0, color=BLUE, ls="--", lw=0.8, alpha=0.7)
        ax.set_xlim(A, 5)
    axes[row, 0].set(ylabel=rf"$|h_{{{order}}}(r)/h_{{{order}}}(a)|$", ylim=(1e-7, 20),
                     title=f"m = {order}: amplitude")
    axes[row, 1].set(ylabel="Unwrapped phase (rad)", title=f"m = {order}: phase")
axes[0, 0].legend(fontsize=9)
for ax in axes[-1]:
    ax.set_xlabel(r"Radius $r/\lambda_0$  (dotted: outer interface)")
save_figure(fig, "radial_channels", "Boundary-normalized complex fields for three angular-order classes, comparing vacuum, elliptic, and hyperbolic shells. Dashed blue lines mark vacuum turning radii.")

# %% [markdown]
# The three orders probe different regimes: $m=4$ has no vacuum barrier beyond $a$;
# $m=12$ crosses its vacuum turning region before $b$; and $m=24$ still faces an
# exterior vacuum barrier at $b$. Each curve above has the same total inner field,
# not the same source or input power. Oscillation within a hyperbolic shell does
# not remove exterior attenuation or interface standing waves.
#
# The next plot compares both drive conventions. Phase is shown on its principal
# branch with a cyclic color scale, one row per material. Each column is one
# integer channel; the amplitude lines are guides between these discrete channels.

# %%
fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.4), sharex=True)
shown = np.arange(41)
for row, (transfer, title) in enumerate(((transfers_d, "Fixed total inner field"),
                                        (transfers_s, "Fixed incident core-field trace"))):
    for key, c in CASES.items():
        axes[row, 0].semilogy(shown, abs(transfer[key][:41]), ".-", ms=3,
                             color=c["color"], label=c["label"])
    axes[row, 0].set(ylabel="Outer / inner amplitude", title=title, ylim=(1e-16, 1e5))
    phase_image = axes[row, 1].imshow(
        np.array([np.angle(transfer[key][:41]) for key in CASES]),
        extent=(-0.5, 40.5, 4.5, -0.5), aspect="auto", interpolation="nearest",
        cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
    axes[row, 1].set(title=title+": phase", yticks=np.arange(5),
                     yticklabels=["Vacuum", "Elliptic", "Hyperbolic", "Lossy", "Near-radial"])
    axes[row, 1].tick_params(axis="y", labelsize=9)
    axes[row, 1].grid(False)
    colorbar = fig.colorbar(phase_image, ax=axes[row, 1], fraction=0.045, pad=0.025,
                            ticks=[-np.pi, 0, np.pi], label="Phase (rad)")
    colorbar.ax.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
    for ax in axes[row]:
        ax.axvline(K0*A, color=INK, lw=0.7, ls="--")
        ax.axvline(K0*B, color=INK, lw=0.7, ls=":")
        ax.set_xlim(0, 40)
    axes[row, 0].axvspan(K0*B, 40, color=BLUE, alpha=0.05)
axes[0, 0].legend(fontsize=8, ncols=2, loc="lower left")
for ax in axes[-1]:
    ax.set_xlabel(r"Integer angular order $|m|$")
save_figure(fig, "complex_transfer", "Magnitude and principal phase of the two distinct shell transfers. The shaded region still has a vacuum barrier outside the outer surface.")

# %% [markdown]
# ## 4. Finite radius, extraction, and source work
#
# For a single mode the outward, time-averaged power integrated around a circle is
#
# $$P_m(r)=\int_0^{2\pi}\frac12\operatorname{Re}(e_\phi h_m^*)\,r\,d\phi
# =\frac{\pi}{k_0}\operatorname{Im}(h_m^*q_m),$$
#
# in units $Z_0H_\star^2\lambda_0$ per axial length. Orthogonality of $e^{im\phi}$
# makes the integrated powers add over $m$, although local fields interfere.
# The stable exterior formula is
#
# $$P_{{\rm out},m}=\frac{\pi}{k_0}|C_m|^2\mathcal J_m(b),\qquad
# \mathcal J_m(b)=\frac{2}{\pi|H_{|m|}^{(1)}(k_0b)|^2}.$$
#
# When $|m|>k_0b$, the current for unit outer boundary amplitude is small, but
# strictly positive. There is no hard cutoff at finite $m$. Increasing $b$
# reduces that barrier for a given order. A small $\mathcal J_m$ alone does not
# prove small source-driven output: a resonant $C_m$ can compensate.
#
# The source itself does variable work. Because $J_m=(H_m^{(1)}+H_m^{(2)})/2$,
# the matched core field has outward coefficient $S_m+B_m/2$ and inward
# coefficient $B_m/2$. Its net supplied power is
#
# $$P_{{\rm src},m}=\frac{2}{k_0}
# \left(|S_m|^2+\operatorname{Re}(S_m B_m^*)\right).$$
#
# Holding $S_m$ fixed is therefore not holding power fixed. Relative emission
# compared with the same sources in vacuum may exceed one without gain.
# A passive radiative fraction instead uses the actual source work:
# $P_{\rm out}/P_{\rm src}$, with $P_{\rm src}=P_{\rm out}+P_{\rm abs}$.
# At high orders, the reflected coefficient and direct flux can involve severe
# cancellation. We will use the Wronskian output and a positive loss integral for
# the stable budget, and test the separately computed source work where resolved.

# %%
channel_power = {}
for key in CASES:
    currents = np.array([modes[key][abs(m)].outer_current for m in orders])
    channel_power[key] = np.pi/K0*abs(coefficients_c[key])**2*currents

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
for radius, color in zip((1, 2, 3), (BLUE, PURPLE, ORANGE)):
    current = np.array([cylindrical_current(m, K0, radius) for m in shown])
    axes[0].semilogy(shown, current, color=color, label=f"b = {radius}")
    axes[0].axvline(K0*radius, color=color, ls=":", lw=0.8)
axes[0].set(xlabel=r"$|m|$", ylabel=r"Current $\mathcal{J}_m(b)$",
            title="Extraction at unit outer amplitude", ylim=(1e-55, 1e2))
axes[0].legend()
for key, c in CASES.items():
    p = channel_power[key][M:M+41].copy()
    p[1:] *= 2
    axes[1].semilogy(shown, p, ".-", ms=3, color=c["color"], label=c["label"])
axes[1].axvline(K0*B, color=INK, ls=":", lw=1)
axes[1].set(xlabel=r"$|m|$  (opposite orders combined)", ylabel="Outward modal power",
            title="The same two sources, fully matched", ylim=(1e-25, 1e2))
axes[1].legend(fontsize=8.5)
save_figure(fig, "extraction", "Stable vacuum current for three outer radii and the actual modal power of the same fixed source pair in five material controls.")

# %% [markdown]
# ## 5. A pair of coherent sources: preserve the drive, inspect the field
#
# Put two equal, in-phase scalar line sources at radius $\rho_s=0.85$, angles
# $\pm\theta_s=\pm0.13$. Each produces $H_0^{(1)}(k_0|\mathbf r-\mathbf r_s|)$
# in vacuum, with the same arbitrary overall source scale in every material case.
# For our $H_z$ polarization this scalar source is a mathematical axial magnetic
# line-source excitation. An ordinary axial electric current would instead excite
# $E_z$ and a different anisotropic equation.
#
# Graf's addition theorem, outside the source circle, gives
#
# $$S_m=2J_{|m|}(k_0\rho_s)\cos(m\theta_s).$$
#
# The gap $a-\rho_s=0.15$ is part of the experiment. It suppresses sufficiently
# high orders before they reach the shell and makes angular truncation testable.
# These coefficients are not the prescribed total boundary coefficients of
# Notebook 02. The total field at $a$ includes the reflected regular solution.
#
# The two source points have chord separation $2\rho_s\sin\theta_s$. If a device
# preserved their angles, the corresponding separation at $b$ would be
# $2b\sin\theta_s$. Boundary-to-boundary geometric magnification is $b/a=3$;
# source-radius-to-outer-radius magnification would be $b/\rho_s$.
# Neither number proves that the actual output has two faithful peaks.
#
# The maps below share one absolute amplitude color scale and show the field
# only from $a$ outward. The white core is not a zero-field prediction.
# Source markers indicate positions; the singular source neighborhoods are
# deliberately outside the plotted field domain.

# %%
def field_coefficients(key, radii):
    """Actual signed-order coefficients for H_z, E_r/Z0, E_phi/Z0."""
    radii = np.asarray(radii, dtype=float)
    profiles = [mode.profile(radii) for mode in modes[key]]
    h = np.array([p[0] for p in profiles]).T[:, abs(orders)]
    q = np.array([p[1] for p in profiles]).T[:, abs(orders)]
    h, q = h*coefficients_c[key], q*coefficients_c[key]
    er_component = np.where(radii <= B, CASES[key]["eps_r"], 1.0)
    er = -orders[None, :]*h/(K0*er_component[:, None]*radii[:, None])
    ep = -1j*q/(K0*radii[:, None])
    return h, er, ep


def fields_at(key, radii, angles, cutoff=None):
    fields = field_coefficients(key, radii)
    active = np.ones(orders.shape, dtype=bool) if cutoff is None else abs(orders) <= cutoff
    return tuple(reconstruct(f[:, active], orders[active], angles) for f in fields)


map_r_edges = np.linspace(A, 4.2, 206)
map_phi_edges = np.linspace(0, 2*np.pi, 642)
map_r = (map_r_edges[:-1]+map_r_edges[1:])/2
map_phi = (map_phi_edges[:-1]+map_phi_edges[1:])/2
map_hz = {}
for key in CASES:
    h_coeff = field_coefficients(key, map_r)[0]
    map_hz[key] = reconstruct(h_coeff, orders, map_phi)
map_max = max(float(np.max(abs(h))) for h in map_hz.values())
norm = LogNorm(vmin=map_max*1e-4, vmax=map_max)
xx = map_r_edges[:, None]*np.cos(map_phi_edges)
yy = map_r_edges[:, None]*np.sin(map_phi_edges)
fig, axes = plt.subplots(2, 3, figsize=(12.4, 8.5))
for ax, (key, c) in zip(axes.flat, CASES.items()):
    artist = ax.pcolormesh(xx, yy, abs(map_hz[key]), shading="flat", norm=norm,
                          cmap="magma", rasterized=True)
    for radius in (A, B):
        ax.add_patch(Circle((0, 0), radius, fill=False, edgecolor="#a4afb7", lw=0.65))
    ax.scatter(RHO*np.cos([-THETA, THETA]), RHO*np.sin([-THETA, THETA]),
               c=ORANGE, s=16, zorder=3)
    ax.set(aspect="equal", xlim=(-4.2, 4.2), ylim=(-4.2, 4.2),
           title=c["label"], xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$")
    ax.grid(False)
axes[1, 2].set_axis_off()
axes[1, 2].text(0.04, 0.87, "One source pair.\nFive material controls.", transform=axes[1, 2].transAxes,
               fontsize=16, color=INK, va="top", linespacing=1.5)
axes[1, 2].text(0.04, 0.59, "Common amplitude scale\nNo per-panel normalization\n\n"
               "White core: not evaluated\nOrange dots: fixed sources\n\n"
               "The field can oscillate in the shell\nand still emerge with altered phase.",
               transform=axes[1, 2].transAxes, fontsize=10.5, color=INK, va="top", linespacing=1.6)
fig.colorbar(artist, ax=axes[:, :2].ravel().tolist()+[axes[0, 2]], shrink=0.72,
             pad=0.025, label=r"$|H_z|/H_\star$  (common logarithmic scale)")
save_figure(fig, "source_fields", "Calculated monochromatic magnetic-field magnitudes for five finite-shell controls under exactly the same coherent source pair; one common logarithmic scale is used.")
display(Markdown(f"Source separation: **{2*RHO*np.sin(THETA):.6f} wavelength**. "
                 f"Same-angle separation at b: **{2*B*np.sin(THETA):.6f} wavelength**. "
                 f"Geometric b/a = **{B/A:g}**; b/rho = **{B/RHO:.6f}**."))

# %% [markdown]
# ### What an observation circle actually sees
#
# The next plots use a vacuum observation circle $r_d=3.15$, just outside the shell.
# Squared magnetic amplitude and radial Poynting flux are different observables:
# $|H_z|^2$ is not, by itself, optical power. Interference can even make the local
# radial flux negative while the full-circle integral remains positive.
#
# The vertical guides mark the source angles, not fitted image positions.
# The comparison keeps absolute field and flux scales. In particular, a brighter
# pattern under the same fixed source coefficients can involve increased source
# work, and a geometric enlargement can coexist with strong angular distortion.

# %%
detector_r = 3.15
detector_phi = np.linspace(-np.pi, np.pi, 1201)
detector_fields, detector_sr = {}, {}
fig, axes = plt.subplots(2, 1, figsize=(11.7, 6.7), sharex=True)
for key, c in CASES.items():
    hz, er, ep = (f[0] for f in fields_at(key, np.array([detector_r]), detector_phi))
    detector_fields[key] = (hz, er, ep)
    detector_sr[key] = 0.5*np.real(ep*hz.conj())
    axes[0].plot(detector_phi, abs(hz)**2, color=c["color"], label=c["label"], lw=1.5)
    axes[1].plot(detector_phi, detector_sr[key], color=c["color"], lw=1.5)
for ax in axes:
    for angle in (-THETA, THETA):
        ax.axvline(angle, color=INK, ls=":", lw=0.8, alpha=0.6)
    ax.set_xlim(-np.pi, np.pi)
axes[0].set(ylabel=r"$|H_z|^2/H_\star^2$", title=r"Absolute field observable at $r_d=3.15\,\lambda_0$")
axes[0].legend(ncols=3, fontsize=9)
axes[1].set(xlabel=r"Observation angle $\phi$ (rad)", ylabel=r"$S_r/(Z_0H_\star^2)$",
            title="Local radial energy flow")
axes[1].axhline(0, color=INK, lw=0.7)
save_figure(fig, "observation_circle", "Squared magnetic amplitude and local radial Poynting flux on an exterior circle, preserving source strength and absolute scales across all five controls.")

# %% [markdown]
# ## 6. Account for every unit of source work
#
# In the observation plot, the hyperbolic and near-radial controls produce a central
# peak between the source-angle guides. This particular example does not produce
# two resolved images, despite transferring more high-order content than vacuum.
#
# Differentiating $j=\operatorname{Im}(h^*q)$ with the radial equations gives
#
# $$\frac{dj}{dx}=
# -\operatorname{Im}\varepsilon_\phi\,|q|^2
# -\frac{m^2\operatorname{Im}\varepsilon_r}{|\varepsilon_r|^2}|h|^2.$$
#
# Both terms are nonnegative losses for our passive convention
# $\operatorname{Im}\varepsilon_r,\operatorname{Im}\varepsilon_\phi\ge0$.
# Their integral is exactly the electric Joule heating, expressed in the radial state:
#
# $$P_{{\rm abs},m}=\frac{\pi}{k_0}\int_0^{\ln(b/a)}
# \left[\operatorname{Im}\varepsilon_\phi\,|q_m|^2+
# \frac{m^2\operatorname{Im}\varepsilon_r}{|\varepsilon_r|^2}|h_m|^2\right]dx.$$
#
# Here $h_m,q_m$ include the actual outer amplitude $C_m$. This positive integral
# is independent of subtracting two nearly equal fluxes. Lossless controls have
# zero absorption by the constitutive model, not by a numerical threshold.
#
# We compare three measurements: the stable exterior modal power, direct
# full-circle Poynting integration at several exterior radii, and source work
# from the matched core coefficients. The latter is meaningful as a *total* for
# this converged source spectrum; tiny individual high-order source currents in
# opaque barriers are not claimed accurate. The positive loss integral is also
# refined separately, so an energy budget is not its own accuracy proof.

# %%
loss_grids = (257, 513, 1025)
power_rows, loss_refinement, exterior_flux_rows = [], [], []
flux_radii = np.array([B+0.01, 3.5, 4.2, 6.0])
flux_phi = 2*np.pi*np.arange(1024)/1024
for key, c in CASES.items():
    absorption_values = []
    for count in loss_grids:
        if complex(c["eps_r"]).imag == 0 and complex(c["eps_phi"]).imag == 0:
            absorption_values.append(0.0)
            continue
        x = np.linspace(np.log(A), np.log(B), count)
        r = np.exp(x)
        # Set endpoints exactly to the interface radii, avoiding roundoff across b.
        r[0], r[-1] = A, B
        h, er, ep = field_coefficients(key, r)
        q = 1j*K0*r[:, None]*ep
        density = (complex(c["eps_phi"]).imag*abs(q)**2+
                   orders[None, :]**2*complex(c["eps_r"]).imag/
                   abs(c["eps_r"])**2*abs(h)**2)
        absorbed = float(np.pi/K0*simpson(np.sum(density, axis=1), x=x))
        absorption_values.append(absorbed)
    pout = float(np.sum(channel_power[key]))
    psrc_direct = float(2/K0*np.sum(abs(S)**2+np.real(S*coefficients_b[key].conj())))
    pabs = absorption_values[-1]
    psrc_stable = pout+pabs
    loss_error = abs(absorption_values[-2]-pabs)/max(psrc_stable, 1e-300)
    check(f"{key}: loss quadrature refinement / source power", loss_error, 2e-7)
    source_error = abs(psrc_direct-psrc_stable)/psrc_stable
    check(f"{key}: independent total source-work budget", source_error, 2e-7)
    hz, er, ep = fields_at(key, flux_radii, flux_phi)
    direct = 2*np.pi*flux_radii*np.mean(0.5*np.real(ep*hz.conj()), axis=1)
    check(f"{key}: exterior Poynting quadrature", direct/pout-1, 2e-10)
    row = {"case": key, "source_power_stable": psrc_stable, "source_power_core": psrc_direct,
           "output_power": pout, "absorbed_power": pabs,
           "radiative_fraction": pout/psrc_stable, "source_budget_relative_error": source_error}
    power_rows.append(row)
    loss_refinement.append({"case": key, "samples": list(loss_grids),
                            "absorbed_power": absorption_values, "last_error_over_source_power": loss_error})
    exterior_flux_rows.append({"case": key, "radii": flux_radii.tolist(),
                               "power_direct": direct.tolist(), "power_spectral": pout})
display(Markdown("| Control | Source work | Outward power | Absorption | Radiative fraction |\n"
                 "|---|---:|---:|---:|---:|\n"+"\n".join(
    f"| {CASES[row['case']]['label']} | {row['source_power_stable']:.7f} | "
    f"{row['output_power']:.7f} | {row['absorbed_power']:.7f} | {row['radiative_fraction']:.7f} |"
    for row in power_rows)))

fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
positions = np.arange(len(CASES))
out = np.array([row["output_power"] for row in power_rows])
absorbed = np.array([row["absorbed_power"] for row in power_rows])
axes[0].bar(positions, out, color=BLUE, label="Radiated")
axes[0].bar(positions, absorbed, bottom=out, color=ORANGE, label="Absorbed")
axes[0].scatter(positions, [row["source_power_core"] for row in power_rows], color=INK,
                marker="_", s=140, zorder=4, label="Direct source work")
axes[0].set(xticks=positions, xticklabels=["Vacuum", "Elliptic", "Hyperbolic", "Lossy", "Near-radial"],
            ylabel="Power per axial length", title="The source pays for both outputs")
axes[0].tick_params(axis="x", labelrotation=18)
axes[0].legend(fontsize=9)
x = np.linspace(np.log(A), np.log(B), 701)
loss_r = np.exp(x)
loss_r[0], loss_r[-1] = A, B
loss_h, _, loss_ep = field_coefficients("lossy", loss_r)
loss_q = 1j*K0*loss_r[:, None]*loss_ep
loss_flux = np.pi/K0*np.sum(np.imag(loss_h.conj()*loss_q), axis=1)
axes[1].plot(loss_r, loss_flux, color=GREEN, lw=2, label="Direct radial flux")
axes[1].axhline(power_rows[3]["output_power"], color=BLUE, ls="--", label="Outgoing power")
axes[1].fill_between(loss_r, power_rows[3]["output_power"], loss_flux,
                     color=GREEN, alpha=0.12, label="Loss remaining outside r")
axes[1].set(xlabel=r"Shell radius $r/\lambda_0$", ylabel="Outward integrated power",
            title="Passive loss decreases radial power")
axes[1].legend(fontsize=9)
save_figure(fig, "power_budget", "Source work equals radiated plus absorbed power. A separately evaluated radial flux decreases through the passive lossy shell.")

# %% [markdown]
# ## 7. Convergence belongs to an observable
#
# A field plot can hide a small unresolved component. A power budget can hide it
# even more easily because orthogonal channels enter integrated power quadratically.
# We therefore vary angular truncation, angular sampling, loss quadrature, and the
# radial solver separately.
#
# **Angular truncation.** The reference retains $|m|\le120$. We compare six lower
# cutoffs on circles spanning the shell and exterior, for all three complex field
# components, at two angular grid offsets. Each component's error is its largest
# absolute discrepancy divided by that component's largest reference magnitude
# over all tested points. We report the worst component and grid placement.
# This is a Cauchy comparison against the finite reference, not a rigorous bound
# on the infinite tail or a proof for sources arbitrarily close to the shell.
#
# **Angular sampling.** Holding a retained band $|m|\le24$ fixed, sample the
# reference inner field on increasingly dense circles and recover that band by
# a discrete Fourier transform. Compare the recovered coefficients with the
# known coefficients. This tests aliasing separately from the intentionally
# discarded higher orders. The plotted samples are endpoint-excluded.

# %%
cutoff_r = np.r_[np.geomspace(A, B, 35), 3.05, detector_r, 4.2]
cutoff_r[0], cutoff_r[34] = A, B
cutoffs = (24, 40, 64, 80, 96, 112)
cutoff_rows, sampling_rows = [], []
grid_offsets = (0.0, 0.217)
for key in CASES:
    coeff_fields = field_coefficients(key, cutoff_r)
    errors_by_cutoff = {cutoff: [] for cutoff in cutoffs}
    for offset in grid_offsets:
        angles = 2*np.pi*np.arange(1024)/1024+offset
        references = [reconstruct(f, orders, angles) for f in coeff_fields]
        for cutoff in cutoffs:
            tail = abs(orders) > cutoff
            errors = [float(np.max(abs(reconstruct(f[:, tail], orders[tail], angles)))/
                            np.max(abs(ref))) for f, ref in zip(coeff_fields, references)]
            errors_by_cutoff[cutoff].append(errors)
    for cutoff in cutoffs:
        data = np.array(errors_by_cutoff[cutoff])
        cutoff_rows.append({"case": key, "cutoff": cutoff, "reference_cutoff": M,
                            "component_errors_by_grid_offset": data.tolist(),
                            "worst_relative_field_error": float(np.max(data))})
    check(f"{key}: final three-component angular cutoff", np.max(errors_by_cutoff[112]), 5e-7)
    inner_coeff = coeff_fields[0][0]
    retained = abs(orders) <= 24
    for count in (49, 65, 97, 129, 257):
        angles = 2*np.pi*np.arange(count)/count
        values = reconstruct(inner_coeff, orders, angles)
        recovered = project_uniform(values, 24)
        error = scaled_error(recovered, inner_coeff[retained])
        sampling_rows.append({"case": key, "samples": count, "retained_cutoff": 24,
                              "coefficient_relative_error": error})
    check(f"{key}: final angular sampling", error, 2e-12)

fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
for key, c in CASES.items():
    rows = [row for row in cutoff_rows if row["case"] == key]
    axes[0].semilogy([row["cutoff"] for row in rows],
                     [row["worst_relative_field_error"] for row in rows],
                     "o-", ms=4, color=c["color"], label=c["label"])
    rows = [row for row in sampling_rows if row["case"] == key]
    axes[1].semilogy([row["samples"] for row in rows],
                     [max(row["coefficient_relative_error"], 1e-16) for row in rows],
                     "o-", ms=4, color=c["color"])
axes[0].set(xlabel="Retained angular cutoff", ylabel="Worst relative complex-field error",
            title="Resolve the field, including the shell")
axes[0].legend(fontsize=8.5)
axes[1].set(xlabel="Samples around the inner circle", ylabel="Relative coefficient error",
            title=r"Recover a fixed band $|m|\leq24$")
save_figure(fig, "angular_convergence", "Separate convergence of all three complex field components with angular cutoff and of a fixed Fourier band with angular sampling, for five material controls.")

# %% [markdown]
# ### A vacuum reference that bypasses the shell calculation
#
# In vacuum we can add the two displaced Green functions directly. This has no
# angular truncation, no interface matching, and no radial ODE. Agreement with
# the angular sum tests the source coefficients and reconstruction conventions.
# The source singularities lie inside the excluded core.
#
# ### Different radial methods and an independent special-function basis
#
# We compare production DOP853 channels with tighter DOP853 and independent
# RK45 integrations, including propagating, barrier, high-order, and moderately
# conditioned resonant channels. The comparison concerns the *actual matched
# complex field* and its radial state, not just a conserved current.
# A separate high-precision Bessel basis solves the same constant-tensor
# problem without the ODE integration. It checks the imaginary radial-order
# interpretation directly.

# %%
green_r = np.array([A, 1.25, B, 4.2])
green_phi = 2*np.pi*np.arange(683)/683+0.031
green_sum = fields_at("vacuum", green_r, green_phi)[0]
gx, gy = green_r[:, None]*np.cos(green_phi), green_r[:, None]*np.sin(green_phi)
green_direct = np.zeros_like(green_sum)
for angle in (-THETA, THETA):
    distance = np.hypot(gx-RHO*np.cos(angle), gy-RHO*np.sin(angle))
    green_direct += hankel1(0, K0*distance)
green_error = scaled_error(green_sum, green_direct)
check("direct two-source vacuum Green function", green_error, 2e-9)

radial_controls = {
    "vacuum": (4, 24, 120), "elliptic": (4, 24, 120),
    "hyperbolic": (4, 24, 73, 120), "lossy": (4, 24, 120),
    "near_radial": (4, 24, 85, 120),
}
solver_rows = []
probe_r = np.geomspace(A, B, 71)
probe_r[0], probe_r[-1] = A, B
for key, controls in radial_controls.items():
    c = CASES[key]
    for m in controls:
        source = source_spectrum(np.array([m]))[0]
        reference = solve_shell_mode(m, K0, A, B, c["eps_r"], c["eps_phi"],
                                     rtol=2e-12, atol=2e-14, max_step=0.02)
        cr, _ = reference.source_coefficients(source)
        ref = np.array(reference.profile(probe_r))*cr
        for name, candidate in (
            ("production DOP853", modes[key][m]),
            ("independent RK45", solve_shell_mode(
                m, K0, A, B, c["eps_r"], c["eps_phi"],
                rtol=2e-11, atol=2e-13, method="RK45", max_step=0.02)),
        ):
            cc, _ = candidate.source_coefficients(source)
            value = np.array(candidate.profile(probe_r))*cc
            error = max(scaled_error(value[j], ref[j]) for j in (0, 1))
            solver_rows.append({"case": key, "m": m, "method": name,
                                "relative_matched_state_error": error})
    check(f"{key}: radial method and tolerance controls",
          max(row["relative_matched_state_error"] for row in solver_rows if row["case"] == key), 2e-7)

# %%
import mpmath as mp


def bessel_reference(m, eps_r, eps_phi, radii, digits=120):
    """Independent J_nu/Y_nu solution, fixed by the outgoing vacuum load."""
    with mp.workdps(digits):
        k, a, b = mp.mpf(float(K0)), mp.mpf(float(A)), mp.mpf(float(B))
        er, ep = mp.mpc(eps_r), mp.mpc(eps_phi)
        nu, wave = mp.sqrt(m*m*ep/er), k*mp.sqrt(ep)

        def basis(r):
            z = wave*r
            jp = (mp.besselj(nu-1, z)-mp.besselj(nu+1, z))/2
            yp = (mp.bessely(nu-1, z)-mp.bessely(nu+1, z))/2
            return mp.matrix([[mp.besselj(nu, z), mp.bessely(nu, z)],
                              [z*jp/ep, z*yp/ep]])

        z = k*b
        load = z*(mp.hankel1(m-1, z)-mp.hankel1(m+1, z))/(2*mp.hankel1(m, z))
        weights = mp.lu_solve(basis(b), mp.matrix([1, load]))
        values = [basis(mp.mpf(float(r)))*weights for r in radii]
        return np.array([[complex(v[0]), complex(v[1])] for v in values]).T


bessel_rows = []
bessel_r = np.array([A, 1.35, 2.1, B])
for key, m in (("hyperbolic", 0), ("hyperbolic", 12), ("hyperbolic", 24), ("lossy", 24)):
    c = CASES[key]
    ref = bessel_reference(m, c["eps_r"], c["eps_phi"], bessel_r)
    value = np.array(modes[key][m].profile(bessel_r))
    error = max(scaled_error(value[j], ref[j]) for j in (0, 1))
    check(f"{key}, m={m}: 120-digit Bessel basis", error, 2e-8)
    bessel_rows.append({"case": key, "m": m, "digits": 120, "relative_state_error": error})

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
for key, c in CASES.items():
    for name, marker in (("production DOP853", "o"), ("independent RK45", "x")):
        rows = [row for row in solver_rows if row["case"] == key and row["method"] == name]
        axes[0].semilogy([row["m"] for row in rows],
                         [max(row["relative_matched_state_error"], 1e-16) for row in rows],
                         marker, color=c["color"], ms=5,
                         label=c["label"] if name == "production DOP853" else None)
axes[0].set(xlabel=r"Angular order $m$", ylabel="Relative matched-state error",
            title="Tighter DOP853 reference: circles DOP853, crosses RK45")
axes[0].legend(fontsize=8)
labels = [f"{row['case']}\nm={row['m']}" for row in bessel_rows]
axes[1].bar(np.arange(len(bessel_rows)), [row["relative_state_error"] for row in bessel_rows],
            color=[ORANGE, ORANGE, ORANGE, GREEN], width=0.6)
axes[1].set(yscale="log", xticks=np.arange(len(labels)), xticklabels=labels,
            ylabel="Relative complex-state error", title="Independent 120-digit Bessel basis")
axes[1].tick_params(axis="x", labelsize=9)
save_figure(fig, "radial_validation", "Independent radial-solver comparisons through order 120 and high-precision Bessel-basis references for selected imaginary-order and lossy channels.")

# %% [markdown]
# ## 8. What we learned, and what explicit layers must test
#
# The geometry preserves integer angular momentum while the material changes the
# radial equation. A hyperbolic sign change removes the local high-order turning
# barrier within the shell. Its radial Bessel order can be imaginary without
# making the angular momentum imaginary.
#
# The finite problem adds essential physics: two interfaces, standing waves,
# source backaction, absorption, complex channel phase, and the exterior vacuum
# barrier. Our five predeclared controls show why bulk high-order propagation
# and geometric enlargement do not certify an image. The observation-circle
# plots are computed fields and energy flow, not a detector resolution test.
# We have not optimized a shell to produce two peaks.
#
# Numerically, high-order flux can be ill-conditioned even when a complex field
# is converged. The positive Wronskian current and positive Joule-loss integral
# make useful power measurements, while independent field comparisons establish
# accuracy for the sampled parameters. A finite cutoff comparison does not
# certify unlimited angular bandwidth.
#
# **Next:** replace the homogeneous tensor by explicit concentric isotropic layers.
# In the small-period limit, the radial component uses the harmonic average of
# layer permittivities and the tangential component uses the arithmetic average.
# That leading local approximation must be tested against the actual radial
# scattering problem at fixed total thickness, fill fraction, source geometry,
# and complex constituent permittivities. Both layer terminations and multiple
# layer-count sequences matter. We should compare complex channel transfer,
# source work, absorption, and the same field observables—not only a visually
# similar intensity map.
#
# ### Reading and references
#
# - Z. Jacob, L. V. Alekseyev, and E. Narimanov, *Optical Hyperlens: Far-field imaging
#   beyond the diffraction limit*, Optics Express **14**, 8247–8256 (2006),
#   [Sections 2–4](https://arxiv.org/html/physics/0607277v1). This motivates the
#   angular-channel and hyperbolic-medium mechanism. The Maxwell conventions,
#   finite-shell matching, and drive comparison used here are derived explicitly above.
# - NIST Digital Library of Mathematical Functions,
#   [Bessel's equation, §10.2](https://dlmf.nist.gov/10.2),
#   [Wronskians, §10.5](https://dlmf.nist.gov/10.5), and
#   [addition theorems, §10.23](https://dlmf.nist.gov/10.23).
#   These provide the independent special-function identities used in the controls.
# - Notebooks 01 and 02 in this folder establish the outgoing-wave convention,
#   stable vacuum current, angular representation, and vector-field reconstruction.
#
# The companion tests additionally compare scaled Bessel bases at 150 and 190
# digits for selected actual-geometry channels through $m=96$, including an
# opaque elliptic barrier and the more sensitive hyperbolic and near-radial
# channels. They independently test Maxwell residuals, both interfaces, a
# physical-radius RK45 integration, source matching, and passive loss.
# These controls validate the specified cases; they do not validate an explicit
# layered realization or an arbitrary high-order resonant shell.

# %%
summary = {
    "schema": "hyperlens-nb03-v2",
    "conventions": {
        "time": "exp(-i omega t)", "lambda0": 1.0, "k0": K0,
        "polarization": "Hz, no axial dependence, mu_r=1",
        "state": "h=Hz/H_star, q=r h_prime/eps_phi",
        "power_per_axial_length_unit": "Z0 H_star^2 lambda0",
        "source": "two equal coherent scalar H0 line sources; magnetic-source interpretation for Hz",
    },
    "geometry": {"a": A, "b": B, "source_radius": RHO, "source_half_angle": THETA,
                 "source_chord_separation": float(2*RHO*np.sin(THETA)),
                 "same_angle_outer_chord_separation": float(2*B*np.sin(THETA)),
                 "boundary_magnification": B/A, "source_radius_magnification": B/RHO,
                 "detector_radius": detector_r},
    "materials": {key: {"eps_r": [complex(c["eps_r"]).real, complex(c["eps_r"]).imag],
                       "eps_phi": [complex(c["eps_phi"]).real, complex(c["eps_phi"]).imag]}
                  for key, c in CASES.items()},
    "radial_solver": {"method": "DOP853", "rtol": 1e-10, "atol": 1e-12, "max_log_step": 0.05},
    "angular_reference_cutoff": M,
    "checks": checks, "power_budget": power_rows, "loss_refinement": loss_refinement,
    "exterior_flux": exterior_flux_rows, "angular_cutoff": cutoff_rows,
    "angular_sampling": sampling_rows, "radial_controls": solver_rows,
    "bessel_reference": bessel_rows, "vacuum_green_relative_error": green_error,
    "source_matching_condition_max": {key: max(mode.matching_condition for mode in modes[key])
                                       for key in CASES},
    "channel_build_seconds": timings,
    "map_amplitude_color_limits": [norm.vmin, norm.vmax],
    "figures": figure_paths,
    "versions": {"python": platform.python_version(), "numpy": np.__version__,
                 "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                 "mpmath": mp.__version__},
    "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (ROOT/"hyperlens.py", ROOT/"angular.py",
                                   ROOT/"evanescent.py", ROOT/"_build"/"nb03.py")},
}
(RESULTS/"nb03_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
arrays = {"orders": orders, "source_coefficients": S, "map_r": map_r, "map_phi": map_phi,
          "detector_phi": detector_phi, "loss_radius": loss_r, "loss_radial_power": loss_flux}
for key in CASES:
    arrays.update({
        f"{key}_transfer_dirichlet": transfers_d[key],
        f"{key}_transfer_source_trace": transfers_s[key],
        f"{key}_outer_coefficients": coefficients_c[key],
        f"{key}_core_regular_coefficients": coefficients_b[key],
        f"{key}_map_hz": map_hz[key], f"{key}_channel_power": channel_power[key],
        f"{key}_detector_hz": detector_fields[key][0],
        f"{key}_detector_er": detector_fields[key][1],
        f"{key}_detector_ephi": detector_fields[key][2],
        f"{key}_detector_radial_flux": detector_sr[key],
    })
np.savez_compressed(RESULTS/"nb03_fields.npz", **arrays)
display(Markdown(f"**Execution record:** {len(checks)} embedded checks passed; "
                 f"{len(figure_paths)//2} figures saved as PNG and SVG. "
                 "Complex fields, source coefficients, power budgets, numerical controls, "
                 "software versions, and source hashes are saved alongside the notebook."))
