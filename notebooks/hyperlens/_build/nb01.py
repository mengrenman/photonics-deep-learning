# %% [markdown]
# # Evanescent fields near curved boundaries
#
# Move an optical probe away from a surface. Its signal falls rapidly. Does that mean the field
# is trapped? To answer, we must follow both the field and its energy flow. A wave can decay
# rapidly near a curved surface and still carry power to infinity. Another wave can surround
# a curved surface and remain genuinely evanescent in the outward direction.
#
# This notebook develops three exact examples: a planar evanescent wave, an outgoing cylindrical
# partial wave, and a guided mode of a straight dielectric fiber. We connect their different
# behavior to the propagation quantities conserved by translation and rotation. Finally, we
# approach a flat surface through two families of cylinders and see how a distant radiation
# region can disappear from a locally accurate approximation.
#
# **Route through the notebook**
#
# 1. What amplitude, phase, and the Poynting vector measure.
# 2. A planar exterior field with zero normal power flow.
# 3. A cylindrical field with a finite tunneling barrier and nonzero outward power.
# 4. A straight fiber with a truly decaying exterior field.
# 5. The flat-surface limit and the small leakage a local approximation misses.
# 6. What these examples establish, and why they lead toward hyperlens imaging.
#
# **Scope.** These are analytical, monochromatic Maxwell fields evaluated numerically in
# lossless, isotropic media. The plane and cylindrical examples specify exterior fields sustained
# by an excitation; they do not solve a material interface or a resonator eigenfrequency. The
# fiber example does solve a complete dielectric interface problem. No FDTD, FEM, hyperlens,
# absorption, or image reconstruction is calculated here. An amplitude profile alone is not an
# accuracy check or evidence of a bound mode.

# %%
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from IPython.display import Markdown, display

from evanescent import (planar_profile, cylindrical_profile, cylindrical_current,
                        cylindrical_log_current, wkb_action, solve_te01)
from symmetry import rotation_z, transform_maxwell, te01_cartesian

ROOT = Path.cwd()
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
K0 = 2 * np.pi
BLUE, ORANGE, GREEN, PURPLE = "#2467a6", "#d56b36", "#168479", "#8257a6"
PAPER, INK = "#fbfaf7", "#253444"
plt.rcParams.update({
    "figure.dpi": 115, "savefig.dpi": 170, "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11,
    "figure.constrained_layout.use": True,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.18, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=[BLUE, ORANGE, GREEN, PURPLE]),
})
checks, figure_paths = [], []


def check(name, error, tolerance):
    error = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(error) and error <= tolerance)
    checks.append({"name": name, "error": error, "tolerance": float(tolerance), "passed": passed})
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {error:.3e} <= {tolerance:.2e}")
    assert passed, name


def save_figure(fig, stem):
    for extension in ("png", "svg"):
        path = FIGURES / f"01_{stem}.{extension}"
        fig.savefig(path)
        figure_paths.append(str(path.relative_to(ROOT)))
    plt.show()
    plt.close(fig)


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


print(f"Python {platform.python_version()}; NumPy {np.__version__}; SciPy {scipy.__version__}")
print("Lengths: vacuum wavelength lambda_0 = 1; k_0 = 2 pi. Real arrays float64; fields complex128.")

# %% [markdown]
# ## 1. A field can decay without being bound
#
# Throughout this series, four labels have different jobs:
#
# | Symbol | Meaning | Example here |
# |---|---|---|
# | $m\in\mathbb Z$ | Signed angular label of the full field under rotations | $e^{im\phi}$; TE01 has $m=0$ |
# | $p$ | Radial branch number | TE01 is the first TE radial branch, $p=1$ |
# | $\nu$ | Order in the radial Bessel equation | $\nu=|m|$ in an isotropic cylinder |
# | $\beta$ | Axial propagation constant | The fiber factor $e^{i\beta z}$ |
#
# These are not interchangeable. Later, an anisotropic shell changes $\nu$ without changing
# the integer rotation label $m$. In TE01, the last two digits identify angular and radial
# indices; a single index on a Bessel function is its order, not its radial branch number.
#
# Write the physical magnetic field as
#
# $$\mathbf H_{\rm physical}(\mathbf x,t)
# =H_*\operatorname{Re}\!\left[\mathbf h(\mathbf x)e^{-i\omega t}\right].$$
#
# We express lengths in vacuum wavelengths and electric fields in units of $Z_0H_*$, where
# $Z_0=\sqrt{\mu_0/\varepsilon_0}$. Lower-case $\mathbf e$ and $\mathbf h$ below are these
# normalized fields. The normalized time-averaged energy flux is
#
# $$\mathbf s=\frac{\langle\mathbf S\rangle}{Z_0H_*^2}
# =\frac12\operatorname{Re}(\mathbf e\times\mathbf h^*).$$
#
# For a nonmagnetic material of relative permittivity $\varepsilon$, Maxwell's equations are
# $\nabla\times\mathbf e=i k_0\mathbf h$ and
# $\nabla\times\mathbf h=-i k_0\varepsilon\mathbf e$ in these length units.
# The exterior is vacuum in all three examples, so $k_{\rm out}=k_0$.
#
# An **evanescent component** has an imaginary wave number along a specified direction,
# giving exponential decay in a homogeneous, translation-invariant region. This differs from
# the algebraic spreading of a propagating cylindrical wave. An evanescent component may
# transport energy along another direction. A **guided mode** satisfies the material boundary conditions
# and remains transversely confined as it propagates. A **radiative resonance** loses energy
# into outgoing waves. A near-surface decay profile does not distinguish these possibilities.
#
# The plane and cylinder examples have $\mathbf h=\hat{\mathbf z}h_z$ and are independent of $z$.
# The fiber propagates along $z$ and has additional field components. We name the components
# explicitly: the repository uses “TM” for $E_z$, while several optical conventions use “TM”
# for the in-plane electric-field polarization considered in the first two examples.

# %% [markdown]
# ## 2. A planar evanescent field
#
# Let the interface plane be $y=0$, with vacuum in $y>0$. Choose a real tangential wave number
# $b>k_0$. The exact exterior solution is
#
# $$h_z(x,y)=e^{ibx}e^{-\kappa y},\qquad \kappa=\sqrt{b^2-k_0^2}.$$
#
# Substitution into $(\partial_x^2+\partial_y^2+k_0^2)h_z=0$ gives
# $-b^2+\kappa^2+k_0^2=0$. Translation symmetry preserves $b$ at every height. Because it
# exceeds the vacuum wave number, the normal wave number remains imaginary everywhere.
#
# Maxwell's equations give
#
# $$e_x=-\frac{i\kappa}{k_0}h_z,\qquad e_y=\frac{b}{k_0}h_z,$$
#
# and therefore
#
# $$s_x=\frac{b}{2k_0}|h_z|^2,\qquad s_y=0.$$
#
# The field carries energy parallel to the plane. Its amplitude decays normally and its phase
# does not advance normally. We have prescribed an exterior solution, not specified the medium
# or illumination that produces it; total internal reflection is one possible realization.

# %%
b = 1.6 * K0
kappa = np.sqrt(b*b - K0*K0)
height = np.linspace(0, 5 / kappa, 501)
plane, dplane = planar_profile(height, K0, b)
ex_plane = 1j * dplane / K0
ey_plane = b * plane / K0
sy_plane = -0.5 * np.real(ex_plane * plane.conj())
sx_plane = 0.5 * np.real(ey_plane * plane.conj())
check("planar Helmholtz dispersion", -b*b + kappa*kappa + K0*K0, 3e-14)
check("planar normal Poynting flux", sy_plane, 1e-15)
check("planar tangential Poynting flux", sx_plane - b/(2*K0)*abs(plane)**2, 2e-15)

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5))
xx = np.linspace(0, 1.5, 301)
yy = np.linspace(0, 0.75, 181)
plane_map = np.real(np.exp(1j*b*xx[None, :]-kappa*yy[:, None]))
im = axes[0].imshow(plane_map, extent=[xx[0], xx[-1], yy[0], yy[-1]],
                    origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
axes[0].axhline(0, color=INK, lw=3)
axes[0].set(xlabel=r"Along the plane $x/\lambda_0$", ylabel=r"Height $y/\lambda_0$",
            title=r"Instantaneous $H_z/H_*$")
axes[0].grid(False)
fig.colorbar(im, ax=axes[0], fraction=0.045, pad=0.03)
axes[1].semilogy(kappa*height, abs(plane), lw=2.3, label="Field amplitude")
axes[1].semilogy(kappa*height, abs(plane)**2, lw=2, ls="--", label="Squared amplitude")
axes[1].set(xlabel=r"Normal distance $\kappa y$", ylabel="Relative value",
            title="Field and squared amplitude")
axes[1].legend(fontsize=9)
axes[2].plot(kappa*height, sx_plane, lw=2.3, label=r"Along the plane $s_x$")
axes[2].plot(kappa*height, sy_plane, lw=2, ls="--", label=r"Outward $s_y=0$")
axes[2].set(xlabel=r"Normal distance $\kappa y$", ylabel="Normalized power density",
            title="Energy flows along the surface")
axes[2].legend(fontsize=9)
save_figure(fig, "planar_field")

# %% [markdown]
# ## 3. A cylindrical outgoing wave
#
# Use cylindrical coordinates $(r,\phi,z)$ and take a field independent of $z$:
#
# $$h_z(r,\phi)=u_m(r)e^{im\phi},\qquad m\in\mathbb Z.$$
#
# The integer $m$ ensures that the field is single-valued after a full rotation. It labels a
# rotational mode, and it will become the focus of Notebook 02. Substituting into the wave
# equation gives
#
# $$u_m''+\frac1r u_m'+\left(k_0^2-\frac{m^2}{r^2}\right)u_m=0.$$
#
# With the time convention $e^{-i\omega t}$, the outgoing solution, normalized at a reference
# cylinder of radius $R$, is
#
# $$u_m(r)=\frac{H_m^{(1)}(k_0r)}{H_m^{(1)}(k_0R)},\qquad r\geq R.$$
#
# Here $R$ is the inner boundary of the exterior problem. We have not chosen the cylinder's
# material or imposed its interior matching conditions. This is an exact driven exterior
# partial wave, not a computed whispering-gallery eigenmode, linewidth, or quality factor.
# Its exterior behavior is the ingredient that a self-consistent resonance calculation must use.
#
# ### A finite barrier
#
# Rotation preserves $m$, while the tangential wave number decreases as the circumference grows:
# $k_\parallel(r)=m/r$. The WKB approximation treats the radial wave number as slowly varying
# away from a turning region. This local, large-order description gives
#
# $$k_r^2\simeq k_0^2-\frac{m^2}{r^2},\qquad r_t\simeq\frac{|m|}{k_0}.$$
#
# When $R<r_t$, the near-surface region is a barrier: the amplitude falls rapidly before joining
# an outgoing oscillatory wave. The marker $r_t$ is an asymptotic guide, not a discontinuity or
# a surface where energy first appears. More precisely, $v=\sqrt r\,u_m$ obeys
#
# $$v''+\left[k_0^2-\frac{m^2-1/4}{r^2}\right]v=0.$$
#
# Both turning markers approach one another at large $|m|$. The exact Hankel field is smooth
# through their neighborhood and has a small nonzero radial phase gradient even inside the barrier.

# %%
m, R = 12, 1.0
radius = np.linspace(R, 3.8, 1001)
cylinder, dcylinder = cylindrical_profile(radius, m, K0, R)
rt = abs(m) / K0
rt_transformed = np.sqrt(m*m - 0.25) / K0
radial_phase = np.unwrap(np.angle(cylinder))
phase_gradient = np.imag(dcylinder / cylinder)
current_exact = float(cylindrical_current(m, K0, R))
current_direct = radius * np.imag(cylinder.conj() * dcylinder)
sr_cylinder = np.imag(dcylinder * cylinder.conj()) / (2*K0)
sphi_cylinder = m * abs(cylinder)**2 / (2*K0*radius)
power_cylinder = 2*np.pi*radius*sr_cylinder
power_exact = np.pi / K0 * current_exact
check("cylindrical surface normalization", cylinder[0] - 1, 3e-15)
check("cylindrical Wronskian current across the barrier",
      current_direct/current_exact - 1, 2e-9)
check("integrated cylindrical outward power is constant",
      power_cylinder/power_exact - 1, 2e-9)
check("phase gradient carries the same radial current",
      radius*abs(cylinder)**2*phase_gradient/current_exact - 1, 2e-9)

fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
extent = 3.1
grid = np.linspace(-extent, extent, 451)
gx, gy = np.meshgrid(grid, grid)
gr, ga = np.hypot(gx, gy), np.arctan2(gy, gx)
map_u, _ = cylindrical_profile(np.maximum(gr, R), m, K0, R)
real_field = np.ma.masked_where(gr < R, np.real(map_u*np.exp(1j*m*ga)))
im = axes[0, 0].imshow(real_field, extent=[-extent, extent, -extent, extent], origin="lower",
                        cmap="RdBu_r", vmin=-1, vmax=1)
axes[0, 0].add_patch(Circle((0, 0), R, fc="#e2e4e5", ec=INK, lw=1.3))
axes[0, 0].add_patch(Circle((0, 0), rt, fill=False, ec=ORANGE, ls="--", lw=1.6))
axes[0, 0].text(0, 0, "Interior\nnot modeled", ha="center", va="center", fontsize=10)
axes[0, 0].set(xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$",
               title=rf"Exact exterior harmonic, $m={m}$")
axes[0, 0].grid(False)
fig.colorbar(im, ax=axes[0, 0], fraction=0.042, label=r"$\operatorname{Re}(H_z/H_*)$")
axes[0, 1].semilogy(radius, abs(cylinder), lw=2.3, label=r"$|u_m|$")
axes[0, 1].semilogy(radius, np.exp(-np.sqrt((m/R)**2-K0**2)*(radius-R)),
                    ls=":", lw=2, color=INK, label="Local planar decay")
axes[0, 1].axvspan(R, rt, color=ORANGE, alpha=0.09)
axes[0, 1].axvline(rt, color=ORANGE, ls="--", label=r"WKB marker $r_t$")
axes[0, 1].set(xlabel=r"Radius $r/\lambda_0$", ylabel="Amplitude relative to surface",
               ylim=(1e-5, 1.3), title="Rapid decay, then a radiative tail")
axes[0, 1].legend(fontsize=9)
axes[1, 0].plot(radius, radial_phase, lw=2.3, color=PURPLE)
axes[1, 0].axvspan(R, rt, color=ORANGE, alpha=0.09)
axes[1, 0].axvline(rt, color=ORANGE, ls="--")
axes[1, 0].set(xlabel=r"Radius $r/\lambda_0$", ylabel="Radial phase relative to surface (rad)",
               title="Smooth phase through the barrier")
axes[1, 1].plot(radius, (m/radius)/K0, lw=2.3, color=BLUE, label=r"$k_\parallel/k_0=m/(k_0r)$")
axes[1, 1].axhline(1, color=INK, lw=1.3, ls=":", label="Vacuum wave number")
axes[1, 1].axvline(rt, color=ORANGE, ls="--")
axes[1, 1].set(xlabel=r"Radius $r/\lambda_0$", ylabel="Tangential / vacuum wave number",
               title="Angular index fixed; wave number falls")
axes[1, 1].legend(fontsize=9)
save_figure(fig, "cylindrical_field")

# %% [markdown]
# ### Outward power is already present inside the barrier
#
# The electric components and radial Poynting vector are
#
# $$e_r=-\frac{m}{k_0r}h_z,\qquad e_\phi=-\frac{i}{k_0}u_m'e^{im\phi},\qquad
# s_r=\frac{1}{2k_0}\operatorname{Im}(u_m^*u_m').$$
#
# Write $H_m^{(1)}=J_m+iY_m$ and use the real-argument Wronskian
# $J_mY_m'-J_m'Y_m=2/(\pi k_0r)$, where the primes in this identity differentiate
# the Bessel argument. The radial current is exactly
#
# $$\mathcal{J}=r\operatorname{Im}(u_m^*u_m')
# =\frac{2}{\pi|H_m^{(1)}(k_0R)|^2}>0.$$
#
# Thus $s_r$ decreases as $1/r$, but the power crossing a full circle,
# $\mathcal{P}_r=2\pi r s_r=\pi\mathcal{J}/k_0$, is constant. Multiplying this normalized
# power by $Z_0H_*^2\lambda_0$ restores power per unit physical axial length. This differs from
# the planar wave's exactly zero normal flux. The barrier suppresses outgoing power; it does not
# make it vanish. The Wronskian also gives
# $\partial_r\arg u_m=\mathcal{J}/(r|u_m|^2)>0$.
#
# At sufficiently high order, evaluating the tiny current as the imaginary part of a product
# loses relative accuracy. We use the positive Wronskian formula for leakage curves and retain
# the direct-product check only where it is numerically resolved. Independent high-precision
# comparisons are part of the accompanying tests.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5))
axes[0].semilogy(radius, sr_cylinder, lw=2.3, label=r"Radial $s_r$")
axes[0].semilogy(radius, sphi_cylinder, lw=2, color=GREEN, label=r"Tangential $s_\phi$")
axes[0].set(xlabel=r"Radius $r/\lambda_0$", ylabel="Normalized power density",
            title="Outward flow and circulation")
axes[0].legend(fontsize=9)
axes[1].plot(radius, power_cylinder/power_exact, lw=2.2, label="Direct field calculation")
axes[1].axhline(1, color=INK, ls=":", label="Wronskian prediction")
axes[1].set(xlabel=r"Radius $r/\lambda_0$", ylabel=r"$2\pi r s_r/\mathcal{P}_r$",
            ylim=(0.98, 1.02), title="Conserved power through each circle")
axes[1].legend(fontsize=9)
axes[2].semilogy(radius, phase_gradient/K0, lw=2.3, color=PURPLE)
axes[2].set(xlabel=r"Radius $r/\lambda_0$", ylabel=r"$(\partial_r\arg u_m)/k_0$",
            title="Phase carries the radial current")
for ax in axes:
    ax.axvline(rt, color=ORANGE, ls="--", lw=1.2)
save_figure(fig, "cylindrical_power")

# %% [markdown]
# ## 4. A curved boundary with a truly evanescent exterior
#
# A straight dielectric fiber has a circular cross section but also an unbroken translation
# symmetry along its axis. Seek fields proportional to $e^{i\beta z}$. If
# $\beta>n_{\rm clad}k_0$, the exterior radial decay constant
# $q=\sqrt{\beta^2-n_{\rm clad}^2k_0^2}$ remains real at every radius. The axial propagation
# constant does not decrease as the circumference grows.
#
# To make this a genuine mode rather than an arbitrary decaying function, we solve the
# azimuthally symmetric **TE01** mode of a step-index fiber. “TE” here means $E_z=0$ relative
# to the fiber axis. This is the first TE branch, not the fundamental fiber mode, which is HE11.
# Let the core radius be $a$, and put
#
# $$u=a\sqrt{n_{\rm core}^2 k_0^2-\beta^2},\quad
# w=a\sqrt{\beta^2-n_{\rm clad}^2 k_0^2},\quad
# u^2+w^2=V^2=(k_0a)^2(n_{\rm core}^2-n_{\rm clad}^2).$$
#
# In each homogeneous region, the axial magnetic field satisfies
#
# $$h_z''+\frac1r h_z'+(n_j^2k_0^2-\beta^2)h_z=0.$$
#
# The coefficient is positive in the core and negative in the cladding. Normalize $h_z(a)=1$.
# Regularity at the axis and decay at infinity select
#
# $$h_z(r)=\begin{cases}
# J_0(ur/a)/J_0(u),&r\leq a,\\
# K_0(wr/a)/K_0(w),&r\geq a.
# \end{cases}$$
#
# Here $J_0$ is an ordinary Bessel function and $K_0$ is the decaying modified Bessel function.
# Capital $K_0$ names a function; lower-case $k_0$ is the vacuum wave number.
#
# In either homogeneous region, with $g=k_j^2-\beta^2$,
#
# $$e_\phi=-\frac{i k_0}{g}h_z',\qquad h_r=\frac{i\beta}{g}h_z'.$$
#
# Continuity of $h_z$ and $e_\phi$ gives the dispersion equation
#
# $$\frac{J_1(u)}{uJ_0(u)}+\frac{K_1(w)}{wK_0(w)}=0.$$
#
# We solve its first TE branch between the first zero of $J_0$ and the smaller of $V$ and
# the first zero of $J_1$, avoiding the Bessel-ratio poles. The resulting mode has
# $n_{\rm clad}k_0<\beta<n_{\rm core}k_0$. Its normal power is zero, while
#
# $$s_z=-\tfrac12\operatorname{Re}(e_\phi h_r^*)
# =\frac{k_0\beta}{2g^2}|h_z'|^2>0$$
#
# wherever the derivative is nonzero. At large radius,
# $K_0(qr)\sim\sqrt{\pi/(2qr)}e^{-qr}$: the field remains evanescent all the way outward.
# This is a counterexample to any claim that evanescent exterior fields require flat boundaries.
# The boundary is curved around the axis but straight along it. Bending the fiber axis would
# remove the translation symmetry used to conserve $\beta$; that is a different radiation problem.

# %%
fiber = solve_te01(a=0.75, ncore=1.5, nclad=1.0, k0=K0)
fiber_r = np.linspace(0, fiber.a + 6/fiber.q, 1101)
hz_fiber, ephi_fiber, hr_fiber = fiber.fields(fiber_r)
sr_fiber = fiber.radial_flux(fiber_r)
sz_fiber = fiber.axial_flux(fiber_r)
interface = fiber.interface_residuals()
for name, residual in interface.items():
    check(f"fiber interface: {name}", residual, 2e-11)
check("fiber has zero outward radial power", sr_fiber, 1e-15)
check("fiber carries nonnegative axial power", max(0.0, -float(np.min(sz_fiber))), 1e-15)
check("fiber propagation constant lies in guided interval",
      0.0 if fiber.kout < fiber.beta < fiber.kcore else 1.0, 0.0)
print(f"Solved TE01 mode: V={fiber.V:.10f}; u={fiber.u:.10f}; w={fiber.w:.10f}")
print(f"beta/k0={fiber.beta/K0:.10f}; exterior q/k0={fiber.q/K0:.10f}")

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7))
axes[0].plot(fiber_r, np.real(hz_fiber), lw=2.3, label=r"$h_z$")
axes[0].axvspan(0, fiber.a, color=BLUE, alpha=0.08)
axes[0].axvline(fiber.a, color=INK, ls="--", lw=1.2)
axes[0].set(xlabel=r"Radius $r/\lambda_0$", ylabel=r"Field, normalized by $H_z(a)$",
            title="A matched core and exterior")
outside_r = np.linspace(fiber.a, fiber.a+6/fiber.q, 501)
outside_h, _ = fiber.profile(outside_r)
axes[1].semilogy(fiber.q*(outside_r-fiber.a), abs(outside_h), lw=2.3, color=GREEN,
                 label=r"Exact $K_0(qr)/K_0(qa)$")
axes[1].semilogy(fiber.q*(outside_r-fiber.a), np.exp(-fiber.q*(outside_r-fiber.a)),
                 ls=":", color=INK, lw=2, label="Planar exponential with same q")
axes[1].set(xlabel=r"Distance outside core $q(r-a)$", ylabel="Relative field amplitude",
            title="No distant transition to radiation")
axes[1].legend(fontsize=9)
axes[2].plot(fiber_r, sz_fiber, lw=2.3, color=GREEN, label=r"Axial $s_z$")
axes[2].plot(fiber_r, sr_fiber, lw=2, color=ORANGE, ls="--", label=r"Radial $s_r=0$")
axes[2].axvline(fiber.a, color=INK, ls="--", lw=1.2)
axes[2].set(xlabel=r"Radius $r/\lambda_0$", ylabel="Normalized power density",
            title="Power follows the straight axis")
axes[2].legend(fontsize=9)
save_figure(fig, "fiber_mode")

# %% [markdown]
# ### A vector field can rotate without changing its pattern
#
# The electric field of this mode points around the axis: $\mathbf e=e_\phi(r)\mathbf e_\phi$.
# Its direction changes with position even though its cylindrical components have $m=0$.
# A **physical active rotation** through $\alpha$ rotates the positions and the arrows together:
# $[U(\alpha)\mathbf e](\mathbf x)=Q_\alpha\mathbf e(Q_\alpha^{-1}\mathbf x)$.
# The resulting field is identical to the original. The azimuthal arrows do not imply $m=1$.
# Notebook 02 will separate this operation from rotating only a pattern or only its arrows.
#
# The plot shows the real electric field at the common phase $\beta z-\omega t=\pi/2$,
# namely $\operatorname{Re}(i\mathbf e)$ at $z=0$. Its color background is the time-averaged
# axial power density, which is independent of that optical phase. Outside the dashed core
# boundary, the field decays across the fiber while transporting energy along its axis.
# Transverse localization and longitudinal transport are compatible; neither localization
# nor this ordinary guided mode is evidence of a topological boundary state.

# %%
fiber_grid = np.linspace(-1.15, 1.15, 23)
fiber_x, fiber_y = np.meshgrid(fiber_grid, fiber_grid)
fiber_points = np.stack((fiber_x, fiber_y, np.zeros_like(fiber_x)), axis=-1)
fiber_field = lambda points: te01_cartesian(fiber, points)
fiber_e, fiber_h = fiber_field(fiber_points)
fiber_rotation_angle = np.pi/3
fiber_rotated_e, fiber_rotated_h = transform_maxwell(
    fiber_field, fiber_points, rotation_z(fiber_rotation_angle))
check("TE01 full vector field is invariant under a physical rotation",
      max(np.max(abs(fiber_rotated_e-fiber_e)), np.max(abs(fiber_rotated_h-fiber_h))) /
      max(np.max(abs(fiber_e)), np.max(abs(fiber_h))), 3e-14)
fiber_vector_sz = .5*np.real(np.cross(fiber_e, fiber_h.conj())[..., 2])
check("Cartesian fiber Poynting vector matches the axial mode formula",
      fiber_vector_sz-fiber.axial_flux(np.hypot(fiber_x, fiber_y)), 3e-13)
fiber_color_x, fiber_color_y = np.meshgrid(np.linspace(-1.2, 1.2, 241), np.linspace(-1.2, 1.2, 241))
fiber_color_sz = fiber.axial_flux(np.hypot(fiber_color_x, fiber_color_y))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, electric, title in zip(axes, (fiber_e, fiber_rotated_e),
        ("Matched TE01 vector field", r"Joint physical rotation: $\alpha=60^\circ$")):
    shown = np.real(1j*electric)
    background = ax.pcolormesh(fiber_color_x, fiber_color_y, fiber_color_sz,
                               shading="nearest", cmap="YlGnBu", alpha=.65, rasterized=True)
    ax.quiver(fiber_x, fiber_y, shown[..., 0], shown[..., 1], color=INK,
              angles="xy", scale_units="xy", scale=11, width=.004)
    ax.add_patch(Circle((0, 0), fiber.a, fill=False, color=ORANGE, ls="--", lw=1.8))
    ax.set(aspect="equal", xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$", title=title)
    ax.grid(False)
fig.colorbar(background, ax=axes, label=r"Axial energy flux $s_z$")
save_figure(fig, "fiber_vector_rotation")

# %% [markdown]
# ### Comparing the three exterior profiles
#
# For a visual comparison, measure normal distance in each example's characteristic decay
# scale: $\kappa^{-1}$ for the plane, $[(m/R)^2-k_0^2]^{-1/2}$ for the cylinder, and $q^{-1}$
# for the fiber. All three longitudinal magnetic fields equal one at their reference surface.
# This is a comparison of field shapes, not equal total input power or equal device efficiency.
# In the fiber, the plotted phase is radial at fixed $z$; its phase advances along $z$.
# These scales are not exact surface slopes: for example, the fiber's logarithmic amplitude
# slope at $r=a$ has magnitude $qK_1(qa)/K_0(qa)$, rather than $q$ alone.
# The orange dotted marker belongs only to the cylindrical wave; neither the plane nor the
# fiber has a radial turning region in these examples.

# %%
normal_coordinate = np.linspace(0, 14, 701)
kappa_cylinder = np.sqrt((m/R)**2-K0*K0)
comparison_plane, _ = planar_profile(normal_coordinate/kappa, K0, b)
comparison_cylinder, _ = cylindrical_profile(R+normal_coordinate/kappa_cylinder, m, K0, R)
comparison_fiber, _ = fiber.profile(fiber.a+normal_coordinate/fiber.q)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for name, field, color, style in (("Plane", comparison_plane, BLUE, "-"),
                                  ("Circular outgoing wave", comparison_cylinder, ORANGE, "-"),
                                  ("Straight fiber", comparison_fiber, GREEN, "--")):
    axes[0].semilogy(normal_coordinate, abs(field), lw=2.3, color=color, label=name)
    axes[1].plot(normal_coordinate, np.unwrap(np.angle(field)), lw=2.3, color=color,
                 ls=style, label=name)
marker = kappa_cylinder*(rt-R)
for ax in axes:
    ax.axvline(marker, color=ORANGE, ls=":", lw=1.3, label="Cylindrical WKB marker")
    ax.set_xlabel("Normal distance / characteristic decay scale")
axes[0].set(ylabel="Field amplitude / surface amplitude", title="Similar near the surface; different far away")
axes[1].set(ylabel="Radial phase relative to surface (rad)", title="Radial phase reveals the outgoing wave")
axes[0].legend(fontsize=9)
axes[1].legend(fontsize=9)
save_figure(fig, "three_exteriors")

# %% [markdown]
# ## 5. The flat-surface limit must hold the tangential wave number fixed
#
# Sending $R$ to infinity while holding $m$ fixed would send the surface wave number $m/R$
# to zero. That does not approach the planar evanescent wave we started with. Instead, choose
# an integer sequence $m$ and set $R=m/b$ for the same fixed $b>k_0$. At normal height $s=r-R$,
#
# $$\frac{m}{r}=\frac{b}{1+s/R},\qquad
# u_m(R+s)\longrightarrow e^{-\kappa s}\quad\text{for fixed }s.$$
#
# The turning height is $s_t=R(b/k_0-1)$. It moves outward without bound. The approximation
# is therefore **nonuniform in observation distance**: it can be accurate on a fixed near-surface
# interval while excluding the distant region that still radiates at every finite radius.
#
# We measure the maximum absolute complex-field error over two planar decay lengths, with both
# fields normalized to one at the surface. Two interleaved integer sequences test the trend.
# No convergence rate is assumed or fitted from a single pair of points.

# %%
orders_even = np.array([8, 16, 32, 64, 128])
orders_odd = np.array([9, 17, 33, 65, 129])
near_s = np.linspace(0, 2/kappa, 401)
planar_near, _ = planar_profile(near_s, K0, b)
flat_rows = []
for family, orders in (("even", orders_even), ("odd", orders_odd)):
    family_errors = []
    for order in orders:
        rr = float(order/b)
        profile, _ = cylindrical_profile(rr+near_s, int(order), K0, rr)
        error = float(np.max(abs(profile-planar_near)))
        family_errors.append(error)
        flat_rows.append({"family": family, "m": int(order), "R": rr,
                          "max_complex_error": error,
                          "turning_height": rr*(b/K0-1)})
    check(f"flat limit improves on the {family} integer sequence",
          max(0.0, float(np.max(np.diff(family_errors)))), 0.0)
    check(f"flat limit final complex error on the {family} sequence", family_errors[-1], 0.006)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].plot(kappa*near_s, planar_near.real, color=INK, lw=2.5, label="Planar limit")
for order, color in zip((8, 32, 128), (ORANGE, PURPLE, BLUE)):
    rr = order/b
    field, _ = cylindrical_profile(rr+near_s, order, K0, rr)
    axes[0].plot(kappa*near_s, abs(field), color=color, lw=1.9, label=f"m = {order}")
axes[0].set(xlabel=r"Fixed near-surface distance $\kappa s$", ylabel="Field amplitude",
            title="Locally approaching the planar field")
axes[0].legend(fontsize=9)
for family, marker_style, color in (("even", "o", BLUE), ("odd", "s", ORANGE)):
    rows = [row for row in flat_rows if row["family"] == family]
    axes[1].loglog([row["R"] for row in rows], [row["max_complex_error"] for row in rows],
                   marker=marker_style, lw=1.7, color=color, label=f"{family.capitalize()} m")
axes[1].set(xlabel=r"Cylinder radius $R/\lambda_0$", ylabel="Maximum complex-field error",
            title="Agreement across two integer families")
axes[1].legend(fontsize=9)
for order, color in zip((8, 32, 128), (ORANGE, PURPLE, BLUE)):
    rr = order/b
    s = np.linspace(0, 1.5*rr*(b/K0-1), 501)
    axes[2].plot(kappa*s, (order/(rr+s))/K0, color=color, lw=2, label=f"m = {order}")
axes[2].axhline(1, color=INK, ls=":")
axes[2].set(xlabel=r"Normal distance $\kappa s$", ylabel=r"$m/[k_0(R+s)]$",
            title="The turning region moves outward")
axes[2].legend(fontsize=9)
save_figure(fig, "flat_limit")

# %% [markdown]
# ### Leakage can be much smaller than the local field correction
#
# For a large-order barrier, its leading WKB action is
#
# $$I=\int_R^{|m|/k_0}\sqrt{\frac{m^2}{r^2}-k_0^2}\,dr
# =|m|\operatorname{arcosh}\!\frac{|m|}{k_0R}
# -\sqrt{m^2-(k_0R)^2}.$$
#
# At fixed $b=m/R$, the action grows proportionally to $R$. The leading asymptotic estimate
# for our **surface-normalized current** is
#
# $$\mathcal{J}_{\rm WKB}\simeq\sqrt{m^2-(k_0R)^2}\,e^{-2I}.$$
#
# This is an asymptotic comparison, not an exact identity. The prefactor matters if absolute
# currents are compared. We evaluate the exact Wronskian current in logarithmic form to preserve
# tiny values. A model that keeps only algebraic corrections in curvature can miss exponentially
# small radiative leakage. Such leakage is distinct from material absorption, which is absent here.
# We do not infer a resonator lifetime from a surface-normalized exterior field.

# %%
leak_orders = np.arange(8, 161, 4)
leak_rows = []
for order in leak_orders:
    rr = float(order/b)
    action = float(wkb_action(int(order), K0, rr))
    log_exact = float(cylindrical_log_current(int(order), K0, rr))
    log_wkb = 0.5*np.log(order*order-(K0*rr)**2)-2*action
    leak_rows.append({"m": int(order), "R": rr, "action": action,
                      "log_current_exact": log_exact, "log_current_wkb": float(log_wkb),
                      "relative_wkb_error": float(abs(np.expm1(log_wkb-log_exact)))})
check("Wronskian logarithmic leakage values are finite",
      0.0 if np.all(np.isfinite([row["log_current_exact"] for row in leak_rows])) else 1.0, 0.0)
check("large-order WKB current improves over its first case",
      max(0.0, leak_rows[-1]["relative_wkb_error"]-leak_rows[0]["relative_wkb_error"]), 0.0)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
leak_r = np.array([row["R"] for row in leak_rows])
axes[0].plot(leak_r, np.array([row["log_current_exact"] for row in leak_rows])/np.log(10),
              color=BLUE, lw=2.5, label="Exact Wronskian current")
axes[0].plot(leak_r, np.array([row["log_current_wkb"] for row in leak_rows])/np.log(10),
              color=ORANGE, lw=1.8, ls="--", label="Leading WKB action and prefactor")
axes[0].set(xlabel=r"Radius $R/\lambda_0$ at fixed $b/k_0$", ylabel=r"$\log_{10}\mathcal{J}$",
            title="Leakage falls exponentially")
axes[0].legend(fontsize=9)
axes[1].loglog(leak_orders, [row["relative_wkb_error"] for row in leak_rows],
                color=PURPLE, lw=2, marker=".")
axes[1].set(xlabel="Angular order m", ylabel="Relative error of leading WKB current",
            title="Error of the leading WKB estimate")
save_figure(fig, "leakage_asymptotics")

# %% [markdown]
# ## 6. What was established, and what remains open
#
# | Exterior field | Conserved propagation quantity | Behavior far from the surface | Normal power |
# |---|---|---|---|
# | Plane | Tangential wave number $b>k_0$ | Exponential decay | Exactly zero |
# | Circular outgoing harmonic | Integer angular index $m$ | Outgoing Hankel wave | Positive through every circle |
# | Straight fiber TE01 mode | Axial wave number $\beta>n_{\rm clad}k_0$ | Modified-Bessel decay | Exactly zero |
#
# Flatness is not required for an evanescent exterior field. The available radiation channels,
# the material environment, and the quantities conserved by the geometry decide whether the
# exterior can remain confined. The cylindrical case considered here has vacuum extending to
# infinity outside a convex reference boundary. A concave cavity or a different surrounding
# medium changes the problem; no general theorem about every curved surface follows from it.
#
# **Checks performed here:** planar Maxwell dispersion and power; cylindrical normalization,
# Wronskian current, phase gradient, and integrated radial power; the fiber dispersion root and
# interface conditions; nonnegative axial and zero radial fiber flux; and the flat limit along
# two integer sequences. Independent tests compare special functions with higher precision and
# examine radial differential equations by numerical differentiation.
#
# **Not established:** a quality factor for a material cylinder, accuracy of a hyperlens effective
# medium, coupling from a specified physical source, or any imaging resolution. The cylindrical
# current is small but not absent at high angular order; a finite-order channel is not eliminated
# merely because it has an exterior tunneling region.
#
# These observations motivate the next steps. Notebook 02 will develop the rotational meaning of
# $m$ and angular projections. Later, a hyperbolic shell will modify the material dispersion so
# that otherwise strongly attenuated angular information can traverse the shell while $m/r$
# decreases. Whether an explicit layered device actually preserves that information will require
# comparing complex fields, energy budgets, and measurement conditions.
#
# ### References and reading
#
# - M. V. Berry, *Attenuation and focusing of electromagnetic surface waves rounding gentle bends*,
#   Journal of Physics A **8**, 1952–1971 (1975), especially Sections 2–5.
#   [Author manuscript](https://michaelberryphysics.wordpress.com/wp-content/uploads/2013/07/berry047.pdf).
#   Its convex-bend calculation motivates the barrier picture; its material matching problem is
#   more specific than the exterior-only cylinder calculation here.
# - K. Hasegawa, J. U. Nöckel, and M. Deutsch, *Curvature-induced radiation of surface plasmon
#   polaritons propagating around bends*, Physical Review A **75**, 063816 (2007).
#   [Open manuscript](https://arxiv.org/abs/physics/0703150).
# - K. Okamoto, *Fundamentals of Optical Waveguides*, third edition, Academic Press (2022),
#   Chapter 3, Sections 3.1–3.3. The TE fiber dispersion and field matching supply a complete
#   guided-mode control. No reference files are required to run this notebook.
# - Z. Jacob, L. V. Alekseyev, and E. Narimanov, *Optical Hyperlens: Far-field imaging beyond
#   the diffraction limit*, Optics Express **14**, 8247–8256 (2006).
#   [Open manuscript](https://arxiv.org/abs/physics/0607277). This is motivation for later notebooks,
#   not a hyperlens result calculated here.

# %%
summary = {
    "schema": "hyperlens-nb01-v2",
    "conventions": {"time": "exp(-i omega t)", "lambda0": 1.0, "k0": K0,
                    "magnetic_field_unit": "H_star", "electric_field_unit": "Z0 H_star",
                    "power_density_unit": "Z0 H_star^2", "exterior_epsilon": 1.0},
    "plane": {"b": b, "kappa": kappa, "normal_flux_max": float(np.max(abs(sy_plane)))},
    "cylinder": {"m": m, "R": R, "turning_radius_wkb": rt,
                 "turning_radius_transformed_ode": rt_transformed,
                 "radial_current": current_exact, "normalized_radial_power": power_exact,
                 "direct_current_relative_error": float(np.max(abs(current_direct/current_exact-1)))},
    "fiber": {key: float(getattr(fiber, key)) for key in
              ("a", "ncore", "nclad", "k0", "V", "u", "w", "beta", "q")},
    "fiber_interface_residuals": interface,
    "vector_rotation": {"angle": fiber_rotation_angle, "arrow_optical_phase": "pi/2",
                        "action": "E'(x)=Q E(Q^-1 x); H'(x)=det(Q) Q H(Q^-1 x)"},
    "flat_limit": {"height_interval": [0, float(2/kappa)], "rows": flat_rows},
    "leakage": leak_rows,
    "checks": checks,
    "figures": figure_paths,
    "versions": {"python": platform.python_version(), "numpy": np.__version__,
                 "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
    "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (ROOT/"evanescent.py", ROOT/"symmetry.py", ROOT/"_build"/"nb01.py")},
}
(RESULTS / "nb01_summary.json").write_text(json.dumps(summary, indent=2, default=json_ready)+"\n")
# Store sampled values as well as headline checks, so every plotted profile can be audited.
np.savez_compressed(RESULTS / "nb01_profiles.npz", plane_height=height, plane=plane,
                    cylinder_radius=radius, cylinder=cylinder, cylinder_derivative=dcylinder,
                    cylinder_phase=radial_phase, cylinder_radial_flux=sr_cylinder,
                    fiber_radius=fiber_r, fiber_hz=hz_fiber, fiber_radial_flux=sr_fiber,
                    fiber_axial_flux=sz_fiber, flat_height=near_s, flat_planar=planar_near)
display(Markdown(f"**Execution record:** {len(checks)} checks passed. "
                 f"Saved {len(figure_paths)//2} figures in PNG and SVG, sampled profiles, and a "
                 "machine-readable summary under `results/`. Figures above are calculated fields; "
                 "no heavy simulation was launched."))
