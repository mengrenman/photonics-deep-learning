# %% [markdown]
# # Angular momentum: from rotations to image detail
#
# Imagine two narrow features drawn on a circle. We can describe the pattern by sampling many
# points, or by adding simple waves that wind around the circle. The second description exposes
# a useful connection: the same integer that labels those angular waves also labels how they
# transform under rotations. In a cylindrical wave equation, that integer enters the radial
# Bessel equation. This is the origin of the angular-momentum label used in hyperlens papers.
#
# We will make that connection visible, recover the full vector Maxwell field, and measure the
# angular momentum carried by its stress. Then we will propagate a two-feature boundary field
# through vacuum and ask which angular components survive with appreciable amplitude.
#
# **Route:** phase winding → rotations and SO(2) → vector fields and angular momentum flux →
# angular channels → outward propagation → independent numerical controls → the hyperlens connection.
#
# **Scope.** The calculations are exact outgoing vacuum solutions, evaluated in double precision.
# The two-feature example prescribes a complex magnetic field on an inner circle. It establishes
# a propagation reference for later notebooks; it does not solve an object's illumination,
# source backaction, detector response, or imaging resolution. The numerical truncation and
# angular sampling are checked separately. No FEM or FDTD calculation is required here.

# %%
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import base64
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.special import hankel1, ive
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm, SymLogNorm
from matplotlib.patches import Circle
from IPython.display import display, Markdown, Image, HTML

from angular import (angular_orders, project_uniform, reconstruct, rotate_coefficients,
                     propagate_modes, exterior_fields, radial_power_spectral,
                     angular_flux_spectral)
from evanescent import cylindrical_current, cylindrical_profile, solve_te01
from symmetry import rotation_z, transform_maxwell, te01_cartesian, MIRROR_Y

ROOT = Path.cwd()
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
K0, R = 2*np.pi, 1.0
BLUE, ORANGE, GREEN, PURPLE = "#2467a6", "#d56b36", "#168479", "#8257a6"
PAPER, INK = "#fbfaf7", "#253444"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10.5,
    "axes.titlesize": 12, "axes.labelsize": 10.5,
    "figure.constrained_layout.use": True,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.18, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=[BLUE, ORANGE, GREEN, PURPLE]),
})
plt.ioff()
checks, figure_paths = [], []


def check(name, error, tolerance):
    value = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(value) and value <= tolerance)
    checks.append({"name": name, "error": value, "tolerance": float(tolerance), "passed": passed})
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {value:.3e} <= {tolerance:.2e}")
    assert passed, name


def save_figure(fig, stem, description):
    for extension in ("png", "svg"):
        path = FIGURES / f"02_{stem}.{extension}"
        fig.savefig(path)
        if extension == "svg":
            # Keep generated XML tidy without changing its geometry or text.
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
        figure_paths.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    display(Image(filename=str(FIGURES/f"02_{stem}.png")),
            metadata={"image/png": {"alt": description}, "alt": description})


def uniform_angles(count):
    return 2*np.pi*np.arange(count)/count


def flux_integrals(radii, hz, er, ephi):
    """Full-circle trapezoidal integrals on a uniform endpoint-excluded grid."""
    sr = 0.5*np.real(ephi*hz.conj())
    outward_angular_stress = -0.5*np.real(er*ephi.conj())
    power = 2*np.pi*radii*np.mean(sr, axis=-1)
    angular_flux = 2*np.pi*radii**2*np.mean(outward_angular_stress, axis=-1)
    return power, angular_flux


print(f"Python {platform.python_version()}; NumPy {np.__version__}; SciPy {scipy.__version__}")
print("Vacuum wavelength = 1; k0 = 2 pi; exp(-i omega t); float64 and complex128.")

# %% [markdown]
# ## 1. An angular wave is a phase pattern
#
# On a circle, the simplest complex patterns are
#
# $$f_m(\phi)=e^{im\phi},\qquad m=0,\pm1,\pm2,\ldots.$$
#
# As $\phi$ makes one full turn, the phase winds through $2\pi m$. Positive and negative orders
# wind in opposite directions. Every one of these patterns has $|f_m|^2=1$: phase winding alone
# does not create bright and dark intensity lobes. The colors below encode phase, not brightness.
# The field is single-valued because $f_m(\phi+2\pi)=f_m(\phi)$.
#
# A real standing pattern is a superposition:
#
# $$\sqrt2\cos(m\phi)=\frac{e^{im\phi}+e^{-im\phi}}{\sqrt2}.$$
#
# Its squared amplitude has $2|m|$ peaks. Counting those peaks does not tell us the sign of
# angular momentum. The two contributions have opposite signed angular indices.

# %%
phi = uniform_angles(512)
fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.0), subplot_kw={"projection": "polar"})
phase_norm = Normalize(-np.pi, np.pi)
for ax, order in zip(axes, (-3, 0, 1, 4)):
    ax.scatter(phi, np.ones_like(phi), c=np.angle(np.exp(1j*order*phi)),
               cmap="twilight_shifted", norm=phase_norm, s=35, linewidths=0)
    ax.set(ylim=(0, 1.17), yticks=[], title=f"m = {order}")
    ax.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2], ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    ax.grid(alpha=0.15)
fig.colorbar(matplotlib.cm.ScalarMappable(norm=phase_norm, cmap="twilight_shifted"),
             ax=axes, fraction=0.024, pad=0.035, ticks=[-np.pi, 0, np.pi],
             label="Field phase (rad)")
save_figure(fig, "phase_orders", "Four constant-magnitude angular waves with different signed phase windings.")

# %% [markdown]
# ## 2. Why rotations select integers: the SO(2) representation
#
# A rotation in the plane is the matrix
#
# $$Q(\alpha)=\begin{pmatrix}\cos\alpha&-\sin\alpha\\
#                            \sin\alpha&\cos\alpha\end{pmatrix}.$$
#
# These matrices form the group SO(2): multiplication adds angles, the identity is a zero-angle
# rotation, and the inverse reverses the angle. Angles differing by $2\pi$ describe the same element.
# A **representation** describes how the same group acts on another space, here the space of fields.
#
# We use an active rotation: move the pattern while leaving the coordinate axes fixed.
#
# $$[U(\alpha)f](\phi)=f(\phi-\alpha).$$
#
# For one angular harmonic,
#
# $$U(\alpha)f_m=e^{-im\alpha}f_m.$$
#
# Its one-dimensional span is invariant under every rotation. The complex number
# $\chi_m(\alpha)=e^{-im\alpha}$ is a one-dimensional representation, also called a character:
# $\chi_m(\alpha+\beta)=\chi_m(\alpha)\chi_m(\beta)$.
# A continuous unitary character has this exponential form, and $\chi_m(2\pi)=1$ forces integer $m$.
# Over the complex numbers these characters are the irreducible representations of SO(2).
# Over the real numbers, a nonzero order appears as the two-dimensional cosine/sine pair.
# Here and throughout the series, $m$ is the signed angular label, $p$ a radial branch,
# $\nu$ the radial Bessel order, and $\beta$ an axial propagation constant. Our vacuum
# examples have $\beta=0$; the fiber used below has $\beta>0$ and $m=0$, $p=1$.
#
# Infinitesimally, the dimensionless rotation generator is
#
# $$L_z=-i\partial_\phi,\qquad L_z f_m=m f_m,\qquad U(\alpha)=e^{-i\alpha L_z}.$$
#
# This integer already follows from classical rotational symmetry. Multiplying the generator
# by $\hbar$ gives its usual quantum units, but quantization is not needed for this calculation.
# The phase sign above follows our explicitly stated active-rotation convention.
#
# ### The connection to Bessel functions
#
# In homogeneous vacuum, insert $h_z(r,\phi)=u_m(r)e^{im\phi}$ into
# $(\nabla^2+k_0^2)h_z=0$, with no $z$ dependence. The result is
#
# $$u_m''+\frac1r u_m'+\left(k_0^2-\frac{m^2}{r^2}\right)u_m=0.$$
#
# That is Bessel's radial equation of order $|m|$. The signed angular label comes from rotations;
# the radial equation sees $m^2$. Interior regularity selects $J_{|m|}$, while an outgoing
# exterior condition selects $H_{|m|}^{(1)}$ for our time dependence $e^{-i\omega t}$.
# A separate radial mode number, when boundary conditions quantize radial branches, counts
# something different. Notebook 01's TE01 fiber mode illustrates that distinction.

# %%
m_demo, alpha = 3, 0.37
orders_demo = angular_orders(m_demo)
helical = np.zeros(len(orders_demo), complex)
helical[orders_demo == m_demo] = 1
standing = np.zeros_like(helical)
standing[np.abs(orders_demo) == m_demo] = 1/np.sqrt(2)
rotated = reconstruct(rotate_coefficients(helical, orders_demo, alpha), orders_demo, phi)
standing_field = reconstruct(standing, orders_demo, phi)
check("active scalar rotation agrees with shifted coordinates",
      rotated-np.exp(1j*m_demo*(phi-alpha)), 8e-15)
check("standing pattern is the equal opposite-order superposition",
      standing_field-np.sqrt(2)*np.cos(m_demo*phi), 5e-15)
check("helical and standing patterns have the same angular mean squared amplitude",
      np.mean(abs(standing_field)**2)-np.mean(abs(np.exp(1j*m_demo*phi))**2), 3e-15)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
axes[0].plot(phi/np.pi, np.cos(m_demo*phi), lw=2, label="Original real field")
axes[0].plot(phi/np.pi, rotated.real, lw=2, ls="--", label="Actively rotated")
axes[0].set(xlabel=r"Angle $\phi/\pi$", ylabel=r"$\operatorname{Re} f$", title="Rotation shifts the pattern")
axes[0].legend(fontsize=8.5)
axes[1].plot(phi/np.pi, np.ones_like(phi), lw=2, label="One signed order")
axes[1].plot(phi/np.pi, abs(standing_field)**2, lw=2, label="Equal opposite orders")
axes[1].set(xlabel=r"Angle $\phi/\pi$", ylabel=r"Squared amplitude $|f|^2$", title="Lobes come from interference")
axes[1].legend(fontsize=8.5)
axes[2].bar(orders_demo-0.15, abs(helical)**2, width=.3, label="One signed order")
axes[2].bar(orders_demo+0.15, abs(standing)**2, width=.3, label="Equal opposite orders")
axes[2].set(xlabel="Angular order m", ylabel="Squared coefficient magnitude", title="The signed spectrum differs")
axes[2].legend(fontsize=8.5)
save_figure(fig, "rotation_and_standing", "Active rotation, uniform versus standing-wave squared amplitudes, and their signed angular spectra.")

# %% [markdown]
# The animation below varies the **imposed spatial rotation angle** through one pattern period.
# It is not a time-domain propagation calculation. The helical phase ring rotates while its
# magnitude stays constant; the standing pattern's squared amplitude rotates visibly.

# %%
sys.path.insert(0, str(ROOT / "_build"))
from rotation_animation import build_rotation_animation
animation_path = FIGURES / "02_rotations.gif"
animation_record = build_rotation_animation(animation_path, m=m_demo, frames=32)
animation_data = base64.b64encode(animation_path.read_bytes()).decode("ascii")
display(HTML('<img alt="An imposed spatial rotation of a helical phase ring and a standing angular pattern." '
             'style="max-width:100%;height:auto" src="data:image/gif;base64,'+animation_data+'">'))

# %% [markdown]
# ## 3. The electromagnetic vector rotates too
#
# We measure lengths in vacuum wavelengths, take $k_0=2\pi$, and write
# $\mathbf H_{\rm phys}=H_*\operatorname{Re}[\mathbf h e^{-i\omega t}]$ and
# $\mathbf E_{\rm phys}=Z_0H_*\operatorname{Re}[\mathbf e e^{-i\omega t}]$.
# Here $Z_0=\sqrt{\mu_0/\varepsilon_0}$. For the $z$-independent $h_z$ polarization,
#
# $$e_r=\frac{i}{k_0r}\partial_\phi h_z,\qquad
# e_\phi=-\frac{i}{k_0}\partial_r h_z.$$
#
# For a single order, both cylindrical electric components have the factor $e^{im\phi}$.
# Their basis vectors also depend on $\phi$. In Cartesian components,
#
# $$e_x+i e_y=e^{i\phi}(e_r+i e_\phi),\qquad
# e_x-i e_y=e^{-i\phi}(e_r-i e_\phi).$$
#
# Thus these combinations have angular orders $m+1$ and $m-1$, respectively. This is a basis
# effect, not evidence that a rotationally symmetric vacuum has mixed the full field into
# different total-angular-momentum sectors.
#
# The active vector transformation rotates both the position and the vector:
#
# $$[U(\alpha)\mathbf e](r,\phi)=Q(\alpha)\mathbf e(r,\phi-\alpha).$$
#
# In Cartesian components its generator is
#
# $$J_z=-i\partial_\phi+S_z,\qquad
# S_z=\begin{pmatrix}0&-i&0\\i&0&0\\0&0&0\end{pmatrix}.$$
#
# The spatial derivative rotates the dependence on position; $S_z$ rotates the vector
# components. The complete Maxwell field reconstructed from $h_z\propto e^{im\phi}$ is an
# eigenfield of this total generator with eigenvalue $m$. Its $z$-directed magnetic component
# itself has no component-rotation contribution about the $z$ axis.
#
# This connects to the earlier polarization notebooks, but we will measure total angular
# momentum here. A scalar phase factor alone is insufficient to assign separate local spin
# and orbital densities to a nonparaxial field.

# %%
vector_m, vector_r = 2, 1.35
vector_orders = angular_orders(6)
vector_a = np.zeros(len(vector_orders), complex)
vector_a[vector_orders == vector_m] = 1
vh, ver, vep = exterior_fields(np.array([vector_r]), phi, vector_a, vector_orders, K0, R)
vex = ver[0]*np.cos(phi)-vep[0]*np.sin(phi)
vey = ver[0]*np.sin(phi)+vep[0]*np.cos(phi)
vplus = project_uniform(vex+1j*vey, 6)
vminus = project_uniform(vex-1j*vey, 6)
check("Cartesian plus combination occupies m+1",
      np.max(abs(vplus[vector_orders != vector_m+1]))/np.max(abs(vplus)), 5e-14)
check("Cartesian minus combination occupies m-1",
      np.max(abs(vminus[vector_orders != vector_m-1]))/np.max(abs(vminus)), 5e-14)
# Differentiate Cartesian components spectrally, then add the vector rotation.
vex_c, vey_c = project_uniform(vex, 6), project_uniform(vey, 6)
jx = reconstruct(vector_orders*vex_c, vector_orders, phi)-1j*vey
jy = reconstruct(vector_orders*vey_c, vector_orders, phi)+1j*vex
check("full Cartesian Maxwell field has total Jz eigenvalue m",
      np.r_[jx-vector_m*vex, jy-vector_m*vey]/max(np.max(abs(vex)), np.max(abs(vey))), 8e-14)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
sample = np.arange(0, len(phi), 16)
axes[0].plot(vector_r*np.cos(phi), vector_r*np.sin(phi), color=INK, alpha=.35)
axes[0].quiver(vector_r*np.cos(phi[sample]), vector_r*np.sin(phi[sample]),
               vex[sample].real, vey[sample].real, color=BLUE,
               angles="xy", scale_units="xy", scale=2.5, width=.006)
axes[0].set(aspect="equal", xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$",
            xlim=(-1.8,1.8), ylim=(-1.8,1.8), title="Real electric field at phase zero")
axes[1].bar(vector_orders, abs(vplus), color=ORANGE)
axes[1].set(xlabel="Cartesian angular order", ylabel=r"$|(e_x+i e_y)_\ell|$",
            title=rf"Plus combination: $\ell=m+1={vector_m+1}$")
axes[2].bar(vector_orders, abs(vminus), color=GREEN)
axes[2].set(xlabel="Cartesian angular order", ylabel=r"$|(e_x-i e_y)_\ell|$",
            title=rf"Minus combination: $\ell=m-1={vector_m-1}$")
save_figure(fig, "vector_indices", "Cartesian electric-field arrows and spectra show shifted component orders while the full field retains total angular index m.")

# %% [markdown]
# ### Three different operations that can look like a rotation
#
# At fixed laboratory coordinates, separate the argument of a Cartesian vector field from
# its components. For a proper rotation $Q=Q_\alpha$, the three active operations are
#
# | Operation | Electric field after the operation |
# |---|---|
# | Coordinate-only: move the spatial dependence, keep Cartesian arrows fixed | $\mathbf e(Q^{-1}\mathbf x)$ |
# | Polarization-only: rotate every arrow at its existing position | $Q\mathbf e(\mathbf x)$ |
# | Joint physical rotation: move positions and arrows together | $Q\mathbf e(Q^{-1}\mathbf x)$ |
#
# “Coordinate-only” here means actively rotating the argument; it is **not** a passive
# relabeling of axes. A passive change of coordinates must also transform components and
# describes the same field. “Polarization-only” names the component operation in this table;
# for a nonparaxial spatially varying field, it need not produce another exact Maxwell mode.
# The full physical action must transform both $\mathbf e$ and $\mathbf h$, together with
# sources and materials if those are not invariant. We do not assume separate spatial and
# polarization rotations are symmetries of this Maxwell problem.
#
# The matched TE01 fiber from Notebook 01 makes the distinction visible. Its azimuthal
# electric arrows are unchanged by the joint operation, as expected for total angular label
# $m=0$. Each separate operation tilts them away from the azimuthal direction. All panels
# use the same arrow scale and the same optical phase, $\operatorname{Re}(i\mathbf e)$ at $z=0$.

# %%
rotation_fiber = solve_te01(a=.75, ncore=1.5, nclad=1, k0=K0)
rotation_phi = 2*np.pi*np.arange(24)/24
rotation_radius = np.array([.3, .6, .9])[:, None]
rotation_x = rotation_radius*np.cos(rotation_phi)
rotation_y = rotation_radius*np.sin(rotation_phi)
rotation_points = np.stack((rotation_x, rotation_y, np.zeros_like(rotation_x)), axis=-1)
rotation_field = lambda points: te01_cartesian(rotation_fiber, points)
rotation_alpha = np.pi/3
rotation_q = rotation_z(rotation_alpha)
original_e, original_h = rotation_field(rotation_points)
coordinate_e, coordinate_h = rotation_field(rotation_points @ rotation_q)
polarization_e, polarization_h = original_e @ rotation_q.T, original_h @ rotation_q.T
joint_e, joint_h = transform_maxwell(rotation_field, rotation_points, rotation_q)
check("joint physical rotation preserves the complete m=0 fiber mode",
      max(np.max(abs(joint_e-original_e)), np.max(abs(joint_h-original_h))), 8e-14)
check("coordinate and component actions compose to the joint rotation",
      coordinate_e @ rotation_q.T-joint_e, 2e-14)
fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.5))
for ax, electric, title, color in zip(axes,
        (original_e, coordinate_e, polarization_e, joint_e),
        ("Original TE01", "Coordinate-only", "Polarization-only", "Joint physical rotation"),
        (INK, BLUE, ORANGE, GREEN)):
    shown = np.real(1j*electric)
    ax.quiver(rotation_x, rotation_y, shown[..., 0], shown[..., 1], color=color,
              angles="xy", scale_units="xy", scale=6, width=.008, pivot="mid")
    ax.add_patch(Circle((0, 0), rotation_fiber.a, fill=False, color=INK, ls="--", alpha=.45))
    ax.set(aspect="equal", xlim=(-1.15, 1.15), ylim=(-1.15, 1.15),
           xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$", title=title)
fig.suptitle(r"One field, three actions: $\alpha=60^\circ$; only the joint action is the physical rotation", fontsize=12)
save_figure(fig, "three_rotations", "Original azimuthal TE01 electric field and coordinate-only, polarization-only, and joint rotations with a common scale and optical phase.")

# %% [markdown]
# ### Reflections add the missing relation between opposite angular orders
#
# Rotations alone form SO(2). Adding a vertical mirror, here
# $M:(x,y,z)\mapsto(x,-y,z)$ or $\phi\mapsto-\phi$, gives O(2). It obeys
# $M^2=I$ and $M U(\alpha)M=U(-\alpha)$. SO(2) does **not** require a device to
# respond equally to $+m$ and $-m$: they are different complex characters. The mirror symmetry
# of the vacuum, circular isotropic fiber, and diagonal cylindrical tensors considered here
# supplies that additional relation. A rotationally symmetric medium that breaks this mirror
# symmetry would need a separate analysis.
#
# An electric field is a **polar vector**, whereas a magnetic field is an **axial vector**.
# For any orthogonal matrix $Q$, their physical transformations are
#
# $$\mathbf e'(\mathbf x)=Q\mathbf e(Q^{-1}\mathbf x),\qquad
# \mathbf h'(\mathbf x)=\det(Q)Q\mathbf h(Q^{-1}\mathbf x).$$
#
# Since $\det(M)=-1$, this mirror sends
# $h_z(r,\phi)\mapsto-h_z(r,-\phi)$ and thus $e^{im\phi}\mapsto-e^{-im\phi}$.
# Omitting the minus sign would reflect a mathematical scalar rather than the actual magnetic
# component. A scalar-even $h_z\propto\cos(m\phi)$ therefore has **odd physical mirror parity**;
# $\sin(m\phi)$ has even physical mirror parity. This includes mirror-odd TE01 despite its
# rotational label $m=0$. “Odd” here means the complete electric and magnetic fields change
# by the common factor $-1$, not that the intensity image changes sign.
#
# We compare a physically reflected vector field with an independently reconstructed $-m$
# solution. Their outward powers agree, and their total axial angular-momentum fluxes have
# opposite signs. The latter observable is derived in the next section.

# %%
def harmonic_cartesian(points, signed_m):
    radius = np.hypot(points[..., 0], points[..., 1])
    angle = np.arctan2(points[..., 1], points[..., 0])
    radial, derivative = cylindrical_profile(radius, signed_m, K0, R)
    hz = radial*np.exp(1j*signed_m*angle)
    er = -signed_m*hz/(K0*radius)
    ep = -1j*derivative*np.exp(1j*signed_m*angle)/K0
    zeros = np.zeros_like(hz)
    return (np.stack((er*np.cos(angle)-ep*np.sin(angle),
                      er*np.sin(angle)+ep*np.cos(angle), zeros), axis=-1),
            np.stack((zeros, zeros, hz), axis=-1))

mirror_points = np.stack((vector_r*np.cos(phi), vector_r*np.sin(phi), np.zeros_like(phi)), axis=-1)
mirror_field = lambda points: harmonic_cartesian(points, vector_m)
mirror_e, mirror_h = transform_maxwell(mirror_field, mirror_points, MIRROR_Y)
opposite_e, opposite_h = harmonic_cartesian(mirror_points, -vector_m)
check("physical mirror includes the axial Hz sign and maps m to minus m",
      max(np.max(abs(mirror_e+opposite_e)), np.max(abs(mirror_h+opposite_h))), 5e-14)
twice_e, twice_h = transform_maxwell(
    lambda points: transform_maxwell(mirror_field, points, MIRROR_Y), mirror_points, MIRROR_Y)
mirror_original_e, mirror_original_h = mirror_field(mirror_points)
check("physical reflection squared is identity on both Maxwell vectors",
      max(np.max(abs(twice_e-mirror_original_e)), np.max(abs(twice_h-mirror_original_h))), 5e-14)
group_e, group_h = transform_maxwell(mirror_field, mirror_points,
                                    MIRROR_Y @ rotation_q @ MIRROR_Y)
inverse_e, inverse_h = transform_maxwell(mirror_field, mirror_points, rotation_z(-rotation_alpha))
check("reflection conjugates a physical rotation to its inverse",
      max(np.max(abs(group_e-inverse_e)), np.max(abs(group_h-inverse_h))), 5e-14)
mirror_coefficients = [np.where(vector_orders == signed, 1+0j, 0j)
                       for signed in (vector_m, -vector_m)]
mirror_powers = [radial_power_spectral(c, vector_orders, K0, R) for c in mirror_coefficients]
mirror_fluxes = [angular_flux_spectral(c, vector_orders, K0, R) for c in mirror_coefficients]
mirror_er = mirror_e[:, 0]*np.cos(phi)+mirror_e[:, 1]*np.sin(phi)
mirror_ep = -mirror_e[:, 0]*np.sin(phi)+mirror_e[:, 1]*np.cos(phi)
mirror_power_direct, mirror_angular_direct = flux_integrals(
    np.array([vector_r]), mirror_h[None, :, 2], mirror_er[None, :], mirror_ep[None, :])
check("reflected vector Poynting flux agrees with the opposite-order spectrum",
      mirror_power_direct[0]/mirror_powers[1]-1, 5e-14)
check("reflected vector Maxwell stress reverses total axial angular flux",
      (mirror_angular_direct[0]-mirror_fluxes[1])/mirror_powers[1], 5e-14)
check("opposite angular orders have equal vacuum outward power",
      mirror_powers[0]/mirror_powers[1]-1, 1e-14)
check("opposite angular orders have opposite axial angular momentum flux",
      (mirror_fluxes[0]+mirror_fluxes[1])/mirror_powers[0], 1e-14)
fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.5))
axes[0].plot(phi, mirror_h[:, 2].real, color=ORANGE, lw=2.5, label="Physical mirror of +m")
axes[0].plot(phi, -opposite_h[:, 2].real, color=INK, ls="--", label="Independent −m, amplitude −1")
axes[0].set(xlabel=r"Angle $\phi$", ylabel=r"$\operatorname{Re} h_z$", title="The axial-vector minus sign")
axes[0].legend(fontsize=8)
axes[1].quiver(mirror_points[sample, 0], mirror_points[sample, 1],
               mirror_e[sample, 0].real, mirror_e[sample, 1].real, color=ORANGE,
               angles="xy", scale_units="xy", scale=2.5, width=.006)
axes[1].axhline(0, color=INK, ls="--", alpha=.4)
axes[1].set(aspect="equal", xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), xlabel=r"$x/\lambda_0$",
            ylabel=r"$y/\lambda_0$", title="Mirrored electric vector field")
positions = np.arange(2)
axes[2].bar(positions-.18, np.array(mirror_powers)/mirror_powers[0], width=.36,
            color=BLUE, label=r"$P/P_{+m}$")
axes[2].bar(positions+.18, K0*np.array(mirror_fluxes)/np.array(mirror_powers), width=.36,
            color=GREEN, label=r"$k_0F_J/P$")
axes[2].set(xticks=positions, xticklabels=[f"m = +{vector_m}", f"m = −{vector_m}"],
            title="Equal power; opposite angular flux")
axes[2].axhline(0, color=INK, lw=.7)
axes[2].legend(fontsize=9)
save_figure(fig, "physical_reflection", "A physical mirror maps the complete +m Maxwell field to minus the independent -m field; powers agree and total angular momentum fluxes reverse.")

# %% [markdown]
# ### Angular winding is not a topological band invariant
#
# For a nonzero pure scalar harmonic, traversing a spatial circle changes the phase by
# $2\pi m$; its winding number is $m$. For a superposition, zeros and interference can make
# that spatial winding a different question from identifying an angular representation.
# A Berry phase instead describes parallel transport of a family of states through a specified
# parameter space; a Zak phase is a Berry phase along a one-dimensional Brillouin zone.
# Topological band invariants require an appropriate family of bands and its parameter space.
# None is determined merely by the index on a Hankel function. Our angular labels, winding
# pictures, and evanescent fields do not establish protected transport or a topological edge state.

# %% [markdown]
# ## 4. What angular momentum is actually carried outward?
#
# An eigenvalue becomes a physical statement when we identify an observable. The normalized
# time-averaged radial Poynting flux is
#
# $$s_r=\frac12\operatorname{Re}(e_\phi h_z^*),\qquad
# P(r)=r\int_0^{2\pi}s_r\,d\phi.$$
#
# Physical power per unit axial length is $Z_0H_*^2\lambda_0 P$.
# The off-diagonal Maxwell stress in vacuum is
# $T_{\phi r}/(\mu_0H_*^2)=\tfrac12\operatorname{Re}(e_\phi e_r^*)$ for these fields.
# Outward field momentum flux is minus the Maxwell stress. Its moment about the axis gives
#
# $$F_J(r)=-\frac{r^2}{2}\int_0^{2\pi}\operatorname{Re}(e_r e_\phi^*)\,d\phi.$$
#
# Physical outward axial angular-momentum flux per unit axial length is
# $\mu_0H_*^2\lambda_0^2 F_J$. It is the angular momentum carried away; a source's steady
# recoil torque has the opposite sign.
#
# For a normalized outgoing harmonic $u_m(R)=1$, the exact Bessel Wronskian gives
#
# $$\mathcal J_m=r\operatorname{Im}(u_m^*u_m')
# =\frac{2}{\pi|H_{|m|}^{(1)}(k_0R)|^2}>0.$$
#
# Orthogonality removes cross terms from full-circle integrals. For boundary coefficients $a_m$,
#
# $$P=\frac{\pi}{k_0}\sum_m|a_m|^2\mathcal J_m,\qquad
# F_J=\frac{\pi}{k_0^2}\sum_m m|a_m|^2\mathcal J_m.$$
#
# A single signed order therefore satisfies
#
# $$\frac{\omega F_{J,\rm physical}}{P_{\rm physical}}=m.$$
#
# For a superposition, the same ratio is the **power-weighted** mean angular index. In
# particular, equal $+m$ and $-m$ contributions carry positive radial power but zero net axial
# angular momentum. We check these statements by integrating the reconstructed vector fields,
# independently of the spectral Wronskian formulas.

# %%
flux_radii = np.array([1.0, 1.2, 1.6, 2.2, 3.0])
flux_phi = uniform_angles(768)
flux_rows = []
negative = helical[::-1].copy()
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6))
for name, coeff, expected, color, style in (
    ("Positive helical order", helical, m_demo, BLUE, "-"),
    ("Negative helical order", negative, -m_demo, ORANGE, "--"),
    ("Standing superposition", standing, 0, GREEN, ":"),
):
    hh, ee_r, ee_p = exterior_fields(flux_radii, flux_phi, coeff, orders_demo, K0, R)
    pp, jj = flux_integrals(flux_radii, hh, ee_r, ee_p)
    p_spec = radial_power_spectral(coeff, orders_demo, K0, R)
    j_spec = angular_flux_spectral(coeff, orders_demo, K0, R)
    check(f"{name}: radial power matches spectral reference", pp/p_spec-1, 2e-12)
    check(f"{name}: stress gives the signed angular index", K0*jj/pp-expected, 2e-12)
    flux_rows.append({"name": name, "orders": orders_demo.tolist(),
                      "power_spectral": p_spec, "angular_flux_spectral": j_spec,
                      "power_direct": pp.tolist(), "angular_flux_direct": jj.tolist(),
                      "omega_angular_flux_over_power": (K0*jj/pp).tolist()})
    axes[0].plot(flux_radii, pp/p_spec, marker="o", color=color, ls=style, label=name)
    axes[1].plot(flux_radii, K0*jj/pp, marker="o", color=color, ls=style, label=name)
axes[0].set(xlabel=r"Radius $r/\lambda_0$", ylabel="Power / exact power",
            ylim=(.98,1.02), title="All three carry the same power")
axes[1].set(xlabel=r"Radius $r/\lambda_0$",
            ylabel=r"$\omega F_{J,\mathrm{physical}}/P_{\mathrm{physical}}$",
            ylim=(-3.7,3.7), title="Their angular momenta differ")
axes[1].legend(fontsize=9)
save_figure(fig, "angular_flux", "Direct Poynting and Maxwell-stress integrals distinguish positive, negative, and zero total angular-momentum flux at equal power.")

# %% [markdown]
# ## 5. Angular channels for an arbitrary boundary field
#
# With inner product
# $\langle f,g\rangle=(2\pi)^{-1}\int_0^{2\pi}f^*g\,d\phi$,
# the harmonics are orthonormal. Any sufficiently regular periodic boundary field has
#
# $$f(\phi)=\sum_{m=-\infty}^{\infty}a_m e^{im\phi},\qquad
# a_m=\frac1{2\pi}\int_0^{2\pi}f(\phi)e^{-im\phi}\,d\phi.$$
#
# Parseval's identity is
# $(2\pi)^{-1}\int|f|^2d\phi=\sum|a_m|^2$.
# A rotation preserves this norm and multiplies $a_m$ by $e^{-im\alpha}$.
#
# In the exterior vacuum, the outgoing solution is
#
# $$h_z(r,\phi)=\sum_m a_m T_m(r,R)e^{im\phi},\qquad
# T_m(r,R)=\frac{H_{|m|}^{(1)}(k_0r)}{H_{|m|}^{(1)}(k_0R)}.$$
#
# Rotations and this propagation operator commute: each $m$ remains its own channel. Its
# tangential wave number is $m/r$. Higher angular orders describe finer angular variations and
# can be strongly attenuated near the boundary. At every finite order the outgoing vacuum
# channel still has positive Wronskian current; there is no exact high-order cutoff.
#
# Radial propagation does not preserve the ordinary angular amplitude norm. That is not
# absorption. Lossless energy conservation concerns the radius-weighted Maxwell flux, which
# includes radial derivatives and remains constant.
#
# ### A controlled two-feature field
#
# We prescribe two smooth periodic peaks:
#
# $$f(\phi)=\exp\!\left[\frac{\cos(\phi-\theta)-1}{\sigma^2}\right]
#          +\exp\!\left[\frac{\cos(\phi+\theta)-1}{\sigma^2}\right].$$
#
# Their coefficients are independently available:
# $a_m=2e^{-c}I_{|m|}(c)\cos(m\theta)$, where $c=1/\sigma^2$ and $I_m$ is the modified Bessel
# function. We use this formula to test sampled Fourier projection, rather than defining the
# reference by the same FFT. The chosen peaks have the same phase. Other coherence or phase
# assumptions would describe a different boundary field.
#
# The normalization is fixed once at the boundary. We do not rescale each observation radius
# to make weak transmitted features look equally bright.

# %%
sigma, theta, cutoff, angular_samples = 0.06, 0.13, 128, 1024
orders = angular_orders(cutoff)


def two_features(angle):
    return (np.exp((np.cos(angle-theta)-1)/sigma**2)
            + np.exp((np.cos(angle+theta)-1)/sigma**2))


def exact_boundary_coefficients(mode_orders):
    return np.asarray(2*ive(np.abs(mode_orders), 1/sigma**2)*np.cos(mode_orders*theta),
                      dtype=np.complex128)


sample_phi = uniform_angles(angular_samples)
sample_boundary = two_features(sample_phi)
coeff = project_uniform(sample_boundary, cutoff)
analytic_coeff = exact_boundary_coefficients(orders)
probe_phi = 2*np.pi*(np.arange(3072)+0.37)/3072
probe_reference = two_features(probe_phi)
reconstructed_boundary = reconstruct(coeff, orders, probe_phi)
check("sampled two-feature coefficients match modified-Bessel reference",
      coeff-analytic_coeff, 2e-14)
check("two-feature boundary reconstructed on an independent angular grid",
      reconstructed_boundary-probe_reference, 2e-12)
check("two-feature Parseval identity at the retained cutoff",
      np.mean(abs(sample_boundary)**2)-np.sum(abs(coeff)**2), 2e-13)
rotation_angle = .43
rotated_coeff = project_uniform(two_features(sample_phi-rotation_angle), cutoff)
check("rotation covariance for the localized two-feature field",
      rotated_coeff-rotate_coefficients(coeff, orders, rotation_angle), 3e-14)
pair_power = radial_power_spectral(coeff, orders, K0, R)
pair_angular_flux = angular_flux_spectral(coeff, orders, K0, R)
check("symmetric two-feature field has zero net angular-momentum flux",
      K0*pair_angular_flux/pair_power, 2e-13)
print(f"Boundary chord separation / lambda0 = {2*R*np.sin(theta):.8f}")
print(f"Fixed-normalization outward power = {pair_power:.10g}")

near_phi = np.linspace(-0.5, 0.5, 1001)
transfer_radii = np.array([1.04, 1.10, 1.30, 2.00])
transfer, _ = propagate_modes(transfer_radii, np.ones(len(orders)), orders, K0, R)
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
axes[0].plot(near_phi, two_features(near_phi), lw=2.4)
axes[0].set(xlabel=r"Angle $\phi$ (rad)", ylabel=r"Prescribed $H_z/H_*$",
            title="Two narrow boundary features")
axes[1].semilogy(orders, abs(analytic_coeff), color=PURPLE, lw=1.6)
axes[1].set(xlabel="Angular order m", ylabel=r"$|a_m|$",
            xlim=(-100,100), ylim=(1e-12,.1), title="Fine structure spans many orders")
for rr, transfer_row, color in zip(transfer_radii, transfer, (BLUE, ORANGE, GREEN, PURPLE)):
    axes[2].semilogy(orders, abs(transfer_row), lw=1.8, color=color, label=f"r = {rr:g}")
axes[2].set(xlabel="Angular order m", ylabel=r"Amplitude transfer $|T_m|$",
            xlim=(-60,60), ylim=(1e-12,1.2), title="Vacuum attenuates high orders")
axes[2].legend(fontsize=8.5)
save_figure(fig, "boundary_and_channels", "The prescribed two-feature boundary field, its signed Fourier spectrum, and absolute vacuum transfer magnitudes.")

# %% [markdown]
# ## 6. Follow the complex field outward
#
# The first panel below shows field magnitude on the same angular scale and with the same
# amplitude reference at every radius. The second shows squared magnitude at selected radii.
# These are field observables, not a detector model: for a multimode near field, $|h_z|^2$ is
# not generally the radial Poynting flux.
#
# The two features become less distinct in this particular coherent boundary experiment.
# That does not by itself define an imaging resolution or prove that information has vanished.
# An inverse reconstruction would also require measurement access, noise, and conditioning.

# %%
profile_radii = np.array([1., 1.04, 1.10, 1.20, 1.50, 3.0])
profile_phi = np.linspace(-0.55, 0.55, 1501)
profile_hz, profile_er, profile_ep = exterior_fields(profile_radii, profile_phi, coeff, orders, K0, R)
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6))
for index, color in zip(range(4), (INK, BLUE, ORANGE, GREEN)):
    axes[0].plot(profile_phi, abs(profile_hz[index]), color=color, lw=2.1,
                 label=f"r = {profile_radii[index]:g}")
for index, color in zip((0, 3, 4, 5), (INK, GREEN, PURPLE, ORANGE)):
    axes[1].plot(profile_phi, abs(profile_hz[index])**2, color=color, lw=2.1,
                 label=f"r = {profile_radii[index]:g}")
axes[0].set(xlabel=r"Angle $\phi$ (rad)", ylabel=r"Field magnitude $|H_z|/H_*$",
            title="Fixed amplitude reference")
axes[1].set(xlabel=r"Angle $\phi$ (rad)", ylabel=r"Squared magnitude $|H_z/H_*|^2$",
            title="A coherent field propagation example")
for ax in axes:
    ax.legend(fontsize=9)
save_figure(fig, "propagated_profiles", "Field magnitude and squared magnitude at increasing radii use a single fixed boundary normalization.")

# %% [markdown]
# The maps retain the interior as an excluded region. The left map is a real-field snapshot
# at phase zero; the center map uses a logarithmic magnitude scale. The right map is the local
# radial Poynting flux with a signed scale. Interference can produce locally inward flow even
# though the integral over any complete circle is positive and independent of radius.
# A small total-power error alone will not certify all the near-field structure.

# %%
map_edges_r = np.linspace(R, 3.0, 181)
map_edges_phi = np.linspace(0, 2*np.pi, 513)
map_r = (map_edges_r[:-1]+map_edges_r[1:])/2
map_phi = (map_edges_phi[:-1]+map_edges_phi[1:])/2
map_hz, map_er, map_ep = exterior_fields(map_r, map_phi, coeff, orders, K0, R)
map_sr = .5*np.real(map_ep*map_hz.conj())
xe = map_edges_r[:, None]*np.cos(map_edges_phi)[None, :]
ye = map_edges_r[:, None]*np.sin(map_edges_phi)[None, :]
field_limit = float(np.max(abs(map_hz.real)))
flux_limit = float(np.max(abs(map_sr)))
fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
images = [
    axes[0].pcolormesh(xe, ye, map_hz.real, cmap="RdBu_r",
                      vmin=-field_limit, vmax=field_limit, rasterized=True),
    axes[1].pcolormesh(xe, ye, abs(map_hz), cmap="magma",
                      norm=LogNorm(vmin=1e-4, vmax=1), rasterized=True),
    axes[2].pcolormesh(xe, ye, map_sr, cmap="RdBu_r",
                      norm=SymLogNorm(linthresh=flux_limit*1e-3,
                                      vmin=-flux_limit, vmax=flux_limit), rasterized=True),
]
labels = [r"$\operatorname{Re}(H_z/H_*)$", r"$|H_z|/H_*$", r"Radial power density $s_r$"]
titles = ["Real field at one phase", "Magnitude across the exterior", "Signed radial energy flow"]
for ax, im, label, title in zip(axes, images, labels, titles):
    ax.add_patch(Circle((0,0), R, fc="#e2e4e5", ec=INK, lw=1.1, zorder=4))
    ax.text(0,0,"Interior\nnot modeled", ha="center", va="center", fontsize=9, zorder=5)
    ax.scatter(R*np.cos([-theta,theta]), R*np.sin([-theta,theta]),
               s=18, color=ORANGE, edgecolor="white", linewidth=.5, zorder=6)
    ax.set(aspect="equal", xlim=(-3,3), ylim=(-3,3), xlabel=r"$x/\lambda_0$",
           ylabel=r"$y/\lambda_0$", title=title)
    ax.grid(False)
    bar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=.04, fraction=.055, label=label)
    if ax is axes[2]:
        bar.set_ticks([-.1, -.01, 0, .01, .1])
        bar.set_ticklabels(["−0.1", "−0.01", "0", "0.01", "0.1"])
save_figure(fig, "exterior_maps", "Calculated real field, logarithmic magnitude, and signed radial Poynting flux around an excluded inner circle.")

power_radii = np.array([1.0, 1.04, 1.10, 1.30, 2.00, 3.00])
power_h, power_er, power_ep = exterior_fields(power_radii, uniform_angles(1024), coeff, orders, K0, R)
pair_power_direct, pair_angular_direct = flux_integrals(power_radii, power_h, power_er, power_ep)
check("two-feature radial power is conserved across six circles",
      pair_power_direct/pair_power-1, 4e-12)
check("two-feature stress integral matches its zero-net-angular-momentum symmetry",
      K0*pair_angular_direct/pair_power, 4e-12)

# %% [markdown]
# ## 7. Check angular sampling and harmonic truncation separately
#
# The sample count $N$ controls the projection integral; the cutoff $M$ controls how many
# angular modes we retain. The condition $N\geq2M+1$ only makes the retained Fourier bins
# distinct. It does not eliminate aliasing from the infinite spectrum of a narrow smooth peak.
#
# We first hold $M=32$ fixed and vary $N$, comparing with the independent modified-Bessel
# coefficients. We then hold a fine sampling grid fixed and vary $M$, evaluating boundary
# error on an offset grid. Two rotated placements of the same profile check that a fortunate
# alignment with the sampling points is not hiding an error.
#
# The final panel compares convergence of boundary shape and total power. High-order channels
# can matter for a sharp boundary feature while contributing almost no radiated power.
# Therefore a converged power total is not a certificate for a converged boundary field.

# %%
sampling_rows, cutoff_rows = [], []
placements = (0.0, 0.317)
sample_counts = (65, 81, 97, 129, 193, 257)
mode_cutoffs = (8, 16, 24, 32, 48, 64, 80, 96, 112, 128)
for placement in placements:
    held_modes = angular_orders(32)
    exact_held = exact_boundary_coefficients(held_modes)*np.exp(-1j*held_modes*placement)
    for count in sample_counts:
        recovered = project_uniform(two_features(uniform_angles(count)-placement), 32)
        sampling_rows.append({"placement": placement, "samples": count,
                              "max_coefficient_error": float(np.max(abs(recovered-exact_held)))})
    for maximum in mode_cutoffs:
        mm = angular_orders(maximum)
        aa = project_uniform(two_features(uniform_angles(2048)-placement), maximum)
        boundary_error = float(np.max(abs(reconstruct(aa, mm, probe_phi)
                                         -two_features(probe_phi-placement))))
        pp = radial_power_spectral(aa, mm, K0, R)
        cutoff_rows.append({"placement": placement, "cutoff": maximum,
                            "max_boundary_error": boundary_error,
                            "relative_power_error": abs(pp/pair_power-1)})
for placement in placements:
    sample_final = [row for row in sampling_rows if row["placement"] == placement][-1]
    cutoff_final = [row for row in cutoff_rows if row["placement"] == placement][-1]
    check(f"sampling convergence at placement {placement:g}",
          sample_final["max_coefficient_error"], 3e-14)
    check(f"cutoff convergence at placement {placement:g}",
          cutoff_final["max_boundary_error"], 2e-12)

eps = np.finfo(float).eps
fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.7))
for placement, color, marker in zip(placements, (BLUE, ORANGE), ("o", "s")):
    rows = [row for row in sampling_rows if row["placement"] == placement]
    axes[0].semilogy([row["samples"] for row in rows],
                     np.maximum([row["max_coefficient_error"] for row in rows], eps),
                     color=color, marker=marker, label=f"Placement {placement:g} rad")
    rows = [row for row in cutoff_rows if row["placement"] == placement]
    axes[1].semilogy([row["cutoff"] for row in rows],
                     np.maximum([row["max_boundary_error"] for row in rows], eps),
                     color=color, marker=marker, label=f"Placement {placement:g} rad")
rows = [row for row in cutoff_rows if row["placement"] == 0]
axes[2].semilogy(mode_cutoffs, np.maximum([row["max_boundary_error"] for row in rows], eps),
                 color=PURPLE, marker="o", label="Boundary field, absolute error")
axes[2].semilogy(mode_cutoffs, np.maximum([row["relative_power_error"] for row in rows], eps),
                 color=GREEN, marker="s", label="Total power, relative error")
axes[0].set(xlabel="Angular samples N, with M = 32", ylabel="Maximum coefficient error",
            title="Resolve the projection integral")
axes[1].set(xlabel="Angular cutoff M, with N = 2048", ylabel="Maximum boundary-field error",
            title="Resolve the boundary shape")
axes[2].set(xlabel="Angular cutoff M", ylabel="Error in the stated observable",
            title="Power converges much earlier")
for ax in axes:
    ax.legend(fontsize=8)
    ax.axhline(eps, color=INK, lw=.8, ls=":")
fig.supxlabel("Values below floating-point epsilon are displayed at epsilon; raw values are saved.", fontsize=9)
save_figure(fig, "sampling_and_cutoff", "Independent sampling and cutoff refinements at two angular placements show that total power converges before fine boundary detail.")

# %% [markdown]
# ## 8. Compare with an independently evaluated exact field
#
# A Fourier round trip can pass even when propagation is wrong. We therefore use a separate
# reference: the two-dimensional outgoing scalar Green function of a line source located strictly
# inside the excluded circle,
#
# $$h_{\rm direct}(r,\phi)=H_0^{(1)}(k_0d),\qquad
# d=\sqrt{r^2+\rho_s^2-2r\rho_s\cos(\phi-\phi_s)},\quad \rho_s<R.$$
#
# A constant source prefactor is immaterial to this comparison. We sample its boundary trace,
# project it, and propagate those coefficients. The reference field and its electric components
# are evaluated directly from distance and the analytic derivative $H_0'=-H_1$.
# This compares two different calculations, including complex phase and vector-field signs.
# Graf's addition theorem explains why they should agree.
#
# Each reported component error is the maximum absolute discrepancy divided by the maximum
# reference magnitude over the tested points. This is a norm-relative error, so a field zero
# does not cause a pointwise relative-error singularity.
#
# Two source offsets and several observation circles probe different angular bandwidths.
# The source singularities lie outside the evaluated region. The accompanying tests also
# verify active Cartesian-vector rotations and independent Fourier quadrature.

# %%
green_rows = []
green_radii = np.array([1., 1.25, 2., 3.])
green_phi = uniform_angles(513)+0.023
green_cutoffs = (12, 24, 40, 64, 96)
for source_radius in (.45, .72):
    source_angle = .37
    delta = green_phi[None, :]-source_angle
    rr = green_radii[:, None]
    distance = np.sqrt(rr**2+source_radius**2-2*rr*source_radius*np.cos(delta))
    direct_h = hankel1(0, K0*distance)
    h1 = hankel1(1, K0*distance)
    direct_er = -1j*source_radius*np.sin(delta)*h1/distance
    direct_ep = 1j*(rr-source_radius*np.cos(delta))*h1/distance
    trace_angles = uniform_angles(1024)
    boundary_distance = np.sqrt(R**2+source_radius**2
                                -2*R*source_radius*np.cos(trace_angles-source_angle))
    boundary_trace = hankel1(0, K0*boundary_distance)
    for maximum in green_cutoffs:
        mm = angular_orders(maximum)
        aa = project_uniform(boundary_trace, maximum)
        reconstructed = exterior_fields(green_radii, green_phi, aa, mm, K0, R)
        errors = {name: float(np.max(abs(value-reference))/np.max(abs(reference)))
                  for name, value, reference in
                  zip(("Hz","Er","Ephi"), reconstructed, (direct_h,direct_er,direct_ep))}
        green_rows.append({"source_radius": source_radius, "cutoff": maximum, **errors})
    for name, error in errors.items():
        check(f"direct Green-function {name}, source radius {source_radius:g}", error, 3e-11)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
for source_radius, color, marker in ((.45, BLUE, "o"), (.72, ORANGE, "s")):
    rows = [row for row in green_rows if row["source_radius"] == source_radius]
    axes[0].semilogy(green_cutoffs, [row["Hz"] for row in rows], color=color, marker=marker,
                     label=rf"$\rho_s={source_radius:g}$")
    axes[1].semilogy(green_cutoffs, [max(row["Er"],row["Ephi"]) for row in rows],
                     color=color, marker=marker, label=rf"$\rho_s={source_radius:g}$")
axes[0].set(xlabel="Angular cutoff M", ylabel="Maximum relative complex-field error",
            title="Independent magnetic-field reference")
axes[1].set(xlabel="Angular cutoff M", ylabel="Maximum relative electric-field error",
            title="The reconstructed vector field agrees")
for ax in axes:
    ax.legend(fontsize=9)
save_figure(fig, "green_function_control", "Two off-center line-source references test complex magnetic and electric fields independently of the angular propagator.")

# %% [markdown]
# ## 9. What changes when we add a hyperlens?
#
# The integer $m$ is the rotational symmetry label. A rotationally symmetric device can change
# the radial transfer of an angular channel while preserving that label. Since $k_\phi=m/r$,
# the same angular feature spans a larger physical distance at a larger radius. A useful
# hyperlens must transfer the relevant complex channel amplitudes through its shell with
# enough fidelity for a specified measurement.
#
# There is a subtle distinction to keep before introducing anisotropy. For a nonmagnetic
# tensor aligned with the radial and tangential directions, with constant cylindrical
# components $\varepsilon_r,\varepsilon_\phi$, the $h_z$ radial equation becomes
#
# $$u_m''+\frac1r u_m'
# +\left[k_0^2\varepsilon_\phi
# -\frac{m^2\varepsilon_\phi/\varepsilon_r}{r^2}\right]u_m=0.$$
#
# The radial Bessel order satisfies $\nu^2=m^2\varepsilon_\phi/\varepsilon_r$.
# It can be imaginary in a hyperbolic medium while $m$ remains an integer. Thus a radial
# special-function order and an angular-momentum label coincide in ordinary isotropic
# vacuum, but need not coincide in an anisotropic shell.
# This statement concerns a cylindrically aligned tensor: a fixed Cartesian anisotropy
# generally has different rotational symmetry. Notebook 03 will derive and test the radial
# material problem before we compare it with explicit concentric layers.
#
# **Established here:** the rotation convention and its integer labels; scalar and vector
# transformations; total angular-momentum flux measured from Maxwell stress; independently
# validated angular reconstruction and vacuum propagation; and separate convergence of
# boundary shape, sampling, and power.
#
# **Still to establish:** source coupling to a layered device, effective-medium accuracy,
# losses and energy budgets in material shells, and source-to-detector imaging performance.
# A weak high-order channel is not identically absent, and a prescribed two-feature field
# alone is not a resolution test.
#
# ### Reading and references
#
# - Z. Jacob, L. V. Alekseyev, and E. Narimanov, *Optical Hyperlens: Far-field imaging beyond
#   the diffraction limit*, Optics Express **14**, 8247–8256 (2006),
#   [Sections 2–3](https://arxiv.org/html/physics/0607277v1).
#   The angular-channel interpretation motivates the later device calculation.
# - Y. Kosmann-Schwarzbach, *Groups and Symmetries: From Finite Groups to Lie Groups*,
#   Springer. The SO(2) argument used here is derived above; no book file is needed to run it.
# - W. Hergert and R. M. Geilhufe, *Group Theory in Solid State Physics and Photonics:
#   Problem Solving with Mathematica*, Wiley-VCH (2018), Chapters 2, 8, and 10.
#   The connection from field transformations to Maxwell symmetry motivates the vector and
#   reflection discussion; the transformation signs are derived and independently tested here.
# - K. Y. Bliokh, F. J. Rodríguez-Fortuño, F. Nori, and A. V. Zayats,
#   *Spin–orbit interactions of light*, Nature Photonics **9**, 796–808 (2015),
#   [open manuscript](https://arxiv.org/abs/1505.02864).
#   The full vector nature of optical angular momentum matters beyond scalar phase winding.
# - NIST Digital Library of Mathematical Functions,
#   [Section 10.23, addition theorems](https://dlmf.nist.gov/10.23).
#   Graf's theorem connects the displaced Green function to cylindrical harmonics.
#
# The animation is an imposed geometric rotation; the field maps are calculated monochromatic
# Maxwell fields. All numerical values below are saved with their conventions and source hashes.

# %%
summary = {
    "schema": "hyperlens-nb02-v2",
    "conventions": {"time": "exp(-i omega t)", "lambda0": 1.0, "k0": K0,
                    "R": R, "active_rotation": "U(alpha)f(phi)=f(phi-alpha)",
                    "magnetic_field_unit": "H_star", "electric_field_unit": "Z0 H_star",
                    "power_per_axial_length_unit": "Z0 H_star^2 lambda0",
                    "angular_flux_per_axial_length_unit": "mu0 H_star^2 lambda0^2"},
    "checks": checks,
    "physical_symmetry": {"rotation_angle": rotation_alpha,
                          "mirror": "(x,y,z)->(x,-y,z); Hz'(r,phi)=-Hz(r,-phi)",
                          "opposite_orders": [vector_m, -vector_m],
                          "powers": mirror_powers, "angular_fluxes": mirror_fluxes,
                          "reflected_power_direct": float(mirror_power_direct[0]),
                          "reflected_angular_flux_direct": float(mirror_angular_direct[0])},
    "single_and_standing_flux": flux_rows,
    "flux_radii": flux_radii.tolist(),
    "two_features": {"sigma": sigma, "theta": theta, "cutoff": cutoff,
                     "angular_samples": angular_samples,
                     "chord_separation": float(2*R*np.sin(theta)),
                     "power_spectral": pair_power,
                     "angular_flux_spectral": pair_angular_flux,
                     "power_radii": power_radii.tolist(),
                     "power_direct": pair_power_direct.tolist(),
                     "angular_flux_direct": pair_angular_direct.tolist(),
                     "max_power_relative_error": float(np.max(abs(pair_power_direct/pair_power-1))),
                     "profile_radii": profile_radii.tolist(),
                     "profile_peak_amplitudes": np.max(abs(profile_hz), axis=1).tolist()},
    "sampling_refinement": sampling_rows,
    "cutoff_refinement": cutoff_rows,
    "green_function_reference": green_rows,
    "animation": animation_record,
    "figures": figure_paths,
    "versions": {"python": platform.python_version(), "numpy": np.__version__,
                 "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
    "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (ROOT/"angular.py", ROOT/"evanescent.py", ROOT/"symmetry.py",
                                   ROOT/"_build"/"nb02.py", ROOT/"_build"/"rotation_animation.py")},
}
(RESULTS/"nb02_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
np.savez_compressed(RESULTS/"nb02_fields.npz", orders=orders, boundary_coefficients=coeff,
                    analytic_coefficients=analytic_coeff, sample_phi=sample_phi,
                    boundary=sample_boundary, transfer_radii=transfer_radii, transfer=transfer,
                    profile_phi=profile_phi, profile_radii=profile_radii,
                    profile_hz=profile_hz, profile_er=profile_er, profile_ephi=profile_ep,
                    map_r=map_r, map_phi=map_phi, map_hz=map_hz,
                    map_er=map_er, map_ephi=map_ep, map_radial_flux=map_sr)
display(Markdown(f"**Execution record:** {len(checks)} checks passed. "
                 f"Saved {len(figure_paths)//2} static figures, one rotation animation, "
                 "complex field arrays, and a machine-readable summary. "
                 "The accompanying independent tests cover Fourier quadrature, vector rotations, "
                 "Green-function fields, and energy and angular-momentum flux."))
