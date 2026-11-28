# %% [markdown]
# # Rotated wave plates: geometric phase and conversion efficiency
#
# A wave plate can change the phase of a beam by changing its polarization. Rotating the plate
# introduces another possibility: the phase of the polarization-converted component changes with
# the plate's orientation. This notebook derives that effect from the electric field, connects it
# to the geometry of a polarization loop, and separates **phase control** from **efficient
# conversion**.
#
# The starting point is an ideal lossless retarder. Its two orthogonal linear eigenpolarizations
# accumulate different phases while both remain transmitted. This differs from the projectors
# in notebook 01, which discarded one polarization component at each step. We keep the common
# propagation phase as well as the phase difference, so that no physically measurable phase is
# silently removed.
#
# By the end we will have three precise statements:
#
# - A circularly polarized input generally leaves in a superposition of the two circular states.
# - The converted component carries an orientation phase $2\sigma\theta$, while its power depends
#   on retardance. Complete conversion requires the half-wave condition in the ideal model.
# - The orientation factor can survive unequal complex eigenchannel transmissions. It follows
#   from rotation covariance and does not by itself guarantee high efficiency or establish the
#   full-wave response of a patterned device.
#
# **Prerequisites and scope.** Jones vectors, inner products, and complex exponentials suffice.
# The connection to the Poincaré sphere is derived explicitly. All arrays here are tiny; the
# next notebook compares these models with Maxwell calculations. Waves propagate along fixed
# $+z$, the transverse laboratory axes are $(x,y)$, and time dependence is $e^{-i\omega t}$.

# %%
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import json
import platform
from pathlib import Path
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd()))
import waveplates as wp

plt.rcParams.update({
    "figure.dpi": 110, "figure.figsize": (7, 4),
    "figure.constrained_layout.use": True,
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .22, "legend.frameon": False,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.prop_cycle": matplotlib.cycler(color=["#2369b4", "#d65d34", "#13856d", "#8b55a5"]),
})

checks = []


def check(name, error, tolerance=3e-12):
    error = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(error) and error <= tolerance)
    checks.append(dict(name=name, error=error, tolerance=tolerance, passed=passed))
    print(f"{'PASS' if passed else 'FAIL'}  {name}: error {error:.3e} <= {tolerance:.1e}")
    assert passed, name


def phase_difference(a, b):
    return np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))


def stokes(u):
    u = np.asarray(u, dtype=np.complex128)
    norm = np.linalg.norm(u)
    if norm == 0:
        raise ValueError("The zero field has no polarization.")
    x, y = u / norm
    return np.array([abs(x)**2 - abs(y)**2, 2 * np.real(np.conj(x) * y),
                     2 * np.imag(np.conj(x) * y)])


def q_matrix(theta):
    return wp.general_rotated_jones(theta, 1, -1)


H = np.array([1, 0], dtype=np.complex128)
print(f"Python {platform.python_version()}; NumPy {np.__version__}; Matplotlib {matplotlib.__version__}")
print("All phases are radians; Jones fields use complex128 and laboratory electric components.")

# %% [markdown]
# ## 1. Two eigenpolarizations, two phases
#
# Let the plate's first transverse principal axis be
# $\mathbf a=(\cos\theta,\sin\theta)^T$ and the second be
# $\mathbf b=(-\sin\theta,\cos\theta)^T$. The columns of
#
# $$R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\
# \sin\theta&\cos\theta\end{pmatrix}$$
#
# are these physical axes in laboratory coordinates. Decompose the incident field with
# $R^T$, multiply the principal components by their transmission phases, and rotate back:
#
# $$J(\theta)=R(\theta)
# \begin{pmatrix}e^{i\phi_a}&0\\0&e^{i\phi_b}\end{pmatrix}R(\theta)^T.$$
#
# This order is important: it is an active rotation of the *element*, with the laboratory
# coordinates and the incident beam held fixed. Define the common phase and retardance by
#
# $$\bar\phi=\frac{\phi_a+\phi_b}{2},\qquad \delta=\phi_a-\phi_b.$$
#
# Then
#
# $$J=e^{i\bar\phi}U,\qquad
# U=\cos(\delta/2)I+i\sin(\delta/2)Q_\theta,\qquad
# Q_\theta=\begin{pmatrix}\cos2\theta&\sin2\theta\\
# \sin2\theta&-\cos2\theta\end{pmatrix}.$$
#
# Since $Q_\theta^2=I$, $U=\exp(i\delta Q_\theta/2)$ is unitary with determinant one. The
# common factor $e^{i\bar\phi}$ has no effect on polarization, but it does affect interference
# with another arm. We will remove it only when we explicitly compare otherwise identical
# elements or compute a reduced polarization evolution.
#
# For a reflection-free homogeneous plate, a simple nondispersive model gives
# $\phi_a=k_0n_a d$, $\phi_b=k_0n_b d$, and
# $\delta=2\pi(n_a-n_b)d/\lambda_0$. Calling this an ideal retarder assumes interfaces,
# multiple reflections, and unequal attenuation do not change its eigenchannel transmissions.
# The next notebook tests those assumptions.

# %%
theta_demo = np.deg2rad(28)
retardance_demo, common_phase_demo = 0.83 * np.pi, 0.47
J = wp.ideal_jones(theta_demo, retardance_demo, common_phase_demo)
Q = q_matrix(theta_demo)
expanded = np.exp(1j * common_phase_demo) * (
    np.cos(retardance_demo / 2) * np.eye(2) + 1j * np.sin(retardance_demo / 2) * Q)
check("Jones decomposition", J - expanded)
check("ideal retarder conserves field norm", J.conj().T @ J - np.eye(2))
check("reduced matrix belongs to SU(2)", np.linalg.det(J * np.exp(-1j * common_phase_demo)) - 1)
check("physical axes repeat after pi", wp.ideal_jones(theta_demo + np.pi, retardance_demo) - wp.ideal_jones(theta_demo, retardance_demo))

fig, ax = plt.subplots(figsize=(5, 4.5))
ax.axhline(0, color="#777777", lw=1)
ax.axvline(0, color="#777777", lw=1)
for direction, color, label in [(wp.rotation(theta_demo)[:, 0], "#2369b4", "axis a"),
                                 (wp.rotation(theta_demo)[:, 1], "#d65d34", "axis b")]:
    ax.annotate("", xy=direction, xytext=-direction,
                arrowprops=dict(arrowstyle="<->", color=color, lw=2.5))
    ax.text(*(1.1 * direction), label, color=color, ha="center")
arc_angles = np.linspace(0, theta_demo, 50)
ax.plot(.45 * np.cos(arc_angles), .45 * np.sin(arc_angles), color="#13856d")
ax.text(.57, .13, r"$\theta$", color="#13856d", fontsize=15)
ax.set(xlim=(-1.4, 1.4), ylim=(-1.3, 1.4), aspect="equal", xlabel="laboratory x",
       ylabel="laboratory y", title="Rotate the material axes; keep the beam basis fixed")
plt.show()

# %% [markdown]
# ## 2. Why a rotation produces twice the angle
#
# Use the circular states
#
# $$C_\sigma=\frac1{\sqrt2}\begin{pmatrix}1\\i\sigma\end{pmatrix},\qquad \sigma=\pm1.$$
#
# These labels avoid the viewing-convention ambiguity of “right” and “left” circular. They use
# the same convention as notebook 01. A real rotation acts as
# $R(\theta)C_\sigma=e^{-i\sigma\theta}C_\sigma$. Also,
# $Q_\theta C_\sigma=e^{2i\sigma\theta}C_{-\sigma}$. Substituting into the retarder gives
#
# $$\boxed{J(\theta)C_\sigma=e^{i\bar\phi}
# \left[\cos(\delta/2)C_\sigma
# +i\sin(\delta/2)e^{2i\sigma\theta}C_{-\sigma}\right].}$$
#
# The first term is the **same-circular channel** and the second is the **converted-circular
# channel**. Rotation contributes one phase when transforming the incoming circular state to
# the plate frame and another when transforming the opposite circular state back. Their
# combination gives twice the axis angle. The sign follows from the definitions of $R$,
# $C_\sigma$, and $\delta$ above; changing conventions can reverse the written sign.
#
# For unit incident power in this ideal model,
#
# $$P_{\rm same}=\cos^2(\delta/2),\qquad
# P_{\rm converted}=\sin^2(\delta/2).$$
#
# A half-wave plate has $\delta=\pi$ modulo $2\pi$, giving complete conversion. A quarter-wave
# plate has $\delta=\pm\pi/2$ modulo $2\pi$, giving equal powers for circular input. At
# $\delta=0$ modulo $2\pi$, the converted amplitude vanishes and its phase is undefined.
#
# For any nonzero converted amplitude, compare the same plate at two orientations:
#
# $$\frac{t_{\rm converted}(\theta)}{t_{\rm converted}(0)}=e^{2i\sigma\theta}.$$
#
# This ratio removes the common propagation phase and the retardance-dependent complex
# prefactor. It does not imply that the absolute transmission phase is independent of wavelength
# or thickness.

# %%
angles = np.linspace(0, np.pi, 201)
retardances = np.linspace(0, 2 * np.pi, 301)
channel_errors = []
for sigma in (-1, 1):
    for theta in (-0.38, 0.0, 0.61):
        for delta in (0.2, np.pi / 2, np.pi, 1.7 * np.pi):
            co, cross = wp.transmission_channels(wp.ideal_jones(theta, delta, 0.43), sigma)
            channel_errors.extend([co - np.exp(.43j) * np.cos(delta / 2),
                                   cross - np.exp(.43j) * 1j * np.sin(delta / 2) * np.exp(2j * sigma * theta)])
check("circular-channel formula for both signs", channel_errors)
check("rotation eigenvalue of C+", wp.rotation(theta_demo) @ wp.circular(1) - np.exp(-1j * theta_demo) * wp.circular(1))
check("half-wave conversion", abs(wp.transmission_channels(wp.ideal_jones(theta_demo, np.pi))[1])**2 - 1)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
axes[0].plot(retardances / np.pi, np.cos(retardances / 2)**2, label="same circular state")
axes[0].plot(retardances / np.pi, np.sin(retardances / 2)**2, label="converted circular state")
axes[0].axvline(1, color="#777777", ls=":")
axes[0].set(xlabel=r"Retardance $\delta/\pi$", ylabel="Fraction of incident power",
            title="Conversion efficiency depends on retardance")
axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=1)
for sigma in (1, -1):
    cross_values = np.array([wp.transmission_channels(wp.ideal_jones(t, 0.73 * np.pi), sigma)[1] for t in angles])
    relative_phase = np.unwrap(np.angle(cross_values / cross_values[0]))
    axes[1].plot(angles / np.pi, relative_phase / np.pi, label=rf"$\sigma={sigma:+d}$")
axes[1].set(xlabel=r"Axis orientation $\theta/\pi$", ylabel="Unwrapped relative phase / π",
            title="Orientation phase survives incomplete conversion")
axes[1].legend()
plt.show()

# %% [markdown]
# ## 3. What an interferometer actually sees
#
# For a half-wave plate, input and output circular polarizations are orthogonal. The endpoint
# overlap $\langle C_\sigma|C_{-\sigma}\rangle$ vanishes, so the open-path endpoint phase used
# in notebook 01 is **not defined for that pair**. The converted-channel phase above instead
# compares two amplitudes in a specified common output polarization. It can be measured using a
# reference beam with that output polarization, or by completing the polarization cycle with a
# second plate.
#
# Away from half-wave retardance, the output contains both channels. It does not have a single
# overall orientation phase: one component depends on $\theta$ and the other does not.
# Let the reference be the output of the same retarder at $\theta=0$, and scan an additional
# reference phase $\zeta$. With both polarization components collected, the interference term is
# governed by
#
# $$\langle E_{\rm ref}|E_{\rm sample}\rangle
# =\cos^2(\delta/2)+\sin^2(\delta/2)e^{2i\sigma\theta}.$$
#
# The fringe maximum is at the argument of this sum, which generally differs from
# $2\sigma\theta$. A circular analyzer passing only $C_{-\sigma}$ removes the same-circular
# term, recovering the converted-channel phase. The analyzer also reduces detected power.
# A reference phase and polarization convention are therefore part of the experiment, not an
# optional label applied afterward.

# %%
delta_compare, theta_compare, sigma_compare = np.pi / 2, np.pi / 4, 1
sample = wp.ideal_jones(theta_compare, delta_compare) @ wp.circular(sigma_compare)
reference = wp.ideal_jones(0, delta_compare) @ wp.circular(sigma_compare)
analyzer = np.outer(wp.circular(-sigma_compare), wp.circular(-sigma_compare).conj())
phase_scan = np.linspace(-np.pi, np.pi, 720, endpoint=False)
fringes = {}
fringe_phases = {}
for name, sample_field, reference_field in [
    ("Both channels collected", sample, reference),
    ("Converted channel selected", analyzer @ sample, analyzer @ reference),
]:
    intensity = np.sum(abs(sample_field[:, None] + reference_field[:, None]
                           * np.exp(1j * phase_scan))**2, axis=0)
    recovered_overlap = np.mean(intensity * np.exp(1j * phase_scan))
    check(f"fringe Fourier coefficient: {name}", recovered_overlap - np.vdot(reference_field, sample_field))
    fringes[name] = intensity / np.mean(intensity)
    fringe_phases[name] = float(np.angle(recovered_overlap))
check("unfiltered quarter-wave example", phase_difference(fringe_phases["Both channels collected"], np.pi / 4))
check("selected quarter-wave example", phase_difference(fringe_phases["Converted channel selected"], np.pi / 2))

fig, ax = plt.subplots(figsize=(8.5, 3.9))
for name, intensity in fringes.items():
    ax.plot(phase_scan / np.pi, intensity, label=name)
ax.set(xlabel=r"Reference phase $\zeta/\pi$", ylabel="Intensity / mean intensity",
       title="An output analyzer changes which phase is measured")
ax.legend(loc="upper left")
plt.show()
for name, phase in fringe_phases.items():
    print(f"{name}: recovered fringe phase {phase:.8f} rad ({phase / np.pi:.6f} π)")

# %% [markdown]
# ## 4. The same retarder as a rotation of the Poincaré sphere
#
# For Jones components normalized so that $|E_x|^2+|E_y|^2=1$, use the Stokes vector
# $\mathbf s=(|E_x|^2-|E_y|^2,\,2\operatorname{Re}(E_x^*E_y),\,2\operatorname{Im}(E_x^*E_y))$.
# For a nonunit-power field, divide these expressions by $|E_x|^2+|E_y|^2$ first; the zero field
# has no polarization state. Its axes match notebook 01: $H$, diagonal linear polarization, and $C_+$ lie along the positive
# coordinate axes. The plate's first linear eigenpolarization lies at
#
# $$\mathbf n_\theta=(\cos2\theta,\sin2\theta,0).$$
#
# The doubled axis angle is already visible here: physical orientations $\theta$ and
# $\theta+\pi$ describe the same linear polarization. Since
# $Q_\theta=\mathbf n_\theta\cdot(\sigma_z,\sigma_x,\sigma_y)$, the reduced Jones matrix
# $U=\exp(i\delta Q_\theta/2)$ rotates the Stokes vector by **$-\delta$** about
# $\mathbf n_\theta$ with our sign conventions. This is the $SU(2)\to SO(3)$ relation between
# normalized Jones transformations and sphere rotations.
#
# The map is two-to-one: $U$ and $-U$ produce the same Stokes rotation, although they differ by
# an interferometrically observable phase. For example, $\delta=2\pi$ gives $U=-I$ while
# the Stokes vector returns to its starting point. A physical plate also carries the common
# factor $e^{i\bar\phi}$; the statement $U=-I$ concerns the explicitly reduced matrix.
#
# Circular input is perpendicular to every $\mathbf n_\theta$. As retardance runs from zero
# to $\pi$, its Stokes vector travels along a great semicircle from $C_+$ to $C_-$. The
# orientation of the plate selects which meridian is followed. This prepares a closed-loop
# interpretation using two half-wave plates.

# %%
def rodrigues(vector, axis, angle):
    return (vector * np.cos(angle) + np.cross(axis, vector) * np.sin(angle)
            + axis * np.dot(axis, vector) * (1 - np.cos(angle)))


rodrigues_errors = []
for theta in (0.0, 0.31, 0.8):
    axis = np.array([np.cos(2 * theta), np.sin(2 * theta), 0])
    input_state = np.array([np.cos(.4), np.exp(.7j) * np.sin(.4)])
    for delta in (.2, 1.1, 2.8):
        rodrigues_errors.append(stokes(wp.ideal_jones(theta, delta) @ input_state)
                                - rodrigues(stokes(input_state), axis, -delta))
check("Jones evolution versus independent sphere rotation", rodrigues_errors)
check("2pi retardance: reduced Jones matrix is minus identity", wp.ideal_jones(.37, 2 * np.pi) + np.eye(2))

fig = plt.figure(figsize=(7.4, 5.9))
ax = fig.add_subplot(111, projection="3d")
az, pol = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 22))
ax.plot_wireframe(np.sin(pol) * np.cos(az), np.sin(pol) * np.sin(az), np.cos(pol),
                  rstride=3, cstride=3, color="#999999", alpha=.22, lw=.5)
for theta, color, label in [(0, "#2369b4", "θ = 0"), (np.pi / 6, "#d65d34", "θ = π/6")]:
    path = np.array([stokes(wp.ideal_jones(theta, delta) @ wp.circular(1))
                     for delta in np.linspace(0, np.pi, 100)])
    ax.plot(*path.T, color=color, lw=3, label=label)
    k = 42
    ax.quiver(*path[k], *(path[k + 7] - path[k]), color=color, arrow_length_ratio=.5, linewidth=2)
ax.text(0, 0, 1.13, "C+")
ax.text(0, 0, -1.17, "C−")
ax.set(xlabel="S1", ylabel="S2", zlabel="S3", title="Half-wave evolution: different meridians, the same endpoint")
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=20, azim=34)
ax.legend(loc="upper left")
plt.show()

# %% [markdown]
# ## 5. Close the loop with two half-wave plates
#
# Send $C_\sigma$ through a half-wave plate at $\theta_1$, then another at $\theta_2$.
# Applying the channel formula twice gives
#
# $$J_2J_1 C_\sigma
# =-e^{i(\bar\phi_1+\bar\phi_2)}e^{2i\sigma(\theta_1-\theta_2)}C_\sigma.$$
#
# Now the initial and final polarizations agree, so the total phase can be compared directly
# with a reference in that polarization. The minus sign matters. Even when $\theta_1=\theta_2$,
# the reduced product is $-I$, not $I$.
#
# For the reduced evolution through each plate, parametrized by accumulated retardance $s$,
# $i\,d\psi/ds=K\psi$ with $K=-Q_\theta/2$. Circular input has
# $\langle Q_\theta\rangle=0$, and this expectation is conserved along that plate's evolution.
# Thus the reduced dynamical phase is zero on each segment. The closed path consists of two
# great semicircles, and its geometric phase is
#
# $$\gamma=\pi+2\sigma(\theta_1-\theta_2)\pmod{2\pi}.$$
#
# This agrees with minus half the oriented solid angle of the enclosed spherical lune. The
# common propagation phases are still present in a real interferometer. Comparing with two
# otherwise identical plates aligned at the same orientation removes their common phases
# **and the aligned pair's geometric phase $\pi$**, leaving the familiar relative phase
# $2\sigma(\theta_1-\theta_2)$.
#
# The check below computes the geometric phase from neighboring Jones overlaps around the actual
# closed path. It therefore connects the two-plate field calculation to the parallel-transport
# construction of notebook 01 without assigning a phase to an orthogonal open endpoint pair.

# %%
theta1, theta2, sigma = .19, .73, 1
state = wp.circular(sigma)
first_end = wp.ideal_jones(theta1, np.pi) @ state
path_first = [wp.ideal_jones(theta1, delta) @ state for delta in np.linspace(0, np.pi, 101)]
path_second = [wp.ideal_jones(theta2, delta) @ first_end for delta in np.linspace(0, np.pi, 101)[1:]]
closed_path = path_first + path_second
final_state = closed_path[-1]
expected_scalar = -np.exp(2j * sigma * (theta1 - theta2))
check("two half-wave plates: Jones field", final_state - expected_scalar * state)
closed_overlap_product = np.prod([np.vdot(closed_path[(j + 1) % len(closed_path)], closed_path[j])
                                  for j in range(len(closed_path))])
two_plate_geometric_phase = np.angle(closed_overlap_product)
check("two half-wave plates: geometric overlap phase",
      phase_difference(two_plate_geometric_phase, np.angle(expected_scalar)))
check("first plate: zero reduced dynamical-phase integrand",
      [np.vdot(s, q_matrix(theta1) @ s) for s in path_first])
check("second plate: zero reduced dynamical-phase integrand",
      [np.vdot(s, q_matrix(theta2) @ s) for s in path_second])
print(f"Two-plate phase after removal of common propagation phase: {np.angle(expected_scalar):.8f} rad")
print(f"Geometric phase from the closed polarization path: {two_plate_geometric_phase:.8f} rad")

orientations = np.linspace(-np.pi / 2, np.pi / 2, 241)
fig, ax = plt.subplots(figsize=(8, 3.8))
for sigma in (1, -1):
    amplitudes = np.array([np.vdot(wp.circular(sigma), wp.ideal_jones(0, np.pi)
                                   @ wp.ideal_jones(theta, np.pi) @ wp.circular(sigma))
                           for theta in orientations])
    # The aligned-pair amplitude is -1. Compare to it before unwrapping.
    relative = np.unwrap(np.angle(-amplitudes))
    relative -= relative[len(orientations) // 2]
    ax.plot(orientations / np.pi, relative / np.pi, label=rf"$\sigma={sigma:+d}$")
ax.set(xlabel=r"Relative plate orientation $(\theta_1-\theta_2)/\pi$",
       ylabel="Phase relative to aligned pair / π", title="A closed polarization loop gives an orientation-controlled fringe shift")
ax.legend()
plt.show()

# %% [markdown]
# ## 6. Imperfect retardance: accurate phase does not imply efficient conversion
#
# Suppose a reflection-free, nondispersive plate is half-wave at a design wavelength
# $\lambda_\star$. Holding its physical thickness fixed gives
# $\delta(\lambda)=\pi\lambda_\star/\lambda$. The converted fraction then varies as
# $\sin^2[\delta(\lambda)/2]$. Nevertheless, comparing orientations at the **same wavelength**
# retains $e^{2i\sigma\theta}$ whenever the converted amplitude is nonzero.
#
# The following band is an idealized constant-index illustration, not a prediction for a
# specific crystal. Its axes are dimensionless so it does not imply material dispersion data.
# The absolute converted phase includes the wavelength-dependent common propagation phase;
# only the orientation ratio cancels that factor.

# %%
wavelength_ratios = np.linspace(.7, 1.4, 251)
retardance_band = np.pi / wavelength_ratios
orientation = .43
conversion = []
relative_phase_errors = []
for delta in retardance_band:
    _, baseline = wp.transmission_channels(wp.ideal_jones(0, delta, 1.7 * delta))
    _, converted = wp.transmission_channels(wp.ideal_jones(orientation, delta, 1.7 * delta))
    conversion.append(abs(converted)**2)
    relative_phase_errors.append(phase_difference(np.angle(converted / baseline), 2 * orientation))
check("orientation phase across imperfect retardances", relative_phase_errors)
check("band conversion agrees with retardance law", np.array(conversion) - np.sin(retardance_band / 2)**2)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
axes[0].plot(wavelength_ratios, conversion)
axes[0].axvline(1, color="#777777", ls=":")
axes[0].set(xlabel=r"Wavelength $\lambda/\lambda_\star$", ylabel="Converted power fraction",
            title="Half-wave only at the design wavelength", ylim=(0, 1.04))
axes[1].plot(wavelength_ratios, np.full_like(wavelength_ratios, 2 * orientation / np.pi))
axes[1].set(xlabel=r"Wavelength $\lambda/\lambda_\star$", ylabel="Relative orientation phase / π",
            title="Phase ratio survives the efficiency change")
plt.show()

# %% [markdown]
# ## 7. General eigenchannel transmissions and the full-wave question
#
# Replace the ideal phases by arbitrary complex transmissions $t_a$ and $t_b$:
#
# $$J(\theta)=R(\theta)\operatorname{diag}(t_a,t_b)R(\theta)^T.$$
#
# The same algebra now gives
#
# $$t_{\rm same}=\frac{t_a+t_b}{2},\qquad
# t_{\rm converted}=\frac{t_a-t_b}{2}e^{2i\sigma\theta}.$$
#
# Thus unequal attenuation, reflection, or multiple reflections can change both the conversion
# efficiency and the common complex prefactor while preserving the orientation law. What must
# hold is the assumed rotated response: rigid rotation of the complete element about the
# propagation axis, the same incident geometry, and exterior conditions with the required
# rotational symmetry. At normal incidence between isotropic half-spaces, a uniform slab with
# in-plane principal axes provides such a test case.
#
# The $e^{2i\sigma\theta}$ factor also follows more generally from rotation covariance of a
# Jones response, even when its unrotated matrix is not diagonal. Our diagonal model is sufficient
# for this notebook's linear birefringent plate. It would be incorrect to infer that every device
# exhibiting this factor obeys the lossless Berry-phase construction without further conditions.
#
# For oblique incidence, rotating an element while keeping the incident direction fixed generally
# changes its scattering problem: the incidence plane supplies a preferred direction. A spatially
# patterned collection of rotated elements introduces coupling and diffraction as well. Neither
# case is settled by assigning this Jones matrix independently at every location.
#
# The next notebook therefore compares the ideal model with **complex** full-wave scattering
# amplitudes of a uniform anisotropic slab. It must use the same laboratory basis and reference
# planes, check both reflection and transmission, and distinguish loss of conversion efficiency
# from failure of the orientation law.

# %%
general_transmissions = [(0.72 * np.exp(.9j), 0.43 * np.exp(-.2j)),
                         (0.85 * np.exp(1.1j), 0.66 * np.exp(-1.7j))]
general_errors = []
for t_a, t_b in general_transmissions:
    for sigma in (-1, 1):
        for theta in (-.41, 0, .67):
            co, cross = wp.transmission_channels(wp.general_rotated_jones(theta, t_a, t_b), sigma)
            general_errors.extend([co - (t_a + t_b) / 2,
                                   cross - (t_a - t_b) * np.exp(2j * sigma * theta) / 2])
check("unequal complex transmissions: channel formula", general_errors)
_, extinguished = wp.transmission_channels(wp.general_rotated_jones(.6, .7 + .2j, .7 + .2j))
check("equal eigenchannel transmissions extinguish conversion", extinguished)

# %% [markdown]
# ## 8. What we have learned
#
# A rotated retarder supplies two independent controls in the ideal model: retardance controls
# how much circular polarization is converted, while orientation controls the relative phase of
# the converted channel. The common propagation phase still matters to an interferometer.
#
# | Statement | Required interpretation |
# |---|---|
# | Converted phase changes by $2\sigma\theta$ | Compare fixed input/output circular channels with a specified reference |
# | A half-wave plate converts all power | Ideal unit-magnitude eigenchannel transmissions with phase difference $\pi$ |
# | An arbitrary retarder gives an orientation phase | Its converted component does; the unfiltered output generally mixes two channels |
# | Two half-wave plates form a geometric loop | Include the aligned pair's minus sign and any common propagation phases |
# | The phase law survives nonideal transmission | Check rotation covariance and nonzero converted amplitude; efficiency can still be poor |
#
# **Verification and limits.** The calculations check algebraic identities, measured fringe
# coefficients in simulated interferometers, sphere rotations, and a closed polarization path.
# They do not use a spatial Maxwell discretization or material measurements. All plotted values
# are generated by the cells above; `results/rotated_waveplates_checks.json` records the checks
# and the selected interferometric examples.
#
# **Questions to try**
#
# 1. Change the circular input sign. Which powers stay the same and which orientation phases reverse?
# 2. Keep the sample plate fixed but remove the circular analyzer. Why can the fringe shift change?
# 3. Set the two half-wave plates to the same orientation. Why is the reduced field multiplied by
#    $-1$ even though the polarization returns?
# 4. Make $t_a$ approach $t_b$. What becomes unreliable about a claimed phase advantage?
#
# ## References
#
# - M. V. Berry and S. Klein, *Geometric phases from stacks of crystal plates*, Journal of Modern
#   Optics **43**, 165–180 (1996).
#   [Author-hosted article](https://michaelberryphysics.wordpress.com/wp-content/uploads/2013/07/berry269.pdf).
#   Its distinction between projector and retarder stacks motivates keeping dynamical and
#   geometric contributions separate. The conventions and calculations used here are derived above.
# - L. Marrucci, C. Manzo, and D. Paparo, *Optical spin-to-orbital angular momentum conversion in
#   inhomogeneous anisotropic media*, Physical Review Letters **96**, 163905 (2006).
#   [Author preprint](https://arxiv.org/abs/0712.0099).
#   This is a later application of spatially varying optical-axis orientation. The present
#   notebook derives the uniform-element mechanism and does not simulate that patterned device.

# %%
record = {
    "model": "ideal and diagonal-eigenchannel Jones retarders; no spatial Maxwell discretization",
    "conventions": {"time": "exp(-i omega t)", "circular": "C_sigma=(1,i sigma)/sqrt(2)",
                    "retardance": "phi_a-phi_b", "orientation_phase": "2 sigma theta"},
    "environment": {"python": platform.python_version(), "numpy": np.__version__,
                    "matplotlib": matplotlib.__version__},
    "fringe_phases_rad": fringe_phases,
    "two_plate": {"theta1": theta1, "theta2": theta2,
                  "geometric_phase_rad": float(two_plate_geometric_phase),
                  "expected_phase_rad": float(np.angle(expected_scalar))},
    "band": {"wavelength_ratios": wavelength_ratios.tolist(),
             "conversion": [float(v) for v in conversion],
             "max_orientation_phase_error": float(np.max(np.abs(relative_phase_errors)))},
    "checks": checks,
}
Path("results").mkdir(exist_ok=True)
record_path = Path("results/rotated_waveplates_checks.json")
record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
print(f"{len(checks)} checks passed. Verification record: {record_path}")
