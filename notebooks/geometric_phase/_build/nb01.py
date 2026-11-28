# %% [markdown]
# # A polarization loop and its measurable phase
#
# Send a horizontally polarized beam through a sequence of polarization filters. At the exit,
# make it horizontal again. Has the light returned to its initial state? A polarization analyzer
# says yes. Interference with a reference beam can say something more: the field may have acquired
# a phase. This notebook explains where that phase comes from, how to measure it, and why it is
# the holonomy of a connection on a sphere.
#
# We work through one example in three languages: electric fields and an interferometer,
# two-component complex vectors and projection matrices, and a path on the Poincaré sphere.
# Only complex arithmetic and basic linear algebra are needed for the optical example. The later
# sections derive the connection and curvature explicitly, introducing the geometric vocabulary
# as it becomes useful. All calculations run on small arrays; no Maxwell solver is needed.
#
# **Route through the notebook**
#
# 1. What polarization records, and what it leaves out.
# 2. How interference supplies a comparison of phase.
# 3. A three-state loop with an exact, observable phase shift.
# 4. Why that shift is half an oriented solid angle.
# 5. Parallel transport, gauge choices, and curvature.
# 6. The smooth-loop limit, loss, and the difference from dynamical phase.
#
# **Scope.** These are fully coherent monochromatic plane waves traveling in the same fixed
# direction, with ideal polarization filters and a calibrated reference arm. The calculations
# are an exactly specified Jones model, not measurements on an apparatus or a full-wave simulation
# of a particular filter. A changing direction of propagation, partially polarized light, and
# patterned optical elements require additional descriptions.

# %%
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import json
import platform
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({
    "figure.dpi": 110, "figure.figsize": (7, 4),
    "figure.constrained_layout.use": True,
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.22, "legend.frameon": False,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb",
    "axes.prop_cycle": matplotlib.cycler(color=["#2369b4", "#d65d34", "#13856d", "#8b55a5"]),
})

checks = []


def check(name, error, tolerance=2e-12):
    """Record an independently motivated identity or numerical accuracy check."""
    error = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(error) and error <= tolerance)
    checks.append(dict(name=name, error=error, tolerance=tolerance, passed=passed))
    print(f"{'PASS' if passed else 'FAIL'}  {name}: error {error:.3e} <= {tolerance:.1e}")
    assert passed, name


def phase_difference(a, b):
    """Wrapped difference of phases, in radians."""
    return np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))


def unit(v):
    v = np.asarray(v, dtype=np.complex128)
    norm = np.linalg.norm(v)
    if not norm > 0:
        raise ValueError("The zero field has no normalized polarization state.")
    return v / norm


def projector(u):
    u = unit(u)
    return np.outer(u, u.conj())


def stokes(u):
    """Unit Stokes vector (S1, S2, S3) with S3 = 2 Im(Ex* Ey)."""
    x, y = unit(u)
    return np.array([abs(x)**2 - abs(y)**2,
                     2 * np.real(np.conj(x) * y),
                     2 * np.imag(np.conj(x) * y)])


def phase_of(z, tolerance=1e-14):
    if abs(z) <= tolerance:
        raise ValueError("Phase is undefined at zero amplitude, or suppressed below the numerical threshold.")
    return float(np.angle(z))


H = unit([1, 0])
V = unit([0, 1])
D = unit([1, 1])
Cplus = unit([1, 1j])
ELLIPTIC = unit([np.cos(0.55), np.exp(1j * np.pi / 3) * np.sin(0.55)])
print(f"Python {platform.python_version()}; NumPy {np.__version__}; Matplotlib {matplotlib.__version__}")
print("Numerical convention: complex128 Jones vectors and float64 real arrays.")

# %% [markdown]
# ## 1. A polarization state is a complex line
#
# At a fixed position, write the real electric field as
#
# $$\mathbf E(t)=\operatorname{Re}\!\left[a\,u\,e^{-i\omega t}\right],
# \qquad u=\begin{pmatrix}u_x\\u_y\end{pmatrix},\qquad u^\dagger u=1.$$
#
# The complex scalar $a$ carries amplitude and overall phase. The **Jones vector** $u$ specifies
# the relative amplitudes and relative phase of the transverse components. Their real parts trace
# an ellipse as time advances. Linear and circular polarization are special cases.
#
# The replacement $u\mapsto e^{i\chi}u$, $a\mapsto e^{-i\chi}a$ leaves the physical field exactly
# unchanged. Even without changing $a$, a common phase changes the timing around the ellipse but
# not the polarization ellipse itself. Thus polarization is the complex line $[u]$, not a unique
# vector $u$. We will call this a *ray in state space*; it is not a geometrical-optics light ray.
#
# Normalized vectors in $\mathbb C^2$ form $S^3$. Identifying the common phase gives
# $S^3/U(1)=\mathbb{CP}^1$, which is a sphere. The explicit optical map is
#
# $$s_1=|u_x|^2-|u_y|^2,\qquad s_2=2\operatorname{Re}(u_x^*u_y),\qquad
# s_3=2\operatorname{Im}(u_x^*u_y),\qquad |\mathbf s|=1.$$
#
# This is the **Poincaré sphere** of fully polarized states. $H$, $D$, and
# $C_+=(1,i)^T/\sqrt2$ occupy its positive coordinate axes. We use $C_+$ rather than
# “right” or “left” circular polarization because those labels depend on viewing and time
# conventions. Here the time dependence is explicitly $e^{-i\omega t}$, and the observer's
# transverse coordinates are the fixed laboratory $(x,y)$ axes.

# %%
states = {"Horizontal H": H, "Diagonal D": D, "Circular C+": Cplus,
          "Elliptical": ELLIPTIC}
times = np.linspace(0, 2 * np.pi, 401)
fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
for ax, (name, state) in zip(axes, states.items()):
    field = np.real(state[:, None] * np.exp(-1j * times))
    ax.plot(field[0], field[1], lw=2)
    ax.scatter(*field[:, 0], color="#d65d34", s=28, zorder=3)
    k = 48
    ax.annotate("", xy=field[:, k + 12], xytext=field[:, k],
                arrowprops=dict(arrowstyle="->", color="#d65d34", lw=2))
    ax.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.08), aspect="equal",
           xlabel=r"$E_x$", ylabel=r"$E_y$", title=name)
fig.suptitle("Electric-field traces: the dot is t = 0; arrows indicate increasing time")
plt.show()

check("unit Stokes vectors", [np.linalg.norm(stokes(s)) - 1 for s in states.values()])
check("H, D, C+ are the positive Stokes axes",
      np.stack([stokes(H), stokes(D), stokes(Cplus)]) - np.eye(3))
check("common phase does not change polarization", stokes(np.exp(0.731j) * ELLIPTIC) - stokes(ELLIPTIC))

# %% [markdown]
# ## 2. Interference defines a local comparison of phase
#
# Combine two coherent fields $u$ and $e^{i\delta}v$ of unit amplitude at one detector. We suppress
# a common beam-splitter factor in the intensity normalization. A detector summing both transverse
# components records
#
# $$I(\delta)=\|u+e^{i\delta}v\|^2
# =2+2\operatorname{Re}\!\left[e^{i\delta}\langle u|v\rangle\right].$$
#
# The overlap is $\langle u|v\rangle=u^\dagger v$. Two representatives are **in phase in the
# Pancharatnam sense** when this overlap is positive real: their interference is maximal without
# adding a relative phase. This comparison is local. If $u\perp v$, the interference term is zero
# and no relative phase can be inferred from this detector. For equal arm powers, fringe
# visibility is $|\langle u|v\rangle|$, where visibility means
# $(I_{\max}-I_{\min})/(I_{\max}+I_{\min})$.
#
# The geometric surprise is that this definition of “in phase” is **not transitive**. One can
# choose the next state in phase with the previous state at every step, yet return to the initial
# polarization with a net phase. Parallel transport on a curved surface has the same structure:
# local agreement does not force agreement after a circuit.
#
# **Gauge versus a phase shifter.** Changing a representative $u$ and compensating its scalar
# coefficient is bookkeeping. Inserting a physical phase shifter in one interferometer arm
# changes the field relative to the other arm. Gauge invariance does not make that change invisible.

# %%
delta = np.linspace(-np.pi, np.pi, 501)
fig, ax = plt.subplots(figsize=(8, 3.7))
for label, state in [("same polarization", H), ("diagonal polarization", D),
                     ("orthogonal polarization", V)]:
    intensity = np.sum(abs(H[:, None] + state[:, None] * np.exp(1j * delta))**2, axis=0)
    ax.plot(delta / np.pi, intensity, label=label)
    prediction = 2 + 2 * np.real(np.exp(1j * delta) * np.vdot(H, state))
    check(f"interference law: {label}", intensity - prediction)
ax.set(xlabel=r"Reference phase $\delta/\pi$", ylabel="Intensity (common scale)",
       title="A phase comparison requires polarization overlap")
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# ## 3. The experiment: H → D → C+ → H
#
# An ideal filter transmitting the state $u$ is the Jones operator
# $P_u=|u\rangle\langle u|$. It passes that component with scalar transmission $+1$ and removes
# the orthogonal component. An elliptical-state filter can be constructed from retarders and a
# linear polarizer; it is not generally a bare linear polarizer. A real realization may introduce
# an additional apparatus phase that must be calibrated.
#
# In the sample arm, begin with $H$ and apply $P_D$, then $P_{C_+}$, then $P_H$:
#
# $$E_{\rm sample}=P_HP_{C_+}P_DH=cH,\qquad
# c=\langle H|C_+\rangle\langle C_+|D\rangle\langle D|H\rangle
# =\frac{1-i}{4}.$$
#
# Therefore the ideal filter sequence predicts
#
# $$|c|^2=\frac18,\qquad \gamma=\arg c=-\frac\pi4\pmod{2\pi}.$$
#
# The exit polarization is horizontal, but the amplitude is attenuated and its phase shifted.
# Normalizing the field after each step would erase the attenuation; our physical calculation
# keeps it. The loss is real in this model, although an ideal polarizer could remove power into
# a rejected output rather than absorb it.
#
# In the reference arm, keep horizontal polarization and scan a calibrated phase $\delta$.
# If its real amplitude is $a_{\rm ref}>0$, the recorded intensity is
#
# $$I(\delta)=\|cH+a_{\rm ref}e^{i\delta}H\|^2
# =|c|^2+a_{\rm ref}^2+2a_{\rm ref}|c|\cos(\gamma-\delta).$$
#
# Its maximum occurs at $\delta=\gamma$ modulo $2\pi$. The phase is measured **relative to the
# reference**. Path-length differences and scalar phases from the apparatus add to the measured
# shift; the ideal value above assumes those are calibrated out. Equalizing the arm amplitudes
# improves visibility but does not change the shift.

# %%
sample_field = projector(H) @ projector(Cplus) @ projector(D) @ H
triangle_amplitude = np.vdot(H, sample_field)
triangle_phase = phase_of(triangle_amplitude)
triangle_power = abs(triangle_amplitude)**2
check("explicit projector field", sample_field - (1 - 1j) * H / 4)
check("triangle transmission", triangle_power - 1 / 8)
check("triangle phase", phase_difference(triangle_phase, -np.pi / 4))
print(f"Stored calculation: c = {triangle_amplitude}; power = {triangle_power:.8f}; "
      f"phase = {triangle_phase:.8f} rad = {np.degrees(triangle_phase):.4f} degrees")

fig, ax = plt.subplots(figsize=(11.5, 3.2))
ax.set(xlim=(0, 12), ylim=(-1.5, 1.6))
ax.axis("off")
for xy0, xy1 in [((0.4, 0), (1.5, 0)), ((1.5, 0), (2.1, 0.85)),
                  ((1.5, 0), (2.1, -0.85)), ((2.1, 0.85), (9.2, 0.85)),
                  ((2.1, -0.85), (9.2, -0.85)), ((9.2, 0.85), (9.8, 0)),
                  ((9.2, -0.85), (9.8, 0)), ((9.8, 0), (11.5, 0))]:
    ax.annotate("", xy=xy1, xytext=xy0,
                arrowprops=dict(arrowstyle="->", lw=1.7, color="#2369b4"))
for x, label in [(3.3, r"$P_D$"), (5.5, r"$P_{C_+}$"), (7.7, r"$P_H$")]:
    ax.add_patch(Rectangle((x - .4, .5), .8, .7, color="#f6dfcf", ec="#d65d34", zorder=3))
    ax.text(x, .85, label, ha="center", va="center", zorder=4, fontsize=14)
ax.text(.4, .3, "H input", ha="left")
ax.text(5.5, 1.4, "Sample arm: output cH", ha="center")
ax.text(5.5, -1.2, r"Reference arm: $a_{\rm ref}e^{i\delta}H$", ha="center")
ax.text(5.5, -.65, "phase scan + amplitude adjustment", ha="center", fontsize=10)
ax.text(10.7, .3, "Detector", ha="center")
ax.text(1.5, -.42, "split", ha="center", fontsize=10)
ax.text(9.8, -.42, "combine", ha="center", fontsize=10)
ax.set_title("Conceptual interferometer: beam-splitter factors and ordinary arm phase are calibrated")
plt.show()

reference_amplitude = abs(triangle_amplitude)
scan = np.linspace(-np.pi, np.pi, 720, endpoint=False)
fringe = np.sum(abs(sample_field[:, None] + reference_amplitude * H[:, None]
                    * np.exp(1j * scan))**2, axis=0)
no_shift = 2 * reference_amplitude**2 * (1 + np.cos(scan))
# Recover c from the first Fourier harmonic of the simulated intensity, not from arg(c).
recovered_c = np.mean(fringe * np.exp(1j * scan)) / reference_amplitude
check("phase recovered from intensity scan", phase_difference(phase_of(recovered_c), triangle_phase))
check("complex amplitude recovered from intensity scan", recovered_c - triangle_amplitude)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(scan / np.pi, no_shift, "--", label="same attenuation, zero loop phase", color="#777777")
ax.plot(scan / np.pi, fringe, label="three-filter loop")
ax.axvline(triangle_phase / np.pi, color="#d65d34", ls=":", label="maximum at −π/4")
ax.set(xlabel=r"Calibrated reference phase $\delta/\pi$", ylabel="Intensity (common scale)",
       title="Identical final polarization, displaced interference fringes")
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# ## 4. An invariant product and an oriented spherical triangle
#
# For a closed ordered list of states $u_0,u_1,\ldots,u_{N-1},u_N=u_0$, sequential filters produce
#
# $$c=\prod_{j=0}^{N-1}\langle u_{j+1}|u_j\rangle.$$
#
# Rephase every representative independently: $u_j\mapsto e^{i\chi_j}u_j$. Each overlap acquires
# $e^{i(\chi_j-\chi_{j+1})}$, and those factors cancel around the loop. Both $c$ and its phase are
# invariant. The forward-ordered **Bargmann product** is often defined instead as
# $B=\prod_j\langle u_j|u_{j+1}\rangle=c^*$. In our convention the optical phase is
# $\gamma=-\arg B$, not $+\arg B$. This conjugation is a common source of sign disagreements.
#
# Join the three Poincaré points by the shorter great-circle arcs, in order. These arcs implement
# the geometric interpolation associated with Pancharatnam comparison. They do **not** assert
# that the light inside each physical filter actually follows that continuous path.
# For this geodesic triangle,
#
# $$\boxed{\gamma=-\frac12\Omega\pmod{2\pi}},$$
#
# where $\Omega$ is its oriented solid angle. The orientation of $(s_1,s_2,s_3)$ and the order
# $H\to D\to C_+\to H$ give the positive octant, with $\Omega=\pi/2$. Hence
# $\gamma=-\pi/4$, exactly as in the optical multiplication.
#
# One direct way to verify the general triangle identity is to write
# $P_u=(I+\mathbf s\cdot\boldsymbol\sigma)/2$, where the Pauli matrices are ordered
# $(\sigma_z,\sigma_x,\sigma_y)$ to match our Stokes axes. For three unit Stokes vectors
# $\mathbf a,\mathbf b,\mathbf c$,
#
# $$B=\operatorname{tr}(P_aP_bP_c)
# =\frac{1+\mathbf a\cdot\mathbf b+\mathbf b\cdot\mathbf c+\mathbf c\cdot\mathbf a
# +i\,\mathbf a\cdot(\mathbf b\times\mathbf c)}4.$$
#
# The signed solid angle is consequently computed as
#
# $$\Omega=2\operatorname{atan2}\!\left(\mathbf a\cdot(\mathbf b\times\mathbf c),
# 1+\mathbf a\cdot\mathbf b+\mathbf b\cdot\mathbf c+\mathbf c\cdot\mathbf a\right).$$
#
# A different choice of spanning surface changes $\Omega$ by $4\pi$, leaving $e^{i\gamma}$
# unchanged. If successive states are orthogonal, their Stokes points are antipodal: the short
# arc is not unique and the optical product vanishes. The phase then has no definition.

# %%
def loop_amplitude(vertices):
    """Sequential projection amplitude; the closing projection is included."""
    vertices = [unit(v) for v in vertices]
    return np.prod([np.vdot(vertices[(j + 1) % len(vertices)], vertices[j])
                    for j in range(len(vertices))])


def solid_angle_triangle(a, b, c):
    numerator = np.dot(a, np.cross(b, c))
    denominator = 1 + np.dot(a, b) + np.dot(b, c) + np.dot(c, a)
    if np.hypot(numerator, denominator) < 1e-13:
        raise ValueError("Degenerate/antipodal triangle: no unique phase branch.")
    return 2 * np.arctan2(numerator, denominator)


def sphere_arc(a, b, count=80):
    angle = np.arccos(np.clip(np.dot(a, b), -1, 1))
    t = np.linspace(0, 1, count)
    if angle < 1e-12:
        return np.repeat(a[None, :], count, axis=0)
    if np.pi - angle < 1e-10:
        raise ValueError("Antipodal endpoints do not choose a unique shortest arc.")
    return (np.sin((1 - t) * angle)[:, None] * a
            + np.sin(t * angle)[:, None] * b) / np.sin(angle)


triangle = [H, D, Cplus]
sphere_points = np.stack([stokes(s) for s in triangle])
omega_triangle = solid_angle_triangle(*sphere_points)
check("sphere area of the octant", omega_triangle - np.pi / 2)
check("projector phase versus solid angle", phase_difference(triangle_phase, -omega_triangle / 2))
check("overlap product versus projector multiplication", loop_amplitude(triangle) - triangle_amplitude)
check("reversed loop conjugates its amplitude", loop_amplitude([H, Cplus, D]) - triangle_amplitude.conjugate())

fig = plt.figure(figsize=(7.8, 6))
ax = fig.add_subplot(111, projection="3d")
az = np.linspace(0, 2 * np.pi, 45)
polar = np.linspace(0, np.pi, 24)
sx = np.outer(np.cos(az), np.sin(polar))
sy = np.outer(np.sin(az), np.sin(polar))
sz = np.outer(np.ones_like(az), np.cos(polar))
ax.plot_wireframe(sx, sy, sz, rstride=3, cstride=3, color="#aaaaaa", alpha=.22, lw=.5)
# Patch of the positive octant, parameterized independently of the three edges.
p, q = np.meshgrid(np.linspace(0, np.pi / 2, 25), np.linspace(0, np.pi / 2, 25))
ax.plot_surface(np.cos(p) * np.sin(q), np.sin(p) * np.sin(q), np.cos(q),
                color="#f0b579", alpha=.28, linewidth=0, shade=False)
for j, color in enumerate(["#2369b4", "#d65d34", "#13856d"]):
    path = sphere_arc(sphere_points[j], sphere_points[(j + 1) % 3])
    ax.plot(*path.T, color=color, lw=3)
    k = 39
    ax.quiver(*path[k], *(path[k + 7] - path[k]), color=color, arrow_length_ratio=.5, linewidth=2)
for point, label in zip(sphere_points, ["H", "D", "C+"]):
    ax.scatter(*point, s=45, color="#333333")
    ax.text(*(1.14 * point), label, fontsize=12)
ax.set(xlabel="S1: H − V", ylabel="S2: D − A", zlabel="S3: C+ − C−",
       title="H → D → C+ → H: solid angle +π/2, phase −π/4")
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=24, azim=34)
plt.show()

# %% [markdown]
# ### A continuous family of three-filter experiments
#
# Replace $C_+$ by $C(\varphi)=(1,e^{i\varphi})^T/\sqrt2$. This moves a vertex on a great circle.
# For $-\pi<\varphi<\pi$,
#
# $$c(\varphi)=\frac{1+e^{-i\varphi}}4
# =\frac12\cos(\varphi/2)e^{-i\varphi/2},\qquad
# |c|^2=\frac14\cos^2(\varphi/2),\qquad \gamma=-\varphi/2.$$
#
# The measured phase changes continuously, while the final polarization stays $H$. As
# $\varphi\to\pm\pi$, the intermediate state becomes orthogonal to $D$, the sample arm goes
# dark, and its phase ceases to be observable. A plotted phase at exactly zero amplitude would
# be a numerical artifact. The chart below is an intensity prediction for a **fixed** reference
# amplitude; its fading fringe contrast makes that loss of observability visible.

# %%
phis = np.linspace(-np.pi, np.pi, 201)
amplitudes = np.array([loop_amplitude([H, D, unit([1, np.exp(1j * phi)])]) for phi in phis])
check("moving vertex: exact complex amplitude", amplitudes - (1 + np.exp(-1j * phis)) / 4)
phase_values = np.array([phase_of(c) if abs(c) > 1e-12 else np.nan for c in amplitudes])
reference_fixed = abs(triangle_amplitude)
reference_phases = np.linspace(-np.pi, np.pi, 241)
intensity_map = abs(amplitudes[:, None] + reference_fixed * np.exp(1j * reference_phases))**2
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].plot(phis / np.pi, phase_values / np.pi)
axes[0].set(xlabel=r"Vertex parameter $\varphi/\pi$", ylabel=r"Loop phase $\gamma/\pi$",
            title="Phase (dark endpoints omitted)")
axes[1].plot(phis / np.pi, abs(amplitudes)**2, color="#13856d")
axes[1].set(xlabel=r"Vertex parameter $\varphi/\pi$", ylabel="Sample-arm transmitted power",
            title="Polarization returns; power need not")
im = axes[2].imshow(intensity_map, origin="lower", aspect="auto", extent=(-1, 1, -1, 1),
                    cmap="magma", interpolation="nearest")
axes[2].set(xlabel=r"Reference phase $\delta/\pi$", ylabel=r"Vertex parameter $\varphi/\pi$",
            title="Interference fringes")
fig.colorbar(im, ax=axes[2], label="Intensity")
plt.show()

# %% [markdown]
# ## 5. Parallel transport: choosing the next phase locally
#
# Suppose a vector $v_j$ has already been chosen to represent the current polarization. To choose
# the next representative of the ray $[u_{j+1}]$, require
# $\langle v_j|v_{j+1}\rangle$ to be positive real. This gives
#
# $$v_{j+1}=e^{-i\arg\langle v_j|u_{j+1}\rangle}u_{j+1}.$$
#
# Indeed, $P_{u_{j+1}}v_j$ is a positive real multiple of this $v_{j+1}$. Thus successive ideal
# projections realize this phase rule, with attenuation at each step. Normalizing the projected
# fields gives a **discrete horizontal lift** of the polarization sequence.
#
# “Lift” means that we start with a path of rays on $S^2$ and choose a path of normalized Jones
# vectors on $S^3$ above it. “Horizontal” specifies which phase choice counts as locally in phase.
# The returned vector can differ from the original by $e^{i\gamma}$ even though the returned ray
# is identical. That endpoint mismatch is the **holonomy**.
#
# There is a useful qualification to the familiar analogy with a tangent arrow transported on
# the Earth. Here the transported object belongs to a complex one-dimensional phase fiber above
# each point, not the real tangent plane of the sphere. The relevant connection has half the
# sphere's area form as curvature, which explains the factor of one half.

# %%
def horizontal_lift(vertices):
    """Include the closing vertex explicitly when a closed lift is wanted."""
    lifted = [unit(vertices[0])]
    for raw in vertices[1:]:
        next_state = unit(raw)
        overlap = np.vdot(lifted[-1], next_state)
        lifted.append(np.exp(-1j * phase_of(overlap)) * next_state)
    return np.stack(lifted)


lift = horizontal_lift([H, D, Cplus, H])
neighbor_overlaps = np.array([np.vdot(lift[j], lift[j + 1]) for j in range(3)])
check("horizontal lift: imaginary overlaps vanish", neighbor_overlaps.imag)
check("horizontal lift: neighboring overlaps positive", float(np.any(neighbor_overlaps.real <= 0)), 0)
check("horizontal lift holonomy", phase_difference(phase_of(np.vdot(lift[0], lift[-1])), triangle_phase))
print("Neighbor overlaps after parallel transport:", np.round(neighbor_overlaps, 8))
print("Initial and final Stokes vectors:", stokes(lift[0]), stokes(lift[-1]))
print("Final Jones vector:", np.round(lift[-1], 8))

# %% [markdown]
# ## 6. The connection and its curvature, derived from the optics
#
# Let $u(t)$ be a smooth normalized representative of a path of polarizations. Normalization gives
# $\operatorname{Re}\langle u|\dot u\rangle=0$. An infinitesimal Pancharatnam comparison is in phase
# when the imaginary part vanishes as well. A horizontal vector $v$ therefore satisfies
# $\langle v|dv\rangle=0$.
#
# Write $v=e^{i\alpha}u$. Substitution gives
#
# $$\langle v|dv\rangle=i\,d\alpha+\langle u|du\rangle=0,
# \qquad d\alpha=A,\qquad A:=i\langle u|du\rangle.$$
#
# The real one-form $A$ is the **connection in the chosen local phase convention**. Under a new
# representative $u'=e^{i\chi}u$,
#
# $$A'=A-d\chi.$$
#
# For a path with nonorthogonal endpoints, the phase difference of its horizontal lift is
#
# $$\gamma=\arg\langle u(0)|u(T)\rangle+\int_0^T A\pmod{2\pi}.$$
#
# The endpoint term gains $\chi(T)-\chi(0)$ and the integral loses exactly the same quantity.
# This is a gauge-invariant phase. On a closed ray path a periodic representative makes the
# endpoint term zero, but a nonperiodic gauge still needs it.
#
# Choose a representative on a patch of the sphere:
#
# $$u_N(\vartheta,\varphi)=
# \begin{pmatrix}\cos(\vartheta/2)\\ e^{i\varphi}\sin(\vartheta/2)\end{pmatrix},
# \qquad \mathbf s=(\cos\vartheta,\sin\vartheta\cos\varphi,\sin\vartheta\sin\varphi).$$
#
# Here the polar axis is $s_1$, with $H$ at the north pole and $V$ at the south pole. This choice
# is a chart convention; it does not change the Poincaré sphere defined earlier. Direct differentiation gives
#
# $$A_N=-\sin^2(\vartheta/2)\,d\varphi
# =-\frac{1-\cos\vartheta}{2}\,d\varphi,\qquad
# F=dA_N=-\frac12\sin\vartheta\,d\vartheta\wedge d\varphi.$$
#
# The two-form $F$ is the **curvature**. It is unchanged by a gauge transformation because
# $d^2\chi=0$. When the loop and its spanning surface lie in one phase patch, ordinary Stokes'
# theorem applies directly; otherwise, include the gauge-transition terms between patches.
# The resulting phase explains the optical result:
#
# $$\gamma=\oint A=\int_\Sigma F=-\frac12\Omega(\Sigma)\pmod{2\pi}.$$
#
# One chart cannot cover the whole sphere smoothly. At $\vartheta=\pi$, $u_N=(0,e^{i\varphi})^T$
# depends on a meaningless pole longitude. A south-pole chart is $u_S=e^{-i\varphi}u_N$, with
# $A_S=A_N+d\varphi$. Both give the same curvature on their overlap. The nonzero integral
# $\int_{S^2}F=-2\pi$ rules out a globally smooth potential $A$: otherwise Stokes' theorem on
# the closed sphere would give zero. This is the line-bundle content of the optical construction.
# It does not make the phase of an arbitrary loop quantized; that phase changes continuously with
# its enclosed area.

# %%
def chart_state(theta, phi):
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)], dtype=np.complex128)


# Check the connection against an independent centered derivative of the Jones vector.
theta0, phi0, derivative_step = 0.93, 0.71, 1e-5
u0 = chart_state(theta0, phi0)
dphi_u = (chart_state(theta0, phi0 + derivative_step)
          - chart_state(theta0, phi0 - derivative_step)) / (2 * derivative_step)
connection_numeric = 1j * np.vdot(u0, dphi_u)
connection_exact = -np.sin(theta0 / 2)**2
check("connection from a Jones-vector derivative", connection_numeric - connection_exact, 2e-10)

# A nonperiodic gauge makes the endpoint contribution essential.
theta_latitude = np.pi / 3
phis_dense = np.linspace(0, 2 * np.pi, 1001)
chi = 0.37 * phis_dense + 0.2 * np.sin(phis_dense)
connection_gauged = -np.sin(theta_latitude / 2)**2 - 0.37 - 0.2 * np.cos(phis_dense)
endpoint = np.angle(np.exp(1j * (chi[-1] - chi[0])))
gamma_gauged = endpoint + np.trapezoid(connection_gauged, phis_dense)
gamma_latitude = -np.pi * (1 - np.cos(theta_latitude))
check("nonperiodic gauge: endpoint plus connection integral",
      phase_difference(gamma_gauged, gamma_latitude))

# %% [markdown]
# ## 7. A smooth loop as the limit of many small comparisons
#
# Fix $\vartheta$ and let $\varphi$ run from $0$ to $2\pi$. The latitude encloses
# $\Omega=2\pi(1-\cos\vartheta)$, so its smooth-loop phase is
# $\gamma_\infty=-\pi(1-\cos\vartheta)$.
#
# Approximate it by $N$ equally spaced polarization states and a closing projection. Every
# neighboring overlap in our product is
# $q_N=\cos^2(\vartheta/2)+\sin^2(\vartheta/2)e^{-2\pi i/N}$, giving the exact finite-$N$ formulas
#
# $$c_N=q_N^N,\qquad
# |c_N|^2=\left[1-\sin^2\vartheta\,\sin^2(\pi/N)\right]^N.$$
#
# The finite sequence follows a geodesic polygon, so its phase need not equal the smooth latitude
# phase exactly. Expanding $\log q_N$ gives a generic phase error of order $N^{-2}$. The power
# loss is of order $N^{-1}$: each step loses order $N^{-2}$ power, and there are $N$ steps.
# Thus the smooth ideal projection limit has finite geometric phase and vanishing projection
# loss. Real filters have insertion losses not included in this idealization.
#
# This limit does not require an adiabatic Maxwell or Schrödinger approximation: it is a limit
# of a specified sequence of projection operators. A wave following a slowly varying material's
# eigenpolarization is a different realization, whose adiabatic assumptions must be checked.

# %%
counts = np.array([8, 16, 32, 64, 128, 256, 512])
latitude_results = []
for count in counts:
    vertices = [chart_state(theta_latitude, p) for p in np.linspace(0, 2 * np.pi, count, endpoint=False)]
    amplitude = loop_amplitude(vertices)
    q = np.cos(theta_latitude / 2)**2 + np.sin(theta_latitude / 2)**2 * np.exp(-2j * np.pi / count)
    exact_power = (1 - np.sin(theta_latitude)**2 * np.sin(np.pi / count)**2)**count
    check(f"latitude N={count}: closed-form amplitude", amplitude - q**count)
    check(f"latitude N={count}: closed-form power", abs(amplitude)**2 - exact_power)
    latitude_results.append(dict(N=int(count), phase=phase_of(amplitude), power=float(abs(amplitude)**2),
                                 phase_error=float(abs(phase_difference(phase_of(amplitude), gamma_latitude)))))
phase_errors = np.array([r["phase_error"] for r in latitude_results])
power_losses = np.array([1 - r["power"] for r in latitude_results])
check("latitude phase: final refinement accuracy", phase_errors[-1], 2e-5)
check("latitude phase: decreasing errors", float(np.any(np.diff(phase_errors) >= 0)), 0)
check("latitude loss: decreasing losses", float(np.any(np.diff(power_losses) >= 0)), 0)
print("     N     phase / pi       transmitted power       phase error (rad)")
for row in latitude_results:
    print(f"{row['N']:6d}   {row['phase']/np.pi:12.8f}       {row['power']:12.8f}        {row['phase_error']:.3e}")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].loglog(counts, phase_errors, "o-", label="phase error")
axes[0].loglog(counts, phase_errors[-1] * (counts[-1] / counts)**2, "--", label=r"$N^{-2}$ guide")
axes[0].set(xlabel="Number of projection steps N", ylabel="Wrapped phase error (rad)",
            title="Convergence to the smooth-loop phase")
axes[0].legend()
axes[1].loglog(counts, power_losses, "o-", label="lost power")
axes[1].loglog(counts, power_losses[-1] * counts[-1] / counts, "--", label=r"$N^{-1}$ guide")
axes[1].set(xlabel="Number of projection steps N", ylabel="1 − transmitted power",
            title="Loss in the ideal projection model")
axes[1].legend()
plt.show()

# %% [markdown]
# ## 8. What if the polarization is changed by wave plates?
#
# The projector experiment fixes the scalar phase of each transmitted eigenchannel to $+1$.
# It is nonunitary. A lossless retarder instead propagates both eigenpolarizations and generally
# accumulates ordinary **dynamical phase** as well as geometric phase.
#
# To see the distinction without an adiabatic assumption, write a normalized unitary evolution
# as $i\dot\psi=K(t)\psi$, with Hermitian generator $K$. For a cyclic polarization path, define
#
# $$\beta=\arg\langle\psi(0)|\psi(T)\rangle,\qquad
# \beta_{\rm dyn}=-\int_0^T\langle\psi|K|\psi\rangle\,dt,\qquad
# \gamma=\beta-\beta_{\rm dyn}.$$
#
# Since $i\langle\psi|\dot\psi\rangle=\langle K\rangle$, this is precisely the endpoint-plus-
# connection formula derived above. It applies to a specified smooth cyclic pure-state path.
# An adiabatically followed instantaneous eigenstate is an important special case, not a
# prerequisite for every geometric phase. In optics the evolution coordinate can be distance
# rather than time, with the corresponding propagation generator and sign convention.
#
# For an explicit counterexample to “returned polarization means only geometric phase,” choose
# $K=\operatorname{diag}(0,-1)$ and an initial latitude state. Then
# $\psi(t)=(\cos(\vartheta/2),e^{it}\sin(\vartheta/2))^T$ for $0\le t\le2\pi$.
# The Jones vector returns exactly, so $\beta=0$. Nevertheless
# $\beta_{\rm dyn}=+2\pi\sin^2(\vartheta/2)$ and
# $\gamma=-2\pi\sin^2(\vartheta/2)$: the two contributions cancel in the total phase.
#
# This is why a real experiment must specify its optical elements and reference. A polarization
# path determines its geometric contribution; it does not by itself determine the total measured
# phase of every apparatus implementing that path.

# %%
generator = np.diag([0.0, -1.0])
start_state = chart_state(theta_latitude, 0)
end_state = chart_state(theta_latitude, 2 * np.pi)
total_phase = phase_of(np.vdot(start_state, end_state))
dynamic_phase = -2 * np.pi * np.real(np.vdot(start_state, generator @ start_state))
geometric_phase = total_phase - dynamic_phase
check("unitary loop: total phase vanishes", total_phase)
check("unitary loop: subtracting dynamical phase recovers geometry",
      phase_difference(geometric_phase, gamma_latitude))
print(f"Unitary loop phases (rad): total {total_phase:.8f}, dynamical {dynamic_phase:.8f}, "
      f"geometric {geometric_phase:.8f}")

# %% [markdown]
# ## 9. Checks beyond the illustrated loop
#
# An octant triangle can hide a sign or normalization mistake. We therefore check general
# triangles against the Stokes-vector formula, independent rephasings of all vertices, loop
# reversal, and direct matrix multiplication. These checks use several fixed random seeds.
# They test algebraic identities across different shapes of triangle, rather than claiming
# statistical evidence for a physical device. Antipodal and nearly dark cases are handled
# separately, because a phase error is not meaningful when the amplitude vanishes.
#
# The numerical refinement above is one controlled latitude example. Its closed-form expression
# supplies an independent reference; we also check several other latitudes below. No convergence
# claim about a spatial Maxwell discretization or an MCMC posterior is made here.

# %%
random_check_errors = {"projector versus overlaps": 0.0, "triangle area identity": 0.0,
                       "gauge invariance": 0.0, "loop reversal": 0.0}
tested = 0
for seed in (7, 23, 61):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        vertices = [unit(rng.normal(size=2) + 1j * rng.normal(size=2)) for _ in range(3)]
        a, b, c = vertices
        z = loop_amplitude(vertices)
        if abs(z) < 1e-6:
            continue
        direct = np.vdot(a, projector(a) @ projector(c) @ projector(b) @ a)
        area = solid_angle_triangle(*[stokes(s) for s in vertices])
        rephased = [np.exp(1j * phase) * s for phase, s in zip(rng.uniform(-np.pi, np.pi, 3), vertices)]
        errors = {
            "projector versus overlaps": abs(direct - z),
            "triangle area identity": abs(phase_difference(phase_of(z), -area / 2)),
            "gauge invariance": abs(loop_amplitude(rephased) - z),
            "loop reversal": abs(loop_amplitude([a, c, b]) - z.conjugate()),
        }
        for name, error in errors.items():
            random_check_errors[name] = max(random_check_errors[name], error)
        tested += 1
for name, error in random_check_errors.items():
    check(f"general triangles: {name}", error)
print(f"General triangles checked: {tested}, over three deterministic random seeds.")

for theta in (0.4, 1.1, 1.9, 2.6):
    predicted = -np.pi * (1 - np.cos(theta))
    vertices = [chart_state(theta, phi) for phi in np.linspace(0, 2 * np.pi, 512, endpoint=False)]
    error = phase_difference(phase_of(loop_amplitude(vertices)), predicted)
    check(f"independent latitude theta={theta}: smooth-loop limit", error, 3e-5)

check("orthogonal filters extinguish the sample arm", loop_amplitude([H, V, H]))
zero_rejected = False
try:
    phase_of(0j)
except ValueError:
    zero_rejected = True
check("zero-amplitude phase is explicitly rejected", float(not zero_rejected), 0)

# %% [markdown]
# ## 10. What has been established, and what comes next
#
# The three-filter experiment returns the polarization to $H$ while changing the sample field's
# amplitude and phase. A calibrated interference scan recovers that phase. The same quantity is
# the holonomy of Pancharatnam parallel transport and equals minus half the oriented solid angle
# of the associated geodesic polygon, with the conventions used here.
#
# The optical and geometric descriptions supply different information:
#
# | Optical quantity | Geometric meaning | What the sphere alone omits |
# |---|---|---|
# | Polarization ellipse and sense of traversal | A point of $\mathbb{CP}^1\simeq S^2$ | Overall phase and field amplitude |
# | Local in-phase comparison | A choice of horizontal transport | Hardware implementing the comparison |
# | Returned polarization with a phase | Holonomy in the $U(1)$ fiber | Dynamical and calibrated apparatus phases |
# | Geometric phase of a loop | Curvature integrated over its enclosed surface | Transmission and fringe visibility |
#
# This is a classical-wave effect; the spinor notation does not require single photons. It is
# also distinct from spin-redirection phase, where the direction of propagation changes, and
# from the topology of a photonic band over a Brillouin zone. The sphere here parametrizes
# polarization at a fixed propagation direction.
#
# **Limits of this notebook.** No real filter's scalar phase, dispersion, reflection, depolarization,
# or fabrication error was modeled. No experimental result was reproduced. The next notebook can
# derive a rotated retarder, keeping its common propagation phase, retardance, conversion efficiency,
# and orientation phase separate. A subsequent anisotropic-layer Maxwell calculation can test
# which parts of the ideal model survive interfaces and multiple reflections.
#
# **Try before continuing**
#
# 1. Reverse the order $H\to D\to C_+\to H$. Predict the fringe shift and transmitted power.
# 2. Move $C(\varphi)$ toward the state orthogonal to $D$. Which becomes unreliable first in a
#    noisy experiment: the polarization label, the transmitted power, or the inferred phase?
# 3. Multiply every Jones representative by a different arbitrary phase. Why do individual
#    overlaps change while the closed product does not?
# 4. In the unitary example, add a scalar multiple of the identity to $K$. Show that the total
#    and dynamical phases change together, leaving the geometric phase unchanged.
#
# ## References and provenance
#
# - M. V. Berry and S. Klein, *Geometric phases from stacks of crystal plates*, Journal of Modern
#   Optics **43**, 165–180 (1996). [Author-hosted article](https://michaelberryphysics.wordpress.com/wp-content/uploads/2013/07/berry269.pdf).
#   Sections 2 and 3 distinguish projection stacks from retarder stacks and their interferometric
#   phases. Our three-state example and numerical checks are derived explicitly above.
# - M. V. Berry, *Quantal phase factors accompanying adiabatic changes*, Proceedings of the Royal
#   Society A **392**, 45–57 (1984). [DOI](https://doi.org/10.1098/rspa.1984.0023).
#   This supplies the adiabatic setting mentioned for comparison; the projection construction in
#   this notebook does not invoke its adiabatic hypothesis.
#
# Text, diagrams, derivations, and code in this notebook were written for this exploration.
# All reported computed values appear in the executed cells. The verification record below is
# regenerated on every successful execution; the notebook remains readable without that external
# record because its figures and calculation outputs are embedded.

# %%
record = {
    "model": "ideal coherent Jones projections at fixed propagation direction",
    "conventions": {"time": "exp(-i omega t)", "stokes_s3": "2 Im(Ex* Ey)",
                    "connection": "A = i <u|du>", "geometric_phase": "-solid_angle/2 modulo 2pi"},
    "environment": {"python": platform.python_version(), "executable": sys.executable,
                    "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    "triangle": {"amplitude_real": float(triangle_amplitude.real),
                 "amplitude_imag": float(triangle_amplitude.imag),
                 "power": float(triangle_power), "phase_rad": float(triangle_phase),
                 "solid_angle": float(omega_triangle), "fringe_recovered_phase": phase_of(recovered_c)},
    "general_triangles": tested,
    "latitude": latitude_results,
    "checks": checks,
}
output_directory = Path("results")
output_directory.mkdir(exist_ok=True)
record_path = output_directory / "polarization_loop_checks.json"
record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
print(f"{len(checks)} checks passed. Verification record: {record_path}")
