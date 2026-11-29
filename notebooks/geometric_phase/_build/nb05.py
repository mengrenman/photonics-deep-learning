# %% [markdown]
# # A polarization beam splitter: from geometric phase to diffracted beams
#
# A wave plate changes polarization and phase. Can a row of rotated wave plates also send
# two incident polarizations in different directions? This notebook develops that idea into
# a concrete Maxwell calculation: a periodic array of four dielectric fins with a sequence
# of optical-axis angles. The intended inputs are the two circular states, so this is a
# candidate **circular-polarization beam splitter**, rather than a conventional splitter for
# horizontal and vertical linear polarization.
#
# The connection has three steps:
#
# 1. Rotating an anisotropic element produces an orientation-dependent phase in its converted
#    circular channel, under specified symmetry assumptions.
# 2. Making that phase vary across space creates a transverse spatial frequency.
# 3. A propagating spatial frequency corresponds to an outgoing diffraction angle.
#
# The first step does not guarantee efficient conversion, and the second does not guarantee
# that neighboring fins behave independently. We therefore compare a local model built from
# stored aligned-array amplitudes with saved three-dimensional FDTD scattering data. The actual
# Maxwell fields, including all propagating orders, determine the device's power balance.
# No large simulations are launched by this notebook.
#
# **Scope.** All examples are lossless, nondispersive scalar dielectrics in vacuum, illuminated
# normally at one wavelength. The structure repeats indefinitely in both transverse directions.
# This is a periodic grating study, not a finite-aperture beam profile or a fabricated-device
# measurement. Numerical acceptance tests remain separate from a plausible phase-ramp picture.
# Notebook 04 already showed why one favorable grid or a small flux defect is insufficient.

# %%
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

plt.rcParams.update({
    "figure.dpi": 110, "figure.figsize": (7, 4),
    "figure.constrained_layout.use": True,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .20, "legend.frameon": False,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "svg.fonttype": "none",
    "axes.prop_cycle": matplotlib.cycler(color=["#2369b4", "#d65d34", "#13856d", "#8b55a5"]),
})

checks, gates, input_hashes, figure_files = [], [], {}, []


def read_record(path):
    path = Path(path)
    data = path.read_bytes()
    input_hashes[str(path)] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def show_and_export(fig, stem):
    folder = Path("figures")
    folder.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        destination = folder / f"05_{stem}.{extension}"
        fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        if extension == "svg":
            text = destination.read_text(encoding="utf-8")
            destination.write_text("\n".join(line.rstrip() for line in text.splitlines()) + "\n",
                                   encoding="utf-8")
        figure_files.append(str(destination))
    plt.show()


def check(name, error, tolerance=3e-12):
    """Verify mathematical identities and saved-record integrity."""
    error = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(error) and error <= tolerance)
    checks.append(dict(name=name, error=error, tolerance=tolerance, passed=passed))
    assert passed, f"{name}: {error} > {tolerance}"


def gate(name, value, target, category, **details):
    """Preserve failed numerical criteria instead of asserting the desired result."""
    observable = value is not None and np.isfinite(value)
    row = dict(name=name, value=float(value) if observable else None, target=target,
               passed=bool(observable and value <= target), category=category, **details)
    gates.append(row)
    text = f"{value:.6g}" if observable else "undefined / below threshold"
    print(f"{'PASS' if row['passed'] else 'FAIL'}  {name}: {text}; target {target:g}")
    return row


def decode(array):
    array = np.asarray(array, dtype=float)
    return array[..., 0] + 1j * array[..., 1]


def encode(array):
    array = np.asarray(array, dtype=complex)
    return np.stack((array.real, array.imag), axis=-1).tolist()


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def circular(sigma):
    if sigma not in (-1, 1):
        raise ValueError("The circular-state sign must be -1 or +1")
    return np.array([1., 1j*sigma]) / np.sqrt(2)


wavelength = 1.0
pitch, height = .55, .43
period = np.array([4*pitch, pitch])
fin_size = np.array([.28, .18, height])
fin_epsilon = 6.25
centers = np.array([-.825, -.275, .275, .825])
angles = {
    "Forward ramp": np.array([0., 45., 90., 135.]),
    "Reverse ramp": np.array([0., 135., 90., 45.]),
    "Aligned control": np.zeros(4),
}
print("Geometry inputs; lengths are in units of the reference vacuum wavelength:")
print(f"period={period.tolist()}, fin size={fin_size.tolist()}, epsilon={fin_epsilon}")
print("fin centers:", centers.tolist())

# %% [markdown]
# ## 1. Four orientations in one repeated cell
#
# Each fin has dimensions $0.28\times0.18\times0.43$ and relative permittivity $6.25$.
# The four centers are $x=(-0.825,-0.275,0.275,0.825)$, with $y=z=0$. Their spacing is
# $p=0.55$, so the repeated cell has period $L_x=4p=2.2$ and $L_y=0.55$.
# The entrance and exit faces are at $z=\mp0.215$.
#
# The forward pattern has angles $(0,45,90,135)^\circ$; the reverse has
# $(0,135,90,45)^\circ$. The aligned control uses four zero-degree fins. A fin axis is
# unchanged by a $180^\circ$ rotation, so these are angles modulo $180^\circ$.
# All materials and dimensions remain the same when the angle sequence is changed.
#
# The aligned control is useful for a reason beyond visual simplicity. Its actual primitive
# period along $x$ is $p$, even though we describe it using the larger cell $4p$. Harmonics
# indexed by the larger cell can therefore occur only at multiples of four. At this wavelength
# those nonzero multiples are evanescent outside. Power in the other propagating orders is a
# sensitive numerical control for the supercell and order extraction.

# %%
fig, axes = plt.subplots(3, 1, figsize=(11, 6.6), sharex=True, sharey=True)
angle_norm = matplotlib.colors.Normalize(0, 180)
angle_cmap = plt.get_cmap("twilight")
for ax, (name, orientation) in zip(axes, angles.items()):
    ax.add_patch(Rectangle((-period[0]/2, -period[1]/2), *period,
                            fill=False, edgecolor="#666666", linestyle="--", linewidth=1.2))
    for x, angle in zip(centers, orientation):
        xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * fin_size[:2]/2
        xy = xy @ rotation(np.deg2rad(angle)).T + [x, 0]
        ax.add_patch(Polygon(xy, facecolor=angle_cmap(angle_norm(angle)),
                             edgecolor="#333333", linewidth=.8))
        ax.text(x, .215, f"{angle:g}°", ha="center", va="center", fontsize=9)
    ax.set(xlim=(-period[0]*.52, period[0]*.52), ylim=(-.3, .3), aspect="equal",
           ylabel=r"$y/\lambda_0$", title=name)
axes[-1].set_xlabel(r"$x/\lambda_0$")
fig.supxlabel("Specified continuous geometry; color labels orientation, not a different material.", fontsize=9)
show_and_export(fig, "supercell_geometry")

# %% [markdown]
# ## 2. Why an orientation sequence becomes a phase sequence
#
# Fix the time convention $e^{-i\omega t}$. In the laboratory transverse plane,
# $C_\sigma=(1,i\sigma)^T/\sqrt2$, where $\sigma=\pm1$. We avoid naming these states
# left- or right-handed because such names depend on viewing conventions.
#
# Suppose an element has complex principal transmissions $t_a,t_b$ and rotates covariantly:
#
# $$J(\theta)=R(\theta)\begin{pmatrix}t_a&0\\0&t_b\end{pmatrix}R(\theta)^T,
# \qquad R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}.$$
#
# Multiplication by $C_\sigma$ gives
#
# $$J(\theta)C_\sigma=\frac{t_a+t_b}{2}C_\sigma
# +\frac{t_a-t_b}{2}e^{2i\sigma\theta}C_{-\sigma}.$$
#
# The converted channel carries the orientation factor $e^{2i\sigma\theta}$. For a half-wave,
# reflection-free element $|t_a-t_b|/2=1$, but a general fin need not be close to that limit.
# The orientation sequence controls a phase factor; it does not make a weakly converting fin
# efficient. The common propagation and resonant phases remain in the complex coefficient
# $(t_a-t_b)/2$.
#
# This is the geometric-phase connection developed in notebooks 01 and 02: rotating the
# polarization transformation changes a measurable converted-channel phase. A single ideal
# half-wave transformation ends at an orthogonal polarization, so its phase is not defined
# by the overlap of its own input and output states. Here the reference is a specified
# converted output component, compared across positions or with an external matching reference.
#
# For incident $C_+$, the forward pattern produces the phase factors $(1,i,-1,-i)$.
# For $C_-$ their complex conjugates appear. Reversing the orientation sequence reverses this
# phase progression. The plotted phases below are unwrapped representatives of these factors;
# only their exponentials are invariant under adding $2\pi$.
#
# **The model assumption matters:** rotating one fin inside a fixed lattice is not a global
# rotation of the entire optical system. Using the equation above for each fin is a local
# comparison model. The full-wave calculation is allowed to disagree because interactions,
# reflection, diffraction, and discretization are retained there.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
edges = np.linspace(-period[0]/2, period[0]/2, 5)
for ax, name in zip(axes, ("Forward ramp", "Reverse ramp")):
    for sigma, color in ((1, "#2369b4"), (-1, "#d65d34")):
        factors = np.exp(2j*sigma*np.deg2rad(angles[name]))
        phase = np.unwrap(np.angle(factors))
        ax.stairs(phase/np.pi, edges, baseline=None, color=color, linewidth=2.,
                   label=fr"incident $C_{{{'+' if sigma == 1 else '-'}}}$")
        ax.scatter(centers, phase/np.pi, color=color, s=36, zorder=3)
        check(f"orientation phase representative: {name}, sigma={sigma}", np.exp(1j*phase)-factors)
    ax.set(xlabel=r"$x/\lambda_0$", title=name, xticks=centers,
           xticklabels=[f"{x:g}" for x in centers])
axes[0].set_ylabel(r"Converted-channel orientation phase / $\pi$")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
show_and_export(fig, "geometric_phase_ramp")

# %% [markdown]
# ## 3. Spatial Fourier orders turn phase gradients into angles
#
# In a periodic vacuum exterior, expand the outgoing field using
# $\exp[i(k_{x,m}x+k_{y,n}y+d k_{z,mn}z)]$, with $d=+1$ for transmission and $d=-1$
# for reflection. At normal incidence,
#
# $$k_{x,m}=\frac{2\pi m}{L_x},\qquad k_{y,n}=\frac{2\pi n}{L_y},\qquad
# k_{z,mn}=\sqrt{k_0^2-k_{x,m}^2-k_{y,n}^2},\qquad k_0=\frac{2\pi}{\lambda_0}.$$
#
# Real positive $k_z$ defines a propagating order; an imaginary $k_z$ defines an evanescent
# harmonic. Here only $n=0$ propagates, and $m=-2,-1,0,1,2$ are open channels. Their signed
# transmission angles satisfy $\sin\alpha_m=m\lambda_0/L_x$. These are discrete beams from
# an infinite periodic array. A continuous angular heat map would falsely suggest an angular
# width unless a finite-aperture model were supplied.
#
# Fourier coefficients use the opposite sign in the projection:
#
# $$\widetilde E_m=\frac1{L_xL_y}\int_{\rm cell}E(x,y)
#                  e^{-i(k_{x,m}x+k_{y,0}y)}\,dx\,dy.$$
#
# Consequently the forward $C_+$ phase progression predicts the $m=+1$ converted component,
# while $C_-$ predicts $m=-1$. Reversing the ramp interchanges these target orders. This sign
# follows from the stated time and spatial Fourier conventions; it is not chosen after
# inspecting a simulation image.
#
# A local model that assigns a uniform Jones matrix $J_j$ to each entire strip of width $p$
# has Fourier coefficient
#
# $$\widetilde J_m^{\rm local}=\frac14\,\operatorname{sinc}(m/4)
#       \sum_{j=0}^{3}J_j e^{-2\pi i m x_j/L_x},\qquad
# \operatorname{sinc}(u)=\frac{\sin(\pi u)}{\pi u}.$$
#
# The finite-strip sinc factor must accompany the four-sample discrete Fourier sum.
# This model uses the stored zero-order transmission of the aligned four-fin array at the
# same grid and recording window. Its primitive cell is one fin of period $p$, so its response
# already includes the fin's fill fraction. Multiplying again by the fin area would count
# that fill fraction twice. This is not a model consisting of four isolated dipoles.
# The piecewise prescribed field is an approximation; its outgoing powers are not guaranteed
# to obey the full Maxwell power balance, especially at large angles.
#
# [Meep's diffraction tutorial](https://meep.readthedocs.io/en/latest/Python_Tutorials/Mode_Decomposition/)
# provides the corresponding propagating-order and power-decomposition context. The present
# driver projects Cartesian Fourier fields and explicitly converts their bases and flux factors.

# %%
order_indices = np.arange(-2, 3)
k0 = 2*np.pi/wavelength
kx = 2*np.pi*order_indices/period[0]
kz = np.sqrt(k0*k0-kx*kx)
angles_deg = np.rad2deg(np.arcsin(kx/k0))
print("Open exterior orders and transmission angles:")
for m, angle in zip(order_indices, angles_deg):
    print(f"  m={m:+d}: angle={angle:.8f} degrees")


def local_fourier_matrices(jones_by_strip, orders):
    jones_by_strip = np.asarray(jones_by_strip, dtype=complex)
    result = []
    for m in orders:
        weights = np.exp(-2j*np.pi*m*centers/period[0])
        result.append(np.sinc(m/4) * np.einsum("j,jab->ab", weights, jones_by_strip)/4)
    return np.asarray(result)

# %% [markdown]
# ## 4. Oblique beams need their own transverse polarization basis
#
# A laboratory pair $(E_x,E_y)$ is sufficient to represent the tangential field on a monitor.
# It is not generally a pair of equal-power transverse beam amplitudes at an oblique angle.
# The outgoing field must also satisfy $\mathbf k\cdot\mathbf E=0$.
#
# For these $n=0$ orders, write $q_x=k_x/k_0$ and $q_z=k_z/k_0>0$. We use the following
# explicitly defined real orthonormal frame for either propagation direction $d$:
#
# $$\widehat{\mathbf k}=(q_x,0,dq_z),\qquad
# \mathbf p=(q_z,0,-dq_x),\qquad \mathbf s=(0,d,0).$$
#
# The identities $\mathbf p\cdot\widehat{\mathbf k}=\mathbf s\cdot\widehat{\mathbf k}=0$
# and $\mathbf p\times\mathbf s=\widehat{\mathbf k}$ fix its orientation. This convention
# varies continuously between negative and positive $m$ without inserting an arbitrary sign
# flip. At forward normal incidence it becomes the laboratory $(x,y)$ basis. At reflected
# normal incidence it is $(x,-y)$; reflected helicity labels must therefore not be confused
# with fixed-laboratory circular labels.
#
# If $E_p=\mathbf p\cdot\mathbf E$ and $E_s=\mathbf s\cdot\mathbf E$, the outward normal
# power in vacuum is proportional to $q_z(|E_p|^2+|E_s|^2)$. With a unit normal-incidence
# input field, define power-normalized amplitudes
#
# $$a_p=\sqrt{q_z}\,E_p=\frac{E_x}{\sqrt{q_z}},\qquad
# a_s=\sqrt{q_z}\,E_s=d\sqrt{q_z}\,E_y.$$
#
# Then $P_m=|a_p|^2+|a_s|^2$ is the order power relative to incident power. In particular,
# $|E_x|^2+|E_y|^2$ is **not** this order power. Omitting the factor is especially consequential
# for the more oblique second orders.
#
# Local helicity states are $\mathbf h_\sigma=(\mathbf p+i\sigma\mathbf s)/\sqrt2$.
# Their power amplitudes are
#
# $$a_+=\frac{a_p-i a_s}{\sqrt2},\qquad a_-=\frac{a_p+i a_s}{\sqrt2}.$$
#
# They satisfy $P_m=|a_+|^2+|a_-|^2$. The sign denotes spin along the beam's own propagation
# direction with our $e^{-i\omega t}$ convention. An oblique field whose tangential pair is
# $(1,-i)/\sqrt2$ is not generally pure negative helicity: the required longitudinal field
# and unequal projection factors matter. We therefore report both spatial routing and
# output-helicity content, rather than identifying a laboratory circular projection with
# the polarization of every diffracted beam.

# %% [markdown]
# ## 5. Reference planes, measured amplitudes, and independent controls
#
# The input columns remain laboratory $x$ and $y$ at the entrance face. For each outgoing
# order, the two output rows are the flux-normalized $(p,s)$ components just defined.
# Thus each order has matrices $R_m,T_m$, not one Jones matrix for all transmitted light.
# For incident $C_\sigma$, the measured amplitudes are $R_m C_\sigma$ and $T_m C_\sigma$.
#
# The phase reference is the physical entrance or exit face. With an exterior monitor gap
# $g$ and device height $h$, the reflected Fourier coefficient divided by the incident front
# reference acquires the factor $\exp[-i(k_{z,m}+k_0)g]$. The transmitted coefficient divided
# by the empty exit reference acquires
# $\exp[i k_0h+i(k_0-k_{z,m})g]$. The incident zero order is subtracted from the front field
# before computing reflection. These order-dependent phase factors generalize notebook 04's
# zero-order formulas and avoid comparing different propagation distances as device phase.
# The extraction assumes outgoing exterior fields after incident subtraction. It does not
# remove a wave reflected back from an imperfect PML; separate boundary controls test that
# approximation. The stored magnetic fields and native flux monitors provide additional
# diagnostics. Finite-grid vacuum dispersion can also differ between diffraction orders.
#
# Three kinds of controls serve different purposes:
#
# - Vacuum and a homogeneous slab check normalization, reference phase, and unwanted-order
#   leakage against analytic solutions.
# - A lamellar grating checks nonzero diffraction orders against an independent Fourier-modal
#   solution. That calibration has period $(2.2,0.55)$, centered ridge width $0.7$, full width
#   in $y$, height $0.2$, and ridge permittivity $2.25$ in vacuum. It is not the four-fin device.
# - The aligned four-fin control checks supercell folding: its smaller primitive period
#   forbids the nonzero propagating orders of the larger cell in the continuum problem.
#
# In the full lossless device, coherent input power balance is tested by the matrix relation
#
# $$\sum_{m\,\mathrm{open}}(R_m^\dagger R_m+T_m^\dagger T_m)=I.$$
#
# A scalar sum for one input polarization is a weaker diagnostic. Even the full matrix
# relation does not by itself establish convergence: complex amplitudes, recording time,
# boundary treatment, and grid dependence require their own checks. The more oblique outgoing
# orders also require a reliable absorbing-boundary calculation.

# %% [markdown]
# ## 6. What will count as a beam-splitting result?
#
# We distinguish three quantities, all with an explicit incident state:
#
# - **Routing efficiency:** total transmitted power in the intended order, divided by incident
#   power. It sums the two outgoing helicities.
# - **Selected-helicity efficiency:** power in the intended order and the selected outgoing
#   helicity, divided by incident power.
# - **Routing purity:** the share of a stated transmitted or helicity-selected power budget
#   that reaches the intended order. A high conditional fraction can coexist with low absolute
#   efficiency, so its denominator must be reported.
#
# A linearly polarized input is a coherent superposition of $C_+$ and $C_-$. If the candidate
# works as intended, its two components favor opposite orders; an unconverted zero-order beam
# and reflected power can remain. The stored scattering matrices allow that coherent input
# to be evaluated directly, without adding polarization intensities by hand.
#
# The following data-analysis sections will compare the three angle sequences, local predictions,
# independently calibrated orders, output polarization, and numerical refinement. Agreement
# is assessed at fixed geometry, wavelength, order basis, and reference planes. Neither a
# familiar geometric-phase formula nor an attractive field image establishes high efficiency
# or numerical convergence on its own.

# %% [markdown]
# ## 7. Read the evidence and reconstruct the measured quantities
#
# Every numerical value below is computed from saved records. The source snapshots record
# the exact driver and order-conversion code used for the runs. We verify their hashes,
# the raw-array artifact hashes, and the recorded Fourier coefficients before using them.
# Recomputing a Fourier projection is an analysis check, not a new Maxwell simulation.
# If the campaign spans an original attempt and a continuation, both manifests and all
# recorded failures are retained. The explicit evidence list must cover every case in the
# original physics plan. Rank counts and resource limits may change; geometry, numerical
# settings, required recording windows, and requested field captures must remain traceable.
# Successful duplicate tags require an explicit artifact choice, so a later run cannot
# silently overwrite the evidence used in the analysis.
#
# A numerical acceptance gate is different from an algebra or provenance check. Failed
# refinement gates remain in the output; the notebook does not assert that the proposed
# device has achieved its design goal. Differences between complex scattering matrices use
# the **largest absolute entry over all open orders and both ports**, not a Frobenius norm.
# Phase differences use the argument of a ratio and are reported only when both compared
# helicity-channel powers exceed the specified threshold.

# %%
import importlib.util
import sys
from IPython.display import Markdown, display


def digest(path):
    path = Path(path)
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    input_hashes[str(path)] = value
    return value


snapshot = Path("campaigns/snapshots/diffraction_v2")
driver_hash = digest(snapshot / "fdtd_diffraction.py")
diffraction_hash = digest(snapshot / "diffraction.py")
module_spec = importlib.util.spec_from_file_location("notebook05_frozen_diffraction", snapshot / "diffraction.py")
df = importlib.util.module_from_spec(module_spec)
sys.modules[module_spec.name] = df
module_spec.loader.exec_module(df)
orders = df.propagating_orders(period, wavelength)
check("propagating-order enumeration", [order.mx for order in orders]-order_indices)
check("all open orders have zero y index", [order.my for order in orders], 0)
zero_index = list(order_indices).index(0)
basis_circular = np.column_stack((circular(1), circular(-1)))
check("circular basis is unitary", basis_circular.conj().T @ basis_circular-np.eye(2))


def flux_from_tangential(matrices, direction):
    """Vacuum n=0 conversion, derived in section 4; incident columns unchanged."""
    result = np.asarray(matrices, complex).copy()
    qz = kz/k0
    result[:, 0, :] /= np.sqrt(qz)[:, None]
    result[:, 1, :] *= direction*np.sqrt(qz)[:, None]
    return result


def matrix_difference(left, right):
    return float(max(np.max(abs(a-b)) for a, b in zip(left, right)))


def helicity_matrix(matrix):
    return basis_circular.conj().T @ matrix @ basis_circular


def phase_difference(left, right, minimum_power):
    phases, count = [], 0
    for a, b in zip(left, right):
        ah, bh = helicity_matrix(a), helicity_matrix(b)
        mask = (abs(ah)**2 >= minimum_power) & (abs(bh)**2 >= minimum_power)
        if np.any(mask):
            phases.extend(abs(np.angle(ah[mask]*bh[mask].conj())).tolist())
            count += int(np.sum(mask))
    return (float(max(phases)) if phases else None), count


def scattering(record, window=None):
    checkpoint = (record["checkpoints"][-1] if window is None else
                  next(row for row in record["checkpoints"] if row["after_sources"] == window))
    return tuple(decode(checkpoint[port]) for port in ("reflection", "transmission"))


# Campaign sources are an explicit evidence list, never a glob that silently discovers
# substitutes. Add a retained continuation only after its final path/status is confirmed.
campaign_sources = [
    dict(directory="results/diffraction_controls", plan="campaigns/diffraction_controls_plan.json",
         scope="calibration", final_statuses=["complete"]),
    dict(directory="results/diffraction_extension", plan="campaigns/diffraction_extension_plan.json",
         scope="pilot_and_calibration", final_statuses=["complete"]),
    dict(directory="results/diffraction_devices", plan="campaigns/diffraction_devices_plan.json",
         scope="main", final_statuses=["continued_after_allocation_probe"]),
    dict(directory="results/diffraction_devices_continuation", plan="campaigns/diffraction_devices_continuation_plan.json",
         scope="main", final_statuses=["complete"]),
    dict(directory="results/diffraction_corner_fields", plan="campaigns/diffraction_corner_fields_plan.json",
         scope="retained_launcher_failure", final_statuses=["failed_jobs_retained"]),
    dict(directory="results/diffraction_corner_fields_retry", plan="campaigns/diffraction_corner_fields_plan.json",
         scope="corner_diagnostic", final_statuses=["complete"]),
    dict(directory="results/diffraction_partition_check", plan="campaigns/diffraction_partition_plan.json",
         scope="partition_diagnostic", final_statuses=["complete"]),
]
# If two successful attempts share a tag, name the chosen JSON path here explicitly.
record_selection = {}
main_plan = read_record("campaigns/diffraction_devices_plan.json")
required_main_jobs = {job["tag"]: job for job in main_plan["jobs"]}
driver_defaults = dict(resolution=40, wavelength=1., pml=1., gap=.6,
                       padding=.4, courant=.5, frequency_width=.5)


def planned_settings(job):
    return {key: job.get(key, value) for key, value in driver_defaults.items()}


records, artifacts, record_paths, record_scopes = {}, {}, {}, {}
manifests, campaign_driver_hashes, successful_candidates = {}, {}, {}
artifact_provenance = []
flux_diagnostics = []
runner_sources = {digest(path): path for path in (
    "campaigns/snapshots/diffraction_mpi_runner_v1.py", "campaigns/run_diffraction_mpi.py",
    "campaigns/run_diffraction.py")}
for source in campaign_sources:
    directory = Path(source["directory"])
    folder = directory.name
    manifest = read_record(directory / "manifest.json")
    manifests[folder] = manifest
    plan_path = Path(source["plan"])
    stored_plan = read_record(plan_path)
    check(f"manifest matches stored plan: {folder}", int(manifest["plan"] != stored_plan), 0)
    if "plan_sha256" in manifest:
        check(f"stored plan digest: {folder}", int(manifest["plan_sha256"] != input_hashes[str(plan_path)]), 0)
    manifest_driver_hash = digest(manifest["plan"]["driver"])
    manifest_helper_hash = digest(Path(manifest["plan"]["driver"]).with_name("diffraction.py"))
    campaign_driver_hashes[folder] = manifest_driver_hash
    check(f"common conversion helper: {folder}", int(manifest_helper_hash != diffraction_hash), 0)
    check(f"declared final campaign state: {folder}", int(manifest["status"] not in source["final_statuses"]), 0)
    declared_driver_hash = manifest.get("driver_sha256", manifest.get("source_sha256"))
    check(f"campaign driver snapshot: {folder}", int(declared_driver_hash != manifest_driver_hash), 0)
    if "runner_sha256" in manifest:
        check(f"retained dispatcher source: {folder}", int(manifest["runner_sha256"] not in runner_sources), 0)
    jobs = {job["tag"]: job for job in manifest["plan"]["jobs"]}
    check(f"unique planned tags: {folder}", len(jobs)-len(manifest["plan"]["jobs"]), 0)
    if source["scope"] == "main":
        check(f"continuation has only planned physics cases: {folder}", int(not set(jobs) <= set(required_main_jobs)), 0)
        if "targets" in manifest["plan"]:
            check(f"unchanged numerical targets: {folder}", int(manifest["plan"]["targets"] != main_plan["targets"]), 0)
        for tag, job in jobs.items():
            required = required_main_jobs[tag]
            check(f"planned numerical settings retained: {folder}/{tag}",
                  int(planned_settings(job) != planned_settings(required)), 0)
            check(f"planned device retained: {folder}/{tag}", int(job["device"] != required["device"]), 0)
            check(f"planned translation retained: {folder}/{tag}",
                  [job.get(key, 0.)-required.get(key, 0.) for key in ("shift_x", "shift_y")], 0)
            check(f"required windows retained: {folder}/{tag}",
                  int(not set(required["windows"]) <= set(job["windows"])), 0)
            check(f"required field capture retained: {folder}/{tag}",
                  int(required.get("capture", False) and not job.get("capture", False)), 0)
    for completed in manifest["completed"]:
        tag = completed["tag"]
        check(f"attempt belongs to declared plan: {folder}/{tag}", int(tag not in jobs), 0)
        if completed.get("returncode") != 0 or completed.get("error"):
            print(f"Retained unsuccessful attempt: {folder}/{tag}, return code {completed.get('returncode')}, "
                  f"error {completed.get('error')}")
            continue
        first_check_index = len(checks)
        job = jobs[tag]
        check(f"successful recorded process: {tag}", completed["returncode"], 0)
        verified = completed.get("source_verified", completed.get("source_and_binding_verified", False))
        check(f"dispatcher verified source: {tag}", int(not verified), 0)
        path = directory / f"{tag}.json"
        record = read_record(path)
        check(f"dispatcher output digest: {tag}", int(input_hashes[str(path)] != completed["output_sha256"]), 0)
        check(f"executed driver digest: {tag}", int(record["provenance"]["driver_sha256"] != manifest_driver_hash), 0)
        check(f"executed conversion digest: {tag}", int(record["provenance"]["diffraction_sha256"] != diffraction_hash), 0)
        check(f"double-precision engine: {tag}", int(record["provenance"]["single_precision"]), 0)
        check(f"actual numerical settings match execution plan: {folder}/{tag}",
              int(record["settings"] != planned_settings(job)), 0)
        check(f"actual device matches execution plan: {folder}/{tag}", int(record["device"]["name"] != job["device"]), 0)
        check(f"actual windows match execution plan: {folder}/{tag}", int(record["recording_windows"] != job["windows"]), 0)
        check(f"all declared windows have checkpoints: {folder}/{tag}",
              int([row["after_sources"] for row in record["checkpoints"]] != job["windows"]), 0)
        check(f"actual field capture matches execution plan: {folder}/{tag}",
              int(record["field_slices_captured"] != job.get("capture", False)), 0)
        check(f"declared exterior orders: {tag}", np.array(
            [[item[key] for key in ("mx", "my", "kx", "ky", "kz", "k0")] for item in record["orders"]])-
            np.array([list(order) for order in orders]))
        check(f"declared period: {tag}", np.array(record["device"]["period"])-period)
        check(f"declared wavelength: {tag}", record["settings"]["wavelength"]-wavelength)
        device_name = record["device"]["name"]
        blocks = record["device"]["blocks"]
        if device_name in ("forward", "reverse", "aligned"):
            check(f"four-fin block count: {tag}", len(blocks)-4, 0)
            check(f"four-fin bounding height: {tag}", record["device"]["height"]-height)
            orientation = angles[{"forward": "Forward ramp", "reverse": "Reverse ramp", "aligned": "Aligned control"}[device_name]]
            shift = np.array([job.get("shift_x", 0.), job.get("shift_y", 0.)])
            for j, block in enumerate(blocks):
                check(f"fin dimensions: {tag}/{j}", np.array(block["size"])-fin_size)
                check(f"fin material: {tag}/{j}", block["epsilon"]-fin_epsilon)
                check(f"fin orientation: {tag}/{j}", block["angle_deg"]-orientation[j])
                check(f"fin center: {tag}/{j}", np.array(block["center"])-[centers[j]+shift[0], shift[1], 0.])
        else:
            check(f"calibration bounding height: {tag}", record["device"]["height"]-.2)
            check(f"calibration block count: {tag}", len(blocks)-(0 if device_name == "vacuum" else 1), 0)
            if blocks:
                block = blocks[0]
                expected_size = [.7, period[1], .2] if device_name == "grating" else [*period, .2]
                check(f"calibration dimensions: {tag}", np.array(block["size"])-expected_size)
                check(f"calibration material: {tag}", block["epsilon"]-2.25)
                check(f"calibration center: {tag}", block["center"])
                check(f"calibration angle: {tag}", block["angle_deg"])
                flag = "infinite_y" if device_name == "grating" else "infinite_xy"
                check(f"calibration invariant directions: {tag}", int(not block.get(flag, False)), 0)
        artifact_path = directory / record["artifact"]["npz"]
        check(f"raw-array digest: {tag}", int(digest(artifact_path) != record["artifact"]["sha256"]), 0)
        with np.load(artifact_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        for key, description in record["artifact"]["arrays"].items():
            check(f"array metadata: {tag}/{key}", int(
                list(arrays[key].shape) != description["shape"] or
                str(arrays[key].dtype) != description["dtype"] or
                not np.isfinite(arrays[key]).all()), 0)
        for checkpoint in record["checkpoints"]:
            window = checkpoint["after_sources"]
            coefficients = decode(checkpoint["coefficients"])
            for j in range(2):
                for side_index, side in enumerate(("front", "back")):
                    prefix = f"input{j}_{side}_window{window:g}"
                    reconstructed = df.fourier_project(
                        arrays[prefix+"_fields"], arrays[prefix+"_x"], arrays[prefix+"_y"],
                        arrays[prefix+"_w"], orders)
                    check(f"Fourier reconstruction: {tag}, window {window:g}, {side}, input {j}",
                          reconstructed-coefficients[side_index, :, :, j])
            recovered = df.face_scattering(coefficients[0], coefficients[1],
                decode(checkpoint["reference_fields"]), orders,
                record["device"]["height"], record["settings"]["gap"])
            saved = scattering(record, window)
            check(f"face scattering reconstruction: {tag}, window {window:g}", matrix_difference(recovered, saved))
            r, t = saved
            gram = sum(a.conj().T @ a for a in r) + sum(a.conj().T @ a for a in t)
            check(f"lossless diagnostic identity: {tag}, window {window:g}",
                  np.linalg.norm(gram-np.eye(2), 2)-checkpoint["lossless_matrix_defect"])
            for port, matrix in (("reflected", r), ("transmitted", t)):
                check(f"power diagnostic identity: {tag}, window {window:g}, {port}",
                      np.sum(abs(matrix)**2, axis=(0, 1))-checkpoint[port+"_power_per_input"])
                check(f"helicity preserves power: {tag}, window {window:g}, {port}",
                      np.sum(abs(helicity_matrix(matrix))**2, axis=1)-
                      np.sum(abs(matrix @ basis_circular)**2, axis=1))
            incident_flux = np.array(checkpoint["reference_flux"])
            net_flux = np.array(checkpoint["device_net_flux"])
            native_r, native_t = 1-net_flux[0]/incident_flux[0], net_flux[1]/incident_flux[1]
            modal_r, modal_t = np.sum(abs(r)**2, axis=(0, 1)), np.sum(abs(t)**2, axis=(0, 1))
            difference = float(max(np.max(abs(native_r-modal_r)), np.max(abs(native_t-modal_t))))
            check(f"native reflected-flux identity: {tag}, window {window:g}",
                  native_r-checkpoint["flux_reflected_power_per_input"])
            check(f"native transmitted-flux identity: {tag}, window {window:g}",
                  native_t-checkpoint["flux_transmitted_power_per_input"])
            check(f"native / modal discrepancy identity: {tag}, window {window:g}",
                  difference-checkpoint["max_flux_amplitude_difference"])
            flux_diagnostics.append(dict(tag=tag, device=device_name,
                record_path=str(path),
                resolution=record["settings"]["resolution"], window=window,
                native_modal_power_difference=difference,
                lossless_matrix_defect=checkpoint["lossless_matrix_defect"]))
        successful_candidates.setdefault(tag, []).append(dict(
            path=str(path), record=record, arrays=arrays, scope=source["scope"], manifest=folder))
        artifact_provenance.append(dict(tag=tag, path=str(path), manifest=folder, scope=source["scope"],
            first_check_index=first_check_index, checks_count=len(checks)-first_check_index))

for tag, candidates in successful_candidates.items():
    if len(candidates) == 1 and tag not in record_selection:
        selected = candidates[0]
    else:
        check(f"explicit choice among successful attempts: {tag}", int(tag not in record_selection), 0)
        matching = [candidate for candidate in candidates if candidate["path"] == record_selection[tag]]
        check(f"chosen successful artifact exists: {tag}", len(matching)-1, 0)
        selected = matching[0]
    records[tag], artifacts[tag] = selected["record"], selected["arrays"]
    record_paths[tag], record_scopes[tag] = selected["path"], selected["scope"]
check("every explicit artifact selection is used", int(not set(record_selection) <= set(records)), 0)
successful_main_tags = {tag for tag in records if record_scopes[tag] == "main"}
missing_main_tags = sorted(set(required_main_jobs)-successful_main_tags)
check("original planned physics covered by successful original / continuation union", len(missing_main_tags), 0)
all_artifact_flux_diagnostics = flux_diagnostics
flux_diagnostics = [row for row in flux_diagnostics if row["record_path"] == record_paths[row["tag"]]]
coverage = dict(required_tags=sorted(required_main_jobs), successful_tags=sorted(successful_main_tags),
                missing_tags=missing_main_tags, selected_records={tag: record_paths[tag] for tag in sorted(successful_main_tags)})
retirement = read_record("results/diffraction_devices/scheduler_retirement.json")
scheduler_hold = read_record("results/diffraction_devices/scheduler_hold.json")
retained_manifest = read_record("results/diffraction_devices/manifest_before_retirement.json")
check("retained pre-retirement manifest digest", int(retirement["manifest_before_sha256"] !=
      input_hashes["results/diffraction_devices/manifest_before_retirement.json"]), 0)
check("externally reconciled MPI child exit status", retirement["decoded_exit_status"], 0)
check("reconciled grating r80 result digest", int(retirement["result_sha256"] !=
      digest(record_paths["grating_r80"])), 0)
reconciled_npz = Path(record_paths["grating_r80"]).with_name(records["grating_r80"]["artifact"]["npz"])
check("reconciled grating r80 raw-field digest", int(retirement["npz_sha256"] != digest(reconciled_npz)), 0)
check("retirement links the continuation plan", int(retirement["continuation_plan_sha256"] !=
      digest("campaigns/diffraction_devices_continuation_plan.json")), 0)

targets = main_plan["targets"]
amplitude_target = targets["max_complex_amplitude_error"]
phase_target = targets["phase_error_rad"]
phase_minimum_power = targets["phase_minimum_power"]
control_target = targets["boundary_time_change"]
print(f"Verified {len(artifact_provenance)} successful artifacts; selected {len(records)} case records.")
print(f"Original main-plan coverage: {len(successful_main_tags)}/{len(required_main_jobs)} successful cases; no simulations launched.")
print("Predeclared targets:", targets)

# %% [markdown]
# ## 8. Check nonzero orders against a separate Maxwell method
#
# The lamellar calibration uses a Fourier-modal solver: it expands the transverse periodic
# material and field in Fourier harmonics and propagates the resulting Maxwell modes through
# the layer. Its analytic coefficients describe the rectangular ridge directly. This is
# independent of the Yee grid and time stepping used by FDTD.
#
# A stable Fourier truncation is still a numerical approximation. The saved reference includes
# even and odd inverse-rule truncation ladders, a slower alternate factorization, scalar-to-vector
# reduction checks, and analytic vacuum/slab controls. We retain the alternate family's earlier
# failed comparisons. Agreement of the final finite families is evidence of stability, not a
# rigorous continuum error bound. These reference differences use **tangential electric-field
# entries**; FDTD comparisons below first convert to the common **flux-normalized** basis.
#
# A separate slab ladder exploits exact transverse invariance to run the same Meep engine
# in one dimension. Its complex fields and amplitudes agree with the actual 3D slab controls
# at resolutions 20 and 40. The finer slab point is a **1D reduction**, not a new 3D simulation
# or a validation of patterned-device resolution. Its independent reference is the analytic
# Fresnel solution for the present slab, with permittivity 2.25 and thickness 0.2.
#
# The initial grating runs used relative source bandwidth 0.5. Their extended recording
# windows did not satisfy the temporal target. A separate bandwidth-0.2 control tested
# windows 40 and 80 before the main device campaign was defined. The main baselines therefore
# use bandwidth 0.2 and window 80. The broad-pulse failures remain in the tables and gates;
# they are not silently replaced. The coarse resolution-20 device pilots remain archived
# and checked for provenance, but are excluded from the main 40/60/80 refinement family
# because their source settings differ.
# A stated post-source window $W$ means $W\lambda_0/c$ after the source pulse ends.
# The DFT accumulator also includes the pulse itself, so $W$ is not its total accumulation
# duration; changing pulse bandwidth also changes that earlier portion of the run.

# %%
reference = read_record("results/diffraction_reference/reference.json")
reference_extension = read_record("results/diffraction_reference/extension.json")
reference_cases = {row["id"]: row for row in reference["cases"] + reference_extension["cases"]}
for owner, source_map in (("initial", reference["source_hashes"]), ("extension", reference_extension["source_hashes"])):
    for path, value in source_map.items():
        check(f"FMM source digest: {owner}/{path}", int(digest(path) != value), 0)
reference_id = reference["selected_reference_id"]
reference_row = reference_cases[reference_id]
for key, value in dict(period_x=period[0], period_y=period[1], width_x=.7, width_y=period[1],
                       depth=.2, eps_in=2.25, eps_out=1., eps_cover=1., eps_substrate=1.,
                       wavelength=wavelength, incidence_kx=0., incidence_ky=0., ridge_center_x=0.).items():
    check(f"FMM calibration geometry binding: {key}", reference_row["geometry"][key]-value)
reference_rt = tuple(flux_from_tangential(decode(reference_row[port]), direction)
                     for port, direction in (("reflection", -1), ("transmission", 1)))
for row in reference["controls"]:
    actual = tuple(decode(row[port]) for port in ("reflection", "transmission"))
    analytic = tuple(decode(row["analytic_control"][port]) for port in ("reflection", "transmission"))
    check(f"independent FMM analytic control: {row['id']}", matrix_difference(actual, analytic),
          row["analytic_control"]["target"])
for port, matrix in zip(("reflection", "transmission"), reference_rt):
    grams = np.array([a.conj().T @ a for a in matrix])
    check(f"FMM tangential-to-flux normalization: {port}", grams-decode(reference_row["power_grams"][port]))
reference_history = []
for family in ("even_ladder", "odd_ladder", "alternate_ladder", "final_family_comparisons", "crossed_reduction_checks"):
    reference_history.extend(dict(family=family, **row) for row in reference["convergence"][family])
reference_history.extend(dict(family="extended_alternate", **row) for row in reference_extension["comparisons"])
for family in ("even_ladder", "odd_ladder"):
    row = reference["convergence"][family][-1]
    gate(f"FMM final {family}", row["maximum_tangential_amplitude_change"], row["amplitude_target"], "reference")
row = reference_extension["comparisons"][-1]
gate("FMM final alternate-factorization comparison", row["maximum_tangential_amplitude_change"],
     row["amplitude_target"], "reference")


def scalar_slab(n, thickness):
    phase = 2*np.pi*n*thickness/wavelength
    rho = (1-n)/(1+n)
    denominator = 1-rho*rho*np.exp(2j*phase)
    return rho*(1-np.exp(2j*phase))/denominator, (1-rho*rho)*np.exp(1j*phase)/denominator


control_rows = []
for tag, record in records.items():
    device_name = record["device"]["name"]
    if device_name not in ("vacuum", "slab", "grating"):
        continue
    if device_name == "grating":
        analytic = reference_rt
    else:
        scalar_r, scalar_t = ((0j, np.exp(1j*k0*record["device"]["height"])) if device_name == "vacuum"
                              else scalar_slab(1.5, record["device"]["height"]))
        r, t = np.zeros((5, 2, 2), complex), np.zeros((5, 2, 2), complex)
        r[zero_index] = scalar_r*np.diag([1., -1.])
        t[zero_index] = scalar_t*np.eye(2)
        analytic = r, t
    for checkpoint in record["checkpoints"]:
        window = checkpoint["after_sources"]
        actual = scattering(record, window)
        error = matrix_difference(actual, analytic)
        phase_error, channels = phase_difference(actual, analytic, phase_minimum_power)
        row = dict(tag=tag, device=device_name, resolution=record["settings"]["resolution"],
                   window=window, frequency_width=record["settings"]["frequency_width"],
                   amplitude_error=error, phase_error_rad=phase_error,
                   phase_channels=channels, lossless_matrix_defect=checkpoint["lossless_matrix_defect"],
                   native_flux_difference=checkpoint["max_flux_amplitude_difference"])
        control_rows.append(row)
        gate(f"{tag}, window {window:g}: reference amplitude", error, amplitude_target, "calibration")
        gate(f"{tag}, window {window:g}: reference phase", phase_error, phase_target, "calibration",
             qualified_channels=channels)

slab_control = read_record("results/diffraction_slab_control.json")
check("reduced slab geometry matches actual 3D control",
      int(slab_control["device"] != records["slab_r40"]["device"]), 0)
for group in ("source_sha256", "input_sha256"):
    for path, value in slab_control["provenance"][group].items():
        check(f"reduced slab {group}: {path}", int(digest(path) != value), 0)
for row in slab_control["cases"]:
    resolution = row["resolution"]
    actual = tuple(decode(row[port]) for port in ("reflection", "transmission"))
    if "one_d_three_d_comparison" in row:
        difference = matrix_difference(actual, scattering(records[f"slab_r{resolution}"], row["after_sources"]))
        check(f"slab 1D / 3D reduction, r{resolution}", difference,
              slab_control["targets"]["one_d_three_d_absolute_tolerance"])
    exact = tuple(decode(slab_control["exact_"+port]) for port in ("reflection", "transmission"))
    error = matrix_difference(tuple(matrix[zero_index] for matrix in actual), exact)
    check(f"reduced slab analytic error identity, r{resolution}", error-row["max_complex_amplitude_error"])
final_slab = slab_control["cases"][-1]
gate("Verified slab reduction: finest analytic amplitude", final_slab["max_complex_amplitude_error"], amplitude_target, "calibration")
gate("Verified slab reduction: finest analytic phase", final_slab["max_phase_error_rad"], phase_target, "calibration")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for family, label in (("even_ladder", "Inverse rule, even"), ("odd_ladder", "Inverse rule, odd")):
    rows = reference["convergence"][family]
    axes[0].loglog([reference_cases[r["right"]]["Mx"] for r in rows],
                   [r["maximum_tangential_amplitude_change"] for r in rows], "o-", label=label)
alternate = [reference["convergence"]["final_family_comparisons"][-1]] + reference_extension["comparisons"]
axes[0].loglog([reference_cases[r["right"]]["Mx"] for r in alternate],
               [r["maximum_tangential_amplitude_change"] for r in alternate], "s-", label="Alternate vs reference")
axes[0].axhline(reference["convergence"]["target"], color="#777777", linestyle=":", label="Successive target")
axes[0].axhline(reference["convergence"]["alternate_formulation_target"], color="#333333", linestyle="--", label="Alternate target")
axes[0].set(xlabel="Fourier truncation M", ylabel="Max tangential amplitude change",
            title="Independent grating reference")
axes[0].set_xticks([16, 32, 64, 128, 256], [16, 32, 64, 128, 256])
axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0].legend(fontsize=8)
for device_name, bandwidth, window, label in (
        ("slab", .5, 40, "3D slab: window 40"),
        ("grating", .2, 80, "Grating: narrow pulse, window 80")):
    rows = [row for row in control_rows if row["device"] == device_name and
            row["window"] == window and row["frequency_width"] == bandwidth]
    rows.sort(key=lambda row: row["resolution"])
    axes[1].semilogy([r["resolution"] for r in rows], [r["amplitude_error"] for r in rows], "o-", label=label)
axes[1].semilogy([row["resolution"] for row in slab_control["cases"]],
                 [row["max_complex_amplitude_error"] for row in slab_control["cases"]],
                 "x:", color="#13856d", label="Slab: verified 1D reduction")
early = [row for row in control_rows if row["device"] == "grating" and row["window"] == 40 and
         row["tag"] in ("grating_r20", "grating_r40")]
axes[1].semilogy([row["resolution"] for row in early], [row["amplitude_error"] for row in early],
                 "s:", color="#999999", label="Grating: initial broad pulse")
axes[1].axhline(amplitude_target, color="#333333", linestyle="--", label="FDTD target")
axes[1].set(xlabel=r"FDTD grid points per $\lambda_0$", ylabel="Max flux-amplitude error",
            title="FDTD against analytic / FMM controls")
axes[1].legend(fontsize=8, loc="upper right")
fig.supxlabel("The panels use different amplitude bases; their error scales are explicitly labeled.", fontsize=9)
show_and_export(fig, "independent_controls")

# %% [markdown]
# ## 9. Compare actual diffraction with the local phase-ramp model
#
# We now use the aligned array's stored $m=0$ transmission at the **same resolution and
# recording window** as the device being compared. Rotating this matrix for each strip is
# a stated local hypothesis. It carries the measured complex transmission and reflection;
# it is not replaced by a perfect half-wave plate. The strip Fourier coefficients are then
# completed into transverse outgoing vacuum fields and converted to the same power basis
# as the full-wave result.
#
# This completion is kinematically consistent for each outgoing plane wave, but a prescribed
# field distribution is not a solution of the coupled Maxwell boundary-value problem.
# Its summed outgoing power can exceed one. We report that outcome if it occurs and do not
# normalize it away. Differences from FDTD can include this approximation, lattice response,
# mutual interactions, and finite numerical error; they cannot be attributed to one cause
# without additional controlled comparisons.

# %%
import re

devices = ("forward", "reverse", "aligned")
device_labels = {"forward": "Forward ramp", "reverse": "Reverse ramp", "aligned": "Aligned control"}
groups = {device: sorted([tag for tag in records if re.fullmatch(device+r"_r\d+", tag) and
                         record_scopes[tag] == "main"],
                        key=lambda tag: records[tag]["settings"]["resolution"])
          for device in devices}
common_resolutions = set.intersection(*[
    {records[tag]["settings"]["resolution"] for tag in groups[device]} for device in devices])
selected_resolution = max(common_resolutions)
selected_window = 80
selected_tags = {device: f"{device}_r{selected_resolution}" for device in devices}
local_predictions, measured_outputs = {}, {}


def local_prediction(aligned_record, device, window):
    r0, t0 = scattering(aligned_record, window)
    # The reflected zero-order p,s rows are x,-y. Recover lab x,y before rotating.
    r0_lab = np.diag([1., -1.]) @ r0[zero_index]
    t0_lab = t0[zero_index]
    matrices = []
    for base, direction in ((r0_lab, -1), (t0_lab, 1)):
        strips = np.array([rotation(np.deg2rad(theta)) @ base @ rotation(np.deg2rad(theta)).T
                           for theta in angles[device_labels[device]]])
        matrices.append(flux_from_tangential(local_fourier_matrices(strips, order_indices), direction))
    return tuple(matrices)


def state_observables(rt, sigma, desired_order):
    r, t = rt
    reflected = r @ circular(sigma)
    transmitted = t @ circular(sigma)
    hp = np.einsum("ab,mb->ma", basis_circular.conj().T, transmitted)
    reflected_power = np.sum(abs(reflected)**2, axis=1)
    transmitted_power = np.sum(abs(transmitted)**2, axis=1)
    helicity_power = abs(hp)**2
    desired_index = list(order_indices).index(desired_order)
    converted_index = 1 if sigma == 1 else 0
    selected = float(helicity_power[desired_index, converted_index])
    total_t = float(np.sum(transmitted_power))
    selected_budget = float(np.sum(helicity_power[:, converted_index]))
    return dict(input_sigma=sigma, desired_order=desired_order,
                reflection_by_order=reflected_power.tolist(), transmission_by_order=transmitted_power.tolist(),
                transmitted_helicity_power=helicity_power.tolist(),
                total_reflected=float(np.sum(reflected_power)), total_transmitted=total_t,
                outgoing_power=float(np.sum(reflected_power)+total_t),
                routing_efficiency=float(transmitted_power[desired_index]),
                selected_helicity_efficiency=selected,
                routing_purity_of_transmission=float(transmitted_power[desired_index]/total_t) if total_t > 0 else None,
                routing_purity_of_selected_helicity=selected/selected_budget if selected_budget > 0 else None)


for device, tags in groups.items():
    for tag in tags:
        record = records[tag]
        resolution = record["settings"]["resolution"]
        aligned_tag = f"aligned_r{resolution}"
        for checkpoint in record["checkpoints"]:
            window = checkpoint["after_sources"]
            row_key = f"{tag}/window{window:g}"
            actual = scattering(record, window)
            measured_outputs[row_key] = [state_observables(actual, sigma,
                0 if device == "aligned" else sigma*(1 if device == "forward" else -1)) for sigma in (1, -1)]
            if aligned_tag in records and window in records[aligned_tag]["recording_windows"]:
                local = local_prediction(records[aligned_tag], device, window)
                local_predictions[row_key] = dict(
                    aligned_reference=aligned_tag, reflection=encode(local[0]), transmission=encode(local[1]),
                    observables=[state_observables(local, sigma,
                        0 if device == "aligned" else sigma*(1 if device == "forward" else -1)) for sigma in (1, -1)],
                    maximum_complex_difference=matrix_difference(actual, local))

print(f"Primary comparison: resolution {selected_resolution}, post-source recording window {selected_window}.")
table = ["| Pattern / input | Desired order | Routing efficiency | Selected-helicity efficiency | Routing / all transmitted | Total R + T |",
         "|---|---:|---:|---:|---:|---:|"]
for device in ("forward", "reverse"):
    key = f"{selected_tags[device]}/window{selected_window:g}"
    for row in measured_outputs[key]:
        table.append(f"| {device_labels[device]} / C{'+' if row['input_sigma'] == 1 else '−'} | "
                     f"{row['desired_order']:+d} | {row['routing_efficiency']:.6f} | "
                     f"{row['selected_helicity_efficiency']:.6f} | "
                     f"{row['routing_purity_of_transmission']:.6f} | {row['outgoing_power']:.6f} |")
display(Markdown("\n".join(table)))
print("Local-model outgoing powers, without renormalization:")
for device in devices:
    key = f"{selected_tags[device]}/window{selected_window:g}"
    print(device_labels[device], [row["outgoing_power"] for row in local_predictions[key]["observables"]])

linear_outputs = {}
for device, tag in selected_tags.items():
    r, t = scattering(records[tag], selected_window)
    coherent_h = (t @ circular(1)+t @ circular(-1))/np.sqrt(2)
    check(f"coherent horizontal input reconstruction: {device}", coherent_h-t[:, :, 0])
    linear_outputs[device] = dict(
        input="horizontal laboratory x", transmission_by_order=np.sum(abs(coherent_h)**2, axis=1).tolist(),
        reflection_by_order=np.sum(abs(r[:, :, 0])**2, axis=1).tolist())
print("Horizontal-input transmitted powers, evaluated as a coherent field superposition:")
for device, row in linear_outputs.items():
    print(device_labels[device], row["transmission_by_order"])

spectrum_maximum = max(
    max(row["transmission_by_order"])
    for device in devices
    for row in (measured_outputs[f"{selected_tags[device]}/window{selected_window:g}"] +
                local_predictions[f"{selected_tags[device]}/window{selected_window:g}"]["observables"]))
spectrum_upper_limit = max(1.10, 1.12*spectrum_maximum)
fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, sharey=True)
helicity_colors = ("#2369b4", "#d65d34")
for row_index, device in enumerate(devices):
    key = f"{selected_tags[device]}/window{selected_window:g}"
    for col, sigma in enumerate((1, -1)):
        ax = axes[row_index, col]
        actual = measured_outputs[key][col]
        powers = np.array(actual["transmitted_helicity_power"])
        local = local_predictions[key]["observables"][col]
        ax.bar(order_indices, powers[:, 0], .58, color=helicity_colors[0], label="Output helicity +")
        ax.bar(order_indices, powers[:, 1], .58, bottom=powers[:, 0], color=helicity_colors[1], label="Output helicity −")
        ax.scatter(order_indices, local["transmission_by_order"], marker="D", s=42,
                   facecolor="none", edgecolor="#222222", linewidth=1.3, zorder=4, clip_on=False,
                   label="Local model: total")
        labeled_orders = [0] if device == "aligned" else [0, actual["desired_order"]]
        for order in labeled_orders:
            index = list(order_indices).index(order)
            power = actual["transmission_by_order"][index]
            ax.annotate(f"{100*power:.2f}%", (order, power), xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8)
        ax.set(title=f"{device_labels[device]} · incident C{'+' if sigma == 1 else '−'}", xticks=order_indices)
        ax.set_ylim(0, spectrum_upper_limit)
        if spectrum_upper_limit == 1.10:
            ax.set_yticks(np.arange(0., 1.01, .2))
        if col == 0:
            ax.set_ylabel("Transmitted / incident power")
        if row_index == 2:
            ax.set_xlabel("Diffraction order m")
        if row_index == 0:
            top = ax.secondary_xaxis("top")
            top.set_xticks(order_indices, [f"{v:+.1f}°" if v != 0 else "0°" for v in angles_deg])
            top.set_xlabel("Transmission angle")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=9)
fig.suptitle(f"Stored 3D Maxwell fields · resolution {selected_resolution}, window {selected_window}")
show_and_export(fig, "order_power_spectra")

# %% [markdown]
# The stacked bars are powers in outgoing **local helicity** states, not fixed laboratory
# circular projections. A large zero-order bar means light remains in the undeflected beam.
# The empty diamonds mark the local model's total order power. Neither the model nor the
# simulation is rescaled to make the intended order look efficient.
#
# To see the polarization separately from brightness, define the normalized local Stokes
# parameter $s_3=(P_+-P_-)/(P_++P_-)$. The values $+1$ and $-1$ indicate pure helicity;
# zero indicates equal helicity powers, including linear polarization. It does not determine
# the linear-polarization azimuth by itself. The following plot uses marker area proportional to
# order power and omits polarization ratios for orders below the stated power threshold.

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey=True)
helicity_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "helicity", [helicity_colors[1], "#fcfcfb", helicity_colors[0]])
for row_index, device in enumerate(("forward", "reverse")):
    key = f"{selected_tags[device]}/window{selected_window:g}"
    for col, sigma in enumerate((1, -1)):
        row = measured_outputs[key][col]
        powers = np.array(row["transmitted_helicity_power"])
        total = powers.sum(axis=1)
        mask = total >= phase_minimum_power
        contrast = np.divide(powers[:, 0]-powers[:, 1], total, out=np.zeros_like(total), where=total > 0)
        ax = axes[row_index, col]
        ax.axhline(0, color="#777777", linewidth=.8)
        ax.scatter(angles_deg[mask], contrast[mask], s=900*total[mask], c=contrast[mask],
                   cmap=helicity_cmap, vmin=-1, vmax=1, edgecolors="#333333", linewidth=.7)
        ax.set(title=f"{device_labels[device]} · incident C{'+' if sigma == 1 else '−'}",
               ylim=(-1.25, 1.25), xlim=(angles_deg[0]-6, angles_deg[-1]+6),
               yticks=[-1, 0, 1], xticks=angles_deg,
               xticklabels=[f"{value:+.1f}" if value else "0" for value in angles_deg])
        if col == 0:
            ax.set_ylabel(r"Local helicity contrast $s_3$")
        if row_index == 1:
            ax.set_xlabel("Transmission angle (degrees)")
legend_handles = [plt.scatter([], [], s=900*power, color="#aaaaaa", edgecolors="#333333", label=f"{100*power:g}% power")
                  for power in (.01, .1, .5)]
fig.legend(handles=legend_handles, loc="outside lower center", ncol=3, fontsize=9)
fig.suptitle(f"Polarization of individual outgoing beams · order-power threshold {phase_minimum_power:g}")
show_and_export(fig, "beam_polarization")

# %% [markdown]
# ## 10. Separate numerical stability from a plausible design picture
#
# Refinement compares complex amplitudes before converting them to intensity. A channel can
# keep nearly the same power while its phase changes, which matters when beams interfere.
# The phase gate excludes weak channels because the phase of a vanishing amplitude is not
# a stable observable. Recording-window and boundary changes are reported independently of
# grid changes. A failed gate limits the quantitative interpretation even when the intended
# order is visible.
#
# Two additional power diagnostics are shown without inventing a new acceptance threshold.
# The matrix defect tests the full coherent-input conservation relation. The native/modal
# discrepancy compares Meep's directly accumulated flux with power reconstructed from the
# outgoing Fourier amplitudes. Finite-grid impedance and interpolation, residual incoming
# fields, and finite-time accumulation can affect that comparison. Its magnitude and trend
# are visible separately from the declared amplitude and phase gates.

# %%
mesh_comparisons, temporal_comparisons, aligned_leakage = [], [], []
for device, tags in groups.items():
    for left_tag, right_tag in zip(tags[:-1], tags[1:]):
        left, right = scattering(records[left_tag], selected_window), scattering(records[right_tag], selected_window)
        change = matrix_difference(left, right)
        phase_change, qualified = phase_difference(left, right, phase_minimum_power)
        differences = np.stack([abs(a-b) for a, b in zip(left, right)])
        port_index, order_index, output_index, input_index = np.unravel_index(np.argmax(differences), differences.shape)
        dominant_order_helicity_power = float(max(
            np.max(abs(helicity_matrix(port)[order_index])**2) for port in (left[port_index], right[port_index])))
        row = dict(device=device, left=left_tag, right=right_tag,
                   fine_resolution=records[right_tag]["settings"]["resolution"],
                   max_complex_amplitude_change=change, max_phase_change_rad=phase_change,
                   qualified_phase_channels=qualified,
                   largest_change_channel=dict(port=("R", "T")[port_index], order=int(order_indices[order_index]),
                       output=("p", "s")[output_index], input=("x", "y")[input_index],
                       maximum_helicity_channel_power_in_this_order=dominant_order_helicity_power))
        mesh_comparisons.append(row)
        print(f"Largest {left_tag} → {right_tag} change:", row["largest_change_channel"])
        gate(f"{left_tag} → {right_tag}: amplitude", change, amplitude_target, "grid",
             device=device, left=left_tag, right=right_tag)
        gate(f"{left_tag} → {right_tag}: qualified phase", phase_change, phase_target, "grid",
             qualified_channels=qualified, device=device, left=left_tag, right=right_tag)
for tag, record in records.items():
    for earlier, later in zip(record["checkpoints"][:-1], record["checkpoints"][1:]):
        change = matrix_difference(scattering(record, earlier["after_sources"]), scattering(record, later["after_sources"]))
        row = dict(tag=tag, earlier_window=earlier["after_sources"], later_window=later["after_sources"],
                   maximum_complex_change=change)
        temporal_comparisons.append(row)
        gate(f"{tag}: window {earlier['after_sources']:g} → {later['after_sources']:g}",
             change, control_target, "recording_window", tag=tag)
for tag in groups["aligned"]:
    r, t = scattering(records[tag], selected_window)
    mask = order_indices != 0
    gram = sum(a.conj().T @ a for a in r[mask])+sum(a.conj().T @ a for a in t[mask])
    value = float(np.linalg.norm(gram, 2))
    aligned_leakage.append(dict(tag=tag, maximum_nonzero_order_power_over_unit_inputs=value))
    print(f"Aligned primitive-period control {tag}: nonzero-order power operator norm = {value:.6g}")

# %% [markdown]
# The specified geometry also supplies exact mirror relations. The reverse ramp is the
# forward ramp reflected in $y$, so for either port and the present $n=0$ orders,
#
# $$S_{\rm reverse}(m)=D_yS_{\rm forward}(m)D_y,\qquad D_y=\operatorname{diag}(1,-1).$$
#
# This reflection changes the polarization signs but **does not change $m$**. Each ramp
# reflected in $x$ is the original ramp translated left by one pitch. Consequently,
#
# $$S(-m)=e^{iG_mp}D_xS(m)D_x,\qquad
# D_x=\operatorname{diag}(-1,1),\quad G_m=2\pi m/L_x.$$
#
# These statements follow from geometry and the explicitly oriented input/output frames.
# They imply paired circular-input routing powers and diagonal zero-order matrices.
# Their measured residuals below are useful sign, geometry, and extraction diagnostics,
# reported separately from convergence gates. Preserving a symmetry does not bound the
# common numerical error. A finite-grid violation can also produce a small apparent
# handedness asymmetry; it is not evidence of physical asymmetry in this symmetric geometry.
# These normal-incidence columns alone do not test general
# per-order reciprocity: reciprocal partner experiments can require oblique incidence.

# %%
symmetry_rows = []
dy, dx = np.diag([1., -1.]), np.diag([-1., 1.])
pitch_phase = np.exp(1j*kx*pitch)[:, None, None]
symmetry_table = ["| Grid | Window | Forward/reverse y mirror | Forward x mirror + pitch | Reverse x mirror + pitch |",
                  "|---:|---:|---:|---:|---:|"]
for resolution in sorted(common_resolutions):
    forward_record, reverse_record = records[f"forward_r{resolution}"], records[f"reverse_r{resolution}"]
    check(f"matching mirror-pair settings, r{resolution}",
          int(forward_record["settings"] != reverse_record["settings"]), 0)
    for window in sorted(set(forward_record["recording_windows"]) & set(reverse_record["recording_windows"])):
        forward, reverse = scattering(forward_record, window), scattering(reverse_record, window)
        mirrored_forward = tuple(dy @ matrix @ dy for matrix in forward)
        forward_x = tuple(pitch_phase*(dx @ matrix @ dx) for matrix in forward)
        reverse_x = tuple(pitch_phase*(dx @ matrix @ dx) for matrix in reverse)
        row = dict(resolution=resolution, window=window,
                   forward_reverse_y_mirror_error=matrix_difference(reverse, mirrored_forward),
                   forward_x_mirror_pitch_error=matrix_difference(tuple(matrix[::-1] for matrix in forward), forward_x),
                   reverse_x_mirror_pitch_error=matrix_difference(tuple(matrix[::-1] for matrix in reverse), reverse_x))
        symmetry_rows.append(row)
        if window == selected_window:
            symmetry_table.append(f"| {resolution} | {window:g} | {row['forward_reverse_y_mirror_error']:.6g} | "
                                  f"{row['forward_x_mirror_pitch_error']:.6g} | {row['reverse_x_mirror_pitch_error']:.6g} |")
display(Markdown("\n".join(symmetry_table)))

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
for device in devices:
    rows = [row for row in mesh_comparisons if row["device"] == device]
    xvalues = [row["fine_resolution"] for row in rows]
    axes[0].semilogy(xvalues, [row["max_complex_amplitude_change"] for row in rows], "o-", label=device_labels[device])
    axes[1].semilogy(xvalues, [row["max_phase_change_rad"] for row in rows], "o-", label=device_labels[device])
    line, = axes[2].semilogy([records[tag]["settings"]["resolution"] for tag in groups[device]],
                     [next(row for row in records[tag]["checkpoints"] if row["after_sources"] == selected_window)["lossless_matrix_defect"]
                      for tag in groups[device]], "o-", label=device_labels[device])
    axes[2].semilogy([records[tag]["settings"]["resolution"] for tag in groups[device]],
                     [next(row for row in records[tag]["checkpoints"] if row["after_sources"] == selected_window)["max_flux_amplitude_difference"]
                      for tag in groups[device]], "s--", color=line.get_color())
axes[0].axhline(amplitude_target, color="#333333", linestyle="--")
axes[1].axhline(phase_target, color="#333333", linestyle="--")
for ax in axes:
    ax.set_xlabel(r"Fine grid points per $\lambda_0$")
axes[0].set(title="Successive-grid amplitude change", ylabel="Max complex entry change")
axes[1].set(title="Qualified helicity-channel phase", ylabel="Max phase change (rad)")
axes[2].set(title="Two power diagnostics", ylabel="Absolute power discrepancy")
handles, labels = axes[0].get_legend_handles_labels()
handles += [matplotlib.lines.Line2D([], [], color="#444444", linestyle="-", label="Matrix defect"),
            matplotlib.lines.Line2D([], [], color="#444444", linestyle="--", label="Native / modal flux")]
labels += ["Matrix defect (right)", "Native / modal flux (right)"]
fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
show_and_export(fig, "device_convergence")

diagnostic_table = ["| Saved case | Window | Native / modal power difference | Coherent power-matrix defect |",
                    "|---|---:|---:|---:|"]
for row in flux_diagnostics:
    if (row["device"] in ("vacuum", "slab", "grating") or
            (row["window"] == selected_window and row["tag"] in sum(groups.values(), []))):
        diagnostic_table.append(f"| {row['tag']} | {row['window']:g} | "
                                f"{row['native_modal_power_difference']:.6g} | {row['lossless_matrix_defect']:.6g} |")
display(Markdown("\n".join(diagnostic_table)))

# %% [markdown]
# Changing the exterior monitor gap changes the amount of numerical vacuum propagation.
# The physical-face deembedding removes the continuum propagation phase; residual changes
# remain a useful dispersion and contamination test. Increasing PML thickness, adding outer
# air padding, decreasing the Courant time step, and extending the recording window test
# different sources of error. They are not interchangeable refinements.
#
# A uniform transverse translation $\Delta\mathbf r$ of the entire device has a known
# continuum effect at normal incidence: order amplitudes acquire
# $\exp[-i\mathbf G_m\cdot\Delta\mathbf r]$. The grid-registration control removes that
# known factor by multiplying by $\exp[+i\mathbf G_m\cdot\Delta\mathbf r]$ before comparison.
# A remaining difference probes the grid's treatment of the same translated physical device;
# the uncorrected difference is retained separately.

# %%
boundary_comparisons = []
for comparison in main_plan.get("comparisons", []):
    baseline_tag, changed_tag = comparison["baseline"], comparison["changed"]
    window = comparison.get("window", 80)
    baseline, changed = scattering(records[baseline_tag], window), scattering(records[changed_tag], window)
    shift = np.array(comparison.get("shift_xy", [0., 0.]), float)
    correction = np.exp(1j*np.array([order.kx*shift[0]+order.ky*shift[1] for order in orders]))
    corrected = tuple(matrix*correction[:, None, None] for matrix in changed)
    difference = matrix_difference(baseline, corrected)
    row = dict(**comparison, maximum_complex_change=difference,
               uncorrected_maximum_complex_change=matrix_difference(baseline, changed),
               applied_order_phase_correction=encode(correction))
    boundary_comparisons.append(row)
    gate(comparison["label"], difference, control_target, "boundary_or_time_step")

all_controls = [(row["label"], row["maximum_complex_change"]) for row in boundary_comparisons]
changed_labels = {row["changed"]: row["label"] for row in main_plan.get("comparisons", [])}
for row in temporal_comparisons:
    tag = row["tag"]
    record = records[tag]
    name = device_labels.get(record["device"]["name"], record["device"]["name"].title())
    if tag in changed_labels:
        name = "Forward: " + changed_labels[tag]
    elif record_scopes[tag] == "corner_diagnostic":
        job = next(item for item in manifests["diffraction_corner_fields"]["plan"]["jobs"] if item["tag"] == tag)
        name = f"Aligned: x shift {job['shift_x']:+.0e}"
    elif record_scopes[tag] == "partition_diagnostic":
        name = f"Aligned: {records[tag]['provenance']['process_count']} MPI ranks"
    elif record["device"]["name"] == "grating":
        name += f" (bandwidth {record['settings']['frequency_width']:g}"
        name += ", extended)" if tag.endswith("_long") else ")"
    label = f"{name}, r{record['settings']['resolution']}: {row['earlier_window']:g} → {row['later_window']:g}"
    all_controls.append((label, row["maximum_complex_change"]))
if all_controls:
    fig, ax = plt.subplots(figsize=(10, max(3.8, .34*len(all_controls)+1.5)))
    values = np.array([row[1] for row in all_controls])
    positions = np.arange(len(all_controls))
    ax.barh(positions, np.maximum(values, 1e-16), color=np.where(values <= control_target, "#13856d", "#d65d34"))
    ax.set_yticks(positions, [row[0] for row in all_controls])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(control_target, color="#333333", linestyle="--", label="Predeclared control target")
    ax.set(xlabel="Maximum absolute complex entry change, all orders and both ports",
           title="Recording and numerical-setting controls")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center")
    show_and_export(fig, "boundary_time_controls")

# %% [markdown]
# ### A second reference and a material-grid diagnosis
#
# The successful lamellar calibration does not certify the high-index fins. A more directly
# applicable stored reference already exists: notebook 04's Fourier-modal calculation of an
# aligned fin with primitive period $(0.55,0.55)$, dimensions $(0.28,0.18,0.43)$, and
# permittivity 6.25. Repeating that primitive cell four times gives the present aligned
# supercell. Its zero-order amplitudes are unchanged by the transverse origin choice.
# We convert reflected rows from the local $(x,-y)$ frame back to laboratory $(x,y)$ before
# comparing with that reference.
#
# The selected $(M_x,M_y)=(13,13)$ reference is itself finite. We report its changes from
# $(11,11)$, $(13,9)$, and $(9,13)$ alongside the FDTD differences. These measured truncation
# variations are **not rigorous error bounds**. A cross-method disagreement can include
# errors in either method; it cannot be dismissed because the simpler grating control passed.

# %%
fin_reference = read_record("results/patterned_fmm_reference.json")
for path, value in fin_reference["source_hashes"].items():
    check(f"aligned-fin reference source: {path}", int(digest(path) != value), 0)
for key, value in dict(period_x=pitch, period_y=pitch, width_x=fin_size[0], width_y=fin_size[1],
                       depth=height, eps_in=fin_epsilon, eps_out=1., eps_cover=1., eps_substrate=1.,
                       wavelength=wavelength, theta=0., phi=0.).items():
    check(f"aligned-fin primitive geometry: {key}", fin_reference["geometry"][key]-value)
fin_reference_row = next(row for row in fin_reference["cases"] if row["Mx"] == row["My"] == 13)
fin_reference_rt = tuple(decode(fin_reference_row["zero_order_"+port]) for port in ("reflection", "transmission"))
fin_reference_variations = [row for family in ("square_successive_changes", "independent_axis_changes")
    for row in fin_reference["convergence"][family]
    if row["to_truncation"] == [13, 13] and row["from_truncation"] in ([11, 11], [13, 9], [9, 13])]
fin_reference_variation = max(row["maximum_change"] for row in fin_reference_variations)
fin_reference_cross_phase_variation = max(abs(row["circular_channels"]["cross"]["wrapped_phase_change_rad"])
                                        for row in fin_reference_variations)
aligned_reference_comparisons = []
fin_cross_reference = circular(-1).conj() @ fin_reference_rt[1] @ circular(1)
for tag in groups["aligned"]:
    r, t = scattering(records[tag], selected_window)
    laboratory = np.diag([1., -1.]) @ r[zero_index], t[zero_index]
    error = matrix_difference(laboratory, fin_reference_rt)
    converted = circular(-1).conj() @ laboratory[1] @ circular(1)
    phase_error = (float(abs(np.angle(converted*fin_cross_reference.conj())))
                   if min(abs(converted)**2, abs(fin_cross_reference)**2) >= phase_minimum_power else None)
    row = dict(tag=tag, resolution=records[tag]["settings"]["resolution"], window=selected_window,
        max_complex_zero_order_error=error,
        reflection_error=float(np.max(abs(laboratory[0]-fin_reference_rt[0]))),
        transmission_error=float(np.max(abs(laboratory[1]-fin_reference_rt[1]))),
        converted_transmission_phase_error_rad=phase_error)
    aligned_reference_comparisons.append(row)
    gate(f"{tag}: primitive-fin FMM amplitude", error, amplitude_target, "aligned_reference", tag=tag)
    gate(f"{tag}: primitive-fin converted phase", phase_error, phase_target, "aligned_reference", tag=tag)
print("Final aligned-fin FMM truncation comparisons:")
for row in fin_reference_variations:
    print(row["from_truncation"], "→", row["to_truncation"], row["maximum_change"])
print("Largest final converted-transmission phase variation:", fin_reference_cross_phase_variation)

# %% [markdown]
# The symmetry residual at one resolution also motivated a check **before any field steps**.
# Meep's interface averaging can create a tensor-valued discrete update coefficient even
# when the bulk materials are scalar. Its [subpixel-smoothing documentation](https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/)
# explains the interface-normal dependence and the limitations at sharp corners and at
# fields evaluated directly on interfaces.
#
# The saved initialization probes sample all nine native inverse-permittivity entries at
# their proper staggered Yee-grid positions. Coordinate mapping and sample ownership are
# checked, and only pairs owned at both positions enter the one-pitch periodicity comparison.
# The older unmasked probe included invalid boundary queries and is not used as physical
# evidence here. These are finite sampled planes, not every voxel in the simulation.
#
# At resolution 60 the sampled initialized material already breaks the expected pitch
# periodicity. Uniform translations of only $\pm10^{-9}$ restore the sampled periodicity to
# rounding. This establishes a material-representation sensitivity upstream of field stepping
# and Fourier extraction. It neither proves the precise internal corner-normal branch nor,
# by itself, quantifies its contribution to scattering. The field followups below address
# that separate question without replacing the baseline results.

# %%
material_review = read_record("results/diffraction_reference/native_material_review.json")
material_receipt = read_record("results/diffraction_material_periodicity_owned/receipt.json")
translation_receipt = read_record("results/diffraction_material_translation/receipt.json")
for path, value in material_review["input_sha256"].items():
    check(f"native-material reviewed artifact: {path}", int(digest(path) != value), 0)
for group in ("baseline_checks", "translation_checks", "additional_source_checks"):
    check(f"native-material independent integrity review: {group}",
          sum(not row["passed"] for row in material_review[group]), 0)
material_summaries = []
for row in material_receipt["cases"]:
    check(f"native-material probe has zero time steps, r{row['resolution']}", row["time_steps"], 0)
    check(f"native-material probe geometry, r{row['resolution']}",
          int(row["device"] != records[f"aligned_r{row['resolution']}"]["device"]), 0)
    material_summaries.append(dict(resolution=row["resolution"],
        maximum_native_inverse_epsilon_pitch_difference=row["max_absolute_difference"],
        coordinate_mapping_error=row["max_coordinate_mapping_error"], time_steps=row["time_steps"]))
print("Native inverse-permittivity periodicity diagnostics (sampled, owned pairs):")
for row in material_review["baseline_summaries"]:
    print("resolution", row["resolution"], {item["electric_row"]: item["maxima"] for item in row["rows"]})
for row in material_review["translation_summaries"]:
    print("x translation", row["translation_x"], "maximum difference", row["maximum_periodicity_difference"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
axes[0].semilogy([row["resolution"] for row in aligned_reference_comparisons],
                 [row["max_complex_zero_order_error"] for row in aligned_reference_comparisons], "o-",
                 label="Aligned FDTD vs primitive-fin FMM")
axes[0].axhline(amplitude_target, color="#333333", linestyle="--", label="Amplitude target")
axes[0].axhline(fin_reference_variation, color="#777777", linestyle=":", label="Largest final FMM-family change")
axes[0].set(xlabel=r"Grid points per $\lambda_0$", ylabel="Max zero-order complex R/T error",
            title="A reference for the actual fin geometry")
axes[0].legend(fontsize=8, loc="best")
material_values = [row["maximum_native_inverse_epsilon_pitch_difference"] for row in material_summaries]
material_values += [row["maximum_periodicity_difference"] for row in material_review["translation_summaries"]]
labels = [f"r{row['resolution']}\nbaseline" for row in material_summaries] + ["r60\n−10⁻⁹ shift", "r60\n+10⁻⁹ shift"]
axes[1].bar(np.arange(len(material_values)), material_values, color=["#8a8a8a", "#d65d34", "#8a8a8a", "#2369b4", "#2369b4"])
axes[1].set_yscale("log")
axes[1].set(xticks=np.arange(len(labels)), xticklabels=labels,
            ylabel="Maximum native inverse-ε pitch discrepancy", title="Serial material initialization · zero steps")
fig.supxlabel("FMM-family variation is not an error bound. Material-only probes do not determine scattering error.", fontsize=9)
show_and_export(fig, "aligned_reference_material_diagnostics")

# %% [markdown]
# The same aligned r60 calculation was repeated with eight MPI ranks instead of the
# baseline sixteen. This isolates one partition change at fixed geometry and numerical
# settings. The comparison utility's legacy argument named `serial` refers here to the
# **sixteen-rank** baseline, not to a serial execution; the saved process-count metadata
# determines the actual comparison. Agreement of these two partitions does not certify
# grid convergence or prove that all possible partitions behave identically.

# %%
partition_receipt = read_record("results/diffraction_partition_check/equivalence.json")
partition_plan = manifests["diffraction_partition_check"]["plan"]
for path, value in partition_receipt["input_sha256"].items():
    check(f"partition receipt input: {path}", int(digest(path) != value), 0)
check("partition comparison source", int(digest("campaigns/validate_diffraction_mpi.py") != partition_receipt["source_sha256"]), 0)
check("partition receipt baseline path", int(Path(partition_receipt["serial"]) != Path(record_paths["aligned_r60"]).resolve()), 0)
check("partition receipt repeated path", int(Path(partition_receipt["parallel"]) != Path(record_paths["aligned_r60_mpi8"]).resolve()), 0)
check("partition baseline actually has sixteen ranks", records["aligned_r60"]["provenance"]["process_count"]-16, 0)
check("partition repeat actually has eight ranks", records["aligned_r60_mpi8"]["provenance"]["process_count"]-8, 0)
partition_maximum_array_error = 0.
check("partition array keys match", int(set(artifacts["aligned_r60"]) != set(artifacts["aligned_r60_mpi8"])), 0)
for key in artifacts["aligned_r60"]:
    actual_difference = float(np.max(abs(artifacts["aligned_r60"][key]-artifacts["aligned_r60_mpi8"][key])))
    check(f"partition raw-array comparison identity: {key}",
          actual_difference-partition_receipt["raw_arrays"][key]["maximum_absolute_error"])
    partition_maximum_array_error = max(partition_maximum_array_error, actual_difference)
for row in partition_receipt["checkpoints"]:
    window = row["after_sources"]
    difference = matrix_difference(scattering(records["aligned_r60"], window), scattering(records["aligned_r60_mpi8"], window))
    gate(f"Aligned r60: sixteen / eight ranks, window {window:g}", difference,
         partition_plan["comparison_tolerance"], "partition_diagnostic")
gate("Aligned r60: partition raw fields / coordinates / weights", partition_maximum_array_error,
     partition_plan["comparison_tolerance"], "partition_diagnostic")
gate("Aligned r60: partition native-flux difference", partition_receipt["maxima"]["native_flux"],
     partition_plan["comparison_tolerance"], "partition_diagnostic")
check("partition comparison settings", int(not all(partition_receipt["settings_checks"].values())), 0)
print("Partition comparison maxima (sixteen-rank baseline versus eight-rank repeat):", partition_receipt["maxima"])

# %% [markdown]
# ### A homogeneous high-index control isolates a different difficulty
#
# A separate one-dimensional slab has the fin's material and height: permittivity 6.25 and
# thickness 0.43, filling the transverse cell uniformly. It tests longitudinal resolution
# against an analytic Fresnel solution without transverse corners, coupling, or diffraction.
# This exact homogeneous reduction uses the same engine. The earlier numerical 1D/3D
# agreement was measured for the lower-index calibration slab; no new full 3D high-index
# slab run is implied here. Its error is not an error budget for the patterned fin.
#
# The ladder retains the failed lower grids and the extension to 240 points per wavelength.
# Small recording-window differences alone do not establish accuracy against the analytic
# amplitudes. Separately, native-coordinate probes at r80 compare padding values 0.4,
# 0.40625, and 0.4125. Their sampled interior Ex coordinates and inverse-permittivity entries
# are identical. Changes in the nominal cell length or its number of grid intervals therefore
# **do not establish an interior registration or parity change**. The data reject that
# explanation for these padding variants; they do not sample every component and voxel.

# %%
high_slab_receipt = read_record("results/diffraction_fin_slab_control/receipt.json")
high_slab_extension = read_record("results/diffraction_fin_slab_extension/receipt.json")
check("high-index slab original source", int(digest("campaigns/diffraction_fin_slab_control.py") != high_slab_receipt["source_sha256"]), 0)
check("high-index slab extension source", int(digest("campaigns/diffraction_fin_slab_extension.py") != high_slab_extension["source_sha256"]), 0)
check("high-index extension retains original receipt", int(high_slab_extension["original_receipt_sha256"] !=
      input_hashes["results/diffraction_fin_slab_control/receipt.json"]), 0)
high_slab_cases = {row["tag"]: row for row in high_slab_receipt["cases"]}
high_slab_cases["r240"] = high_slab_extension["cases"]["r240"]
high_slab_summaries = []
high_exact_r, high_exact_t = scalar_slab(np.sqrt(fin_epsilon), height)
high_exact = high_exact_r*np.diag([1., -1.]), high_exact_t*np.eye(2)
for tag, row in high_slab_cases.items():
    folder = "diffraction_fin_slab_extension" if tag == "r240" else "diffraction_fin_slab_control"
    individual = read_record(Path("results") / folder / f"{tag}.json")
    check(f"high-index slab receipt matches individual record: {tag}", int(individual != row), 0)
    for path, value in row["source_sha256"].items():
        check(f"high-index slab executed source: {tag}/{path}", int(digest(path) != value), 0)
    check(f"high-index slab height: {tag}", row["device"]["height"]-height)
    check(f"high-index slab permittivity: {tag}", row["device"]["blocks"][0]["epsilon"]-fin_epsilon)
    check(f"high-index slab uniform transverse geometry: {tag}", int(not row["device"]["blocks"][0]["infinite_xy"]), 0)
    for port, matrix in zip(("reflection", "transmission"), high_exact):
        check(f"high-index Fresnel identity: {tag}/{port}", decode(row["exact_"+port])-matrix)
    final = row["checkpoints"][-1]
    actual = tuple(decode(final["zero_order_"+port]) for port in ("reflection", "transmission"))
    error = matrix_difference(actual, high_exact)
    check(f"high-index analytic error identity: {tag}", error-final["max_complex_amplitude_error"])
    summary = dict(tag=tag, resolution=row["settings"]["resolution"], padding=row["settings"]["padding"],
                   amplitude_error=error, phase_error_rad=final["max_phase_error_rad"],
                   recording_window=final["after_sources"], window_change=row["window_max_complex_change"])
    high_slab_summaries.append(summary)
    gate(f"High-index homogeneous slab {tag}: analytic amplitude", error, amplitude_target, "high_index_slab")
    gate(f"High-index homogeneous slab {tag}: analytic phase", summary["phase_error_rad"], phase_target, "high_index_slab")
padding_native_records = {tag: high_slab_extension["cases"][tag]
                          for tag in ("grid_padding04", "grid_padding040625", "grid_padding04125")}
padding_base = padding_native_records["grid_padding04"]
padding_coordinate_comparisons = []
for tag, row in padding_native_records.items():
    individual = read_record(Path("results/diffraction_fin_slab_extension") / f"{tag}.json")
    check(f"native-padding receipt matches record: {tag}", int(individual != row), 0)
    check(f"native-padding zero time steps: {tag}", row["time_steps"], 0)
    for path, value in row["input_sha256"].items():
        check(f"native-padding input digest: {tag}/{path}", int(digest(path) != value), 0)
    z_error = float(np.max(abs(np.array(row["native_ex_physical_z"])-padding_base["native_ex_physical_z"])))
    epsilon_error = float(np.max(abs(decode(row["inverse_epsilon_xx"])-decode(padding_base["inverse_epsilon_xx"]))))
    padding_coordinate_comparisons.append(dict(tag=tag, padding=row["settings"]["padding"],
        maximum_native_z_difference=z_error, maximum_inverse_epsilon_difference=epsilon_error))
print("Measured interior-coordinate comparisons:", padding_coordinate_comparisons)
high_ladder = sorted((row for row in high_slab_summaries if row["padding"] == .4), key=lambda row: row["resolution"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, key, target, title, ylabel in (
        (axes[0], "amplitude_error", amplitude_target, "Analytic complex-amplitude error", "Max zero-order R/T error"),
        (axes[1], "phase_error_rad", phase_target, "Analytic phase error", "Max qualified phase error (rad)")):
    ax.loglog([row["resolution"] for row in high_ladder], [row[key] for row in high_ladder], "o-", label="Homogeneous slab, ε = 6.25")
    ax.axhline(target, color="#333333", linestyle="--", label="Declared target")
    ax.set(xlabel=r"Grid points per $\lambda_0$", ylabel=ylabel, title=title)
    ax.set_xticks([40, 60, 80, 160, 240], [40, 60, 80, 160, 240])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9)
fig.suptitle("Separate 1D longitudinal control · thickness 0.43 · window 80")
show_and_export(fig, "high_index_slab_control")

# %% [markdown]
# The two tiny-translation field runs are separate diagnostics. Their propagation-order
# phases are corrected by the known $e^{iG_m\Delta x}$ factor, just as in the larger
# grid-registration control. The table reports how much the **scattering** changes and
# whether forbidden nonzero-order leakage remains. These runs do not replace the unshifted
# baseline or establish a preferred answer merely because one diagnostic improves.
# The first launch failed while parsing a negative number written as a separate command-line
# argument, before any simulation initialized. Its manifest and log remain in the evidence.
# The retry uses the same numerical plan and frozen driver, with the launcher's scalar
# arguments written as `--option=value`; it is an explicit separate attempt.

# %%
corner_plan = manifests["diffraction_corner_fields_retry"]["plan"]
check("tiny-shift retry retains original numerical plan", int(corner_plan !=
      manifests["diffraction_corner_fields"]["plan"]), 0)
for job in corner_plan["jobs"]:
    check(f"tiny-shift retry covers planned case: {job['tag']}", int(job["tag"] not in records), 0)
check("tiny-translation baseline artifact", int(corner_plan["baseline"] != record_paths["aligned_r60"]), 0)
corner_baseline = scattering(records["aligned_r60"], selected_window)
corner_diagnostics = []
corner_table = ["| Diagnostic x shift | Dephased complex R/T change | Nonzero-order power norm | Zero-order FMM error |",
                "|---:|---:|---:|---:|"]
for job in corner_plan["jobs"]:
    tag, shift_x = job["tag"], job["shift_x"]
    check(f"tiny-shift numerical settings unchanged: {tag}",
          int(records[tag]["settings"] != records["aligned_r60"]["settings"]), 0)
    actual = scattering(records[tag], selected_window)
    correction = np.exp(1j*kx*shift_x)[:, None, None]
    corrected = tuple(matrix*correction for matrix in actual)
    mask = order_indices != 0
    leakage_gram = sum(matrix.conj().T @ matrix for port in corrected for matrix in port[mask])
    laboratory = np.diag([1., -1.]) @ corrected[0][zero_index], corrected[1][zero_index]
    row = dict(tag=tag, shift_x=shift_x, baseline="aligned_r60", window=selected_window,
               uncorrected_complex_change=matrix_difference(actual, corner_baseline),
               dephased_complex_change=matrix_difference(corrected, corner_baseline),
               maximum_known_translation_phase_rad=float(np.max(abs(kx*shift_x))),
               forbidden_order_power_operator_norm=float(np.linalg.norm(leakage_gram, 2)),
               zero_order_fmm_error=matrix_difference(laboratory, fin_reference_rt))
    corner_diagnostics.append(row)
    corner_table.append(f"| {shift_x:+.0e} | {row['dephased_complex_change']:.6g} | "
                        f"{row['forbidden_order_power_operator_norm']:.6g} | {row['zero_order_fmm_error']:.6g} |")
display(Markdown("\n".join(corner_table)))

# %% [markdown]
# ## 11. See the fields that produced the scattering data
#
# The maps below use the actual saved complex electric-field arrays, including their
# longitudinal component. Because Maxwell's equations are linear here, separately recorded
# $x$ and $y$ source fields can be combined coherently into a circular input. Each column is
# first divided by its own incident amplitude referred to the entrance face:
#
# $$\frac{\mathbf E^{(\sigma)}}{E_{\rm inc}}=
# \frac1{\sqrt2}\left(\frac{\mathbf E^{(x)}}{a_x}
#                    +i\sigma\frac{\mathbf E^{(y)}}{a_y}\right),\qquad
# a_j=E_{\rm empty,front}^{(j)}e^{ik_0g}.$$
#
# The displayed quantity is **electric-field enhancement**
# $|\mathbf E|^2/|E_{\rm inc}|^2$. It is neither local Poynting flux nor electromagnetic energy
# density in the dielectric. All panels share one linear color scale and use the saved sample
# coordinates without visual smoothing. White outlines show the specified material boundary;
# the grid's subpixel treatment need not coincide with a sharp sampled boundary.
#
# These are monochromatic fields reconstructed from finite-time DFT accumulation. The maps
# are illustrations at their recorded resolution and window; they have not been certified
# for pointwise boundary convergence. A near-field pattern alone does not establish the
# far-field splitting efficiency. The order decomposition provides that measurement.

# %%
field_tags = {}
for device in devices:
    candidates = [tag for tag in groups[device] if records[tag]["field_slices_captured"]]
    if candidates:
        field_tags[device] = max(candidates, key=lambda tag: records[tag]["settings"]["resolution"])
field_maps, field_summaries = {}, []
for device, tag in field_tags.items():
    row, arrays = records[tag], artifacts[tag]
    reference_fields = decode(row["checkpoints"][-1]["reference_fields"])
    incident = np.diag(reference_fields[0, :2])*np.exp(1j*k0*row["settings"]["gap"])
    for plane, vertical in (("xy", "y"), ("xz", "z")):
        for axis in ("x", "y", "z"):
            check(f"field-column coordinates: {tag}/{plane}/{axis}",
                  arrays[f"input0_{plane}_{axis}"]-arrays[f"input1_{plane}_{axis}"])
        e0 = arrays[f"input0_{plane}_E"]/incident[0]
        e1 = arrays[f"input1_{plane}_E"]/incident[1]
        eplus, eminus = (e0+1j*e1)/np.sqrt(2), (e0-1j*e1)/np.sqrt(2)
        enhancement = np.sum(abs(eplus)**2, axis=-1)
        check(f"circular superposition power identity: {tag}/{plane}",
              np.sum(abs(eplus)**2+abs(eminus)**2, axis=-1)-np.sum(abs(e0)**2+abs(e1)**2, axis=-1), 3e-11)
        field_maps[(device, plane)] = dict(
            E=eplus, enhancement=enhancement, x=arrays[f"input0_{plane}_x"],
            vertical=arrays[f"input0_{plane}_{vertical}"], record=row, tag=tag)
        field_summaries.append(dict(tag=tag, plane=plane, input_sigma=1,
            resolution=row["settings"]["resolution"], recording_window=row["recording_windows"][-1],
            array_shape=list(eplus.shape), enhancement_minimum=float(np.min(enhancement)),
            enhancement_maximum=float(np.max(enhancement)), incident_column_amplitudes=encode(incident)))


def field_boundary(ax, record, plane):
    for block in record["device"]["blocks"]:
        cx, cy, cz = block["center"]
        width, depth, thickness = block["size"]
        theta = np.deg2rad(block["angle_deg"])
        if plane == "xy":
            corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*[width/2, depth/2]
            ax.add_patch(Polygon(corners @ rotation(theta).T + [cx, cy], fill=False,
                                 edgecolor="white", linewidth=1.2))
        else:
            # The captured XZ section is y=0; baseline blocks are centered at y=0.
            check("baseline field section centers", cy, 1e-12)
            c, s = abs(np.cos(theta)), abs(np.sin(theta))
            half_width = min(width/(2*c) if c > 1e-12 else np.inf,
                             depth/(2*s) if s > 1e-12 else np.inf)
            ax.add_patch(Rectangle((cx-half_width, cz-thickness/2), 2*half_width, thickness,
                                   fill=False, edgecolor="white", linewidth=1.2))


if field_maps:
    shared_maximum = max(row["enhancement_maximum"] for row in field_summaries)
    field_norm = matplotlib.colors.Normalize(vmin=0., vmax=shared_maximum)
    print(f"Field figures share the linear enhancement scale [0, {shared_maximum:.9g}].")
    for plane, stem in (("xy", "transverse_fields"), ("xz", "longitudinal_fields")):
        count = len(field_tags)
        if plane == "xy":
            fig, axes = plt.subplots(count, 1, figsize=(11, 2.5*count), squeeze=False, layout="compressed")
        else:
            fig, axes = plt.subplots(1, count, figsize=(4.1*count, 3.7), squeeze=False, layout="compressed")
        for ax, device in zip(axes.flat, field_tags):
            data = field_maps[(device, plane)]
            mesh = ax.pcolormesh(data["x"], data["vertical"], data["enhancement"].T,
                                 shading="nearest", cmap="magma", norm=field_norm, rasterized=True)
            field_boundary(ax, data["record"], plane)
            record = data["record"]
            ax.set(title=f"{device_labels[device]} · r{record['settings']['resolution']}, window {record['recording_windows'][-1]:g}",
                   xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$" if plane == "xy" else r"$z/\lambda_0$",
                   aspect="equal", xlim=(-period[0]/2, period[0]/2),
                   ylim=(-period[1]/2, period[1]/2) if plane == "xy" else
                        (-(record["device"]["height"]+1.2)/2, (record["device"]["height"]+1.2)/2))
            ax.grid(False)
        colorbar = fig.colorbar(mesh, ax=list(axes.flat), pad=.025, shrink=.9)
        colorbar.set_label(r"Electric-field enhancement $|\mathbf{E}|^2/|E_{\rm inc}|^2$")
        fig.suptitle("Incident C+ · stored 3D complex fields · shared linear scale")
        show_and_export(fig, stem)

# %% [markdown]
# ## 12. What the present calculation establishes
#
# The geometric-phase argument supplies a directional hypothesis: the two circular inputs
# favor opposite first orders, and reversing the orientation sequence should reverse their
# roles. It does not supply the efficiency. The stored Maxwell matrices quantify the desired
# beams, unwanted transmitted orders, reflected power, and polarization in each beam's own
# transverse frame. The local comparison retains the aligned array's measured conversion
# strength rather than assuming a perfect half-wave response.

# %%
interpretation = []
for device in ("forward", "reverse"):
    key = f"{selected_tags[device]}/window{selected_window:g}"
    actual = measured_outputs[key][0]  # C+; both input states are tabulated above.
    local = local_predictions[key]
    paragraph = (
        f"At resolution {selected_resolution} and window {selected_window}, the {device} ramp sends "
        f"{100*actual['routing_efficiency']:.4f}% of incident C+ power into its intended "
        f"order m={actual['desired_order']:+d}; {100*actual['selected_helicity_efficiency']:.4f}% "
        f"is in that order's opposite-helicity component. The undeflected order carries "
        f"{100*actual['transmission_by_order'][zero_index]:.4f}% of incident power. "
        f"The matched aligned-array local model predicts "
        f"{100*local['observables'][0]['routing_efficiency']:.4f}% in the intended order, "
        f"and its largest complex R/T entry difference from FDTD is "
        f"{local['maximum_complex_difference']:.6g}.")
    interpretation.append(paragraph)

directional_tests, zero_order_dominates = [], []
for device in ("forward", "reverse"):
    key = f"{selected_tags[device]}/window{selected_window:g}"
    for actual in measured_outputs[key]:
        selected_index = 1 if actual["input_sigma"] == 1 else 0
        opposite_index = list(order_indices).index(-actual["desired_order"])
        opposite_power = actual["transmitted_helicity_power"][opposite_index][selected_index]
        directional_tests.append(actual["selected_helicity_efficiency"] > opposite_power)
        zero_order_dominates.append(actual["transmission_by_order"][zero_index] > .5*actual["total_transmitted"])
if all(directional_tests):
    interpretation.append("For all four ramp/input combinations, the intended first order carries more "
                          "opposite-helicity power than the opposite first order. This supports the predicted "
                          "handedness-to-direction pattern in the saved fields; it does not imply high absolute efficiency.")
else:
    interpretation.append("The intended first order does not exceed its opposite-order counterpart in every "
                          "converted-channel comparison. The simple directional hypothesis is therefore qualified "
                          "by the saved order-resolved measurements.")
if all(zero_order_dominates):
    interpretation.append("More than half of the transmitted power remains in the undeflected order for "
                          "both circular inputs and both ramps. The current geometry therefore illustrates "
                          "polarization-dependent routing of a fraction of the light, with a stronger residual zero-order beam.")
finest_aligned_check = max(aligned_reference_comparisons, key=lambda row: row["resolution"])
interpretation.append(
    f"The aligned-array zero-order comparison against the primitive-fin FMM reference has maximum "
    f"complex error {finest_aligned_check['max_complex_zero_order_error']:.6g} at resolution "
    f"{finest_aligned_check['resolution']}. The largest of the final FMM truncation-family changes is "
    f"{fin_reference_variation:.6g}, which is a measured reference variation, not an error bound. "
    "This direct fin-geometry test is separate from the successful lower-index lamellar calibration.")
finest_forward_change = max((row for row in mesh_comparisons if row["device"] == "forward"),
                           key=lambda row: row["fine_resolution"])
dominant = finest_forward_change["largest_change_channel"]
if dominant["maximum_helicity_channel_power_in_this_order"] < phase_minimum_power:
    interpretation.append(
        f"The largest {finest_forward_change['left']} → {finest_forward_change['right']} change is in "
        f"{dominant['port']}, order m={dominant['order']:+d}, output {dominant['output']} for input "
        f"{dominant['input']}. Every compared helicity-channel power in that order is below the "
        f"{phase_minimum_power:g} phase threshold. The absolute-amplitude gate still tests it; "
        "a qualified-phase pass does not certify this weak order.")
interpretation.append(
    "The separate zero-step material probes locate a resolution-dependent representation sensitivity "
    "before field stepping. After removing the known translation phase, the two tiny-shift field "
    f"diagnostics change R/T by {corner_diagnostics[0]['dephased_complex_change']:.6g} and "
    f"{corner_diagnostics[1]['dephased_complex_change']:.6g}. These diagnostic runs preserve, rather "
    "than replace, the original baseline evidence.")
finest_high_slab = high_ladder[-1]
interpretation.append(
    f"The homogeneous high-index slab reaches amplitude error {finest_high_slab['amplitude_error']:.6g} "
    f"and phase error {finest_high_slab['phase_error_rad']:.6g} rad at resolution "
    f"{finest_high_slab['resolution']}. That longitudinal calibration does not bound the patterned-fin error. "
    "The sampled interior coordinates and inverse permittivity are identical for the three padding "
    "variants, so a nominal grid-size parity argument does not explain their behavior. The aligned "
    "r60 sixteen-versus-eight-rank repeat has identical stored field arrays and scattering matrices; "
    "the tiny-translation sensitivity therefore persists independently of that tested partition change.")

main_failed_gates = [row for row in gates if not row["passed"] and (
    row["category"] in ("grid", "boundary_or_time_step", "aligned_reference") or
    (row["category"] == "recording_window" and
     record_scopes[row["tag"]] == "main"))]
if main_failed_gates:
    worst = sorted(main_failed_gates,
                   key=lambda row: float("inf") if row["value"] is None else row["value"]/row["target"], reverse=True)[:4]
    details = "; ".join(f"{row['name']} = {row['value']:.6g} (target {row['target']:g})"
                        if row["value"] is not None else f"{row['name']} is undefined" for row in worst)
    interpretation.append(f"There are {len(main_failed_gates)} unresolved main-campaign gates. "
                          f"The largest relative misses include: {details}. These qualify the numerical values "
                          "above; the complete gate record also preserves earlier calibration failures.")
else:
    interpretation.append("The recorded main-campaign amplitude, qualified-phase, recording-window, and "
                          "setting-control gates pass. This establishes stability over the tested changes, "
                          "not a rigorous continuum error bound; earlier calibration failures remain in the record.")
display(Markdown("\n\n".join(interpretation)))

# %% [markdown]
#
# Read the efficiency table together with the numerical gates below. Failed amplitude,
# phase, recording-time, or boundary gates qualify the displayed values. A small flux defect
# checks a different property and cannot replace those tests. Finite-family agreement of the
# independent grating calibration validates that calibration's order extraction; it does not
# automatically bound the error of the four-fin geometry.
# The gate count intentionally includes earlier calibration failures and coarse-grid
# comparisons. Their case names distinguish them from the selected device settings; retaining
# them documents why the calculation was extended instead of presenting only favorable runs.
#
# A useful next decision is therefore evidence-based: stabilize the unresolved numerical
# quantities first, then change the fin geometry if efficient circular conversion is the
# limiting optical mechanism. Optimizing phase angles alone cannot turn weak conversion
# into a high-efficiency polarization splitter.

# %%
failed_gates = [row for row in gates if not row["passed"]]
print(f"Analysis and provenance checks: {len(checks)} passed.")
print(f"Numerical acceptance gates: {len(gates)-len(failed_gates)} passed; {len(failed_gates)} failed or undefined.")
for row in failed_gates:
    print(f"  {row['name']}: {row['value']} (target {row['target']})")

analysis_record = dict(
    model="Periodic four-fin circular-polarization diffraction candidate in vacuum",
    analysis_runs_fdtd=False,
    geometry=dict(period=period.tolist(), fin_size=fin_size.tolist(), epsilon=fin_epsilon,
                  centers_x=centers.tolist(), angles_deg={key: value.tolist() for key, value in angles.items()}),
    conventions=dict(time="exp(-i omega t)", spatial_fourier_projection="exp(-i G dot r)",
                     input_basis="normal-incidence laboratory x,y", output_basis="flux-normalized right-handed local p,s",
                     helicity_order=[1, -1], phase_reference="physical entrance and exit faces",
                     amplitude_difference_metric="maximum absolute complex entry over both ports and all open orders",
                     phase_metric="maximum circular-input/output-helicity phase difference above both power thresholds"),
    primary_resolution=selected_resolution, primary_recording_window=selected_window,
    environment=dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__),
    source_sha256=hashlib.sha256(Path("_build/nb05.py").read_bytes()).hexdigest(),
    input_file_sha256=input_hashes, campaign_driver_sha256=campaign_driver_hashes,
    retained_dispatcher_sources=runner_sources,
    diffraction_helper_sha256=diffraction_hash, simulation_record_paths=record_paths,
    campaign_sources=campaign_sources, explicit_record_selection=record_selection,
    successful_artifact_provenance=artifact_provenance, original_physics_plan_coverage=coverage,
    scheduler_lifecycle=dict(retirement=retirement, hold=scheduler_hold,
                             retained_original_manifest_status=retained_manifest["status"]),
    campaign_attempts={name: value["completed"] for name, value in manifests.items()},
    reference_id=reference_id, reference_convergence_history=reference_history,
    aligned_fin_fmm_reference_variations=fin_reference_variations,
    aligned_fin_fmm_comparisons=aligned_reference_comparisons,
    native_material_diagnostics=material_summaries,
    native_material_review_status=material_review["status"],
    native_material_translation_diagnostics=material_review["translation_summaries"],
    partition_comparison=dict(baseline_ranks=16, repeated_ranks=8,
                              maxima=partition_receipt["maxima"], tolerance=partition_plan["comparison_tolerance"]),
    high_index_homogeneous_slab_comparisons=high_slab_summaries,
    high_index_slab_extension_status=high_slab_extension["status"],
    padding_native_coordinate_comparisons=padding_coordinate_comparisons,
    tiny_translation_scattering_diagnostics=corner_diagnostics,
    calibration_comparisons=control_rows, slab_reduction_status=slab_control["status"],
    measured_outputs=measured_outputs, linear_input_outputs=linear_outputs, local_predictions=local_predictions,
    grid_comparisons=mesh_comparisons, temporal_comparisons=temporal_comparisons,
    native_flux_diagnostics=flux_diagnostics,
    all_successful_artifact_flux_diagnostics=all_artifact_flux_diagnostics,
    data_driven_interpretation=interpretation,
    main_campaign_failed_gates=main_failed_gates,
    boundary_comparisons=boundary_comparisons, aligned_primitive_period_leakage=aligned_leakage,
    exact_geometry_symmetry_diagnostics=symmetry_rows,
    field_maps=field_summaries, figure_files=figure_files,
    targets=targets, numerical_acceptance_gates=gates,
    all_numerical_acceptance_gates_passed=not failed_gates, checks=checks,
)
destination = Path("results/polarization_beam_splitter_checks.json")
destination.write_text(json.dumps(analysis_record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
print(f"Saved analysis record: {destination}")
