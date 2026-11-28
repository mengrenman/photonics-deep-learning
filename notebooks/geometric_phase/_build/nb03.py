# %% [markdown]
# # Wave plates as Maxwell scatterers: interfaces, symmetry, and an independent C++ FEM
#
# Notebook 02 derived the orientation phase of a rotated retarder. Its ideal model assigned
# unit-magnitude transmission to both linear eigenpolarizations. A physical dielectric plate
# also reflects, and the waves reflected inside it interfere. Does the geometric phase survive
# that change, and how should the model be checked?
#
# This notebook makes three comparisons for the **same explicitly specified slab geometry**:
#
# 1. The ideal reflection-free Jones retarder.
# 2. The continuous Maxwell solution, obtained from Fresnel sums for a single plate and from
#    the existing four-component Berreman scattering solver for stacks.
# 3. An independent C++ finite-element solution of the normal-incidence vector Maxwell equation.
#
# The main distinction is between **orientation dependence** and **device efficiency**. Rotational
# covariance can preserve the factor $e^{2i\sigma\theta}$ even when reflection or absorption
# changes the conversion power substantially. That statement has specific symmetry assumptions;
# a fixed oblique incidence plane does not have the same rotational symmetry.
#
# **Scope.** These are laterally uniform, nonmagnetic slabs in air, with transverse anisotropy
# and no transverse-longitudinal tensor coupling. The C++ calculation solves the exact
# one-dimensional transverse-vector reduction of Maxwell's equations at normal incidence.
# It is a full-wave slab simulation, but it is not a three-dimensional simulation of a patterned
# metasurface. The oblique-incidence example uses Berreman only and has no independent FEM check
# here. Numerical statements below are properties of these models, not experimental measurements.

# %%
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd()))
import waveplates as wp
import maxwell as mx
import fem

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


def check(name, error, tolerance=3e-11):
    error = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(error) and error <= tolerance)
    checks.append(dict(name=name, error=error, tolerance=tolerance, passed=passed))
    print(f"{'PASS' if passed else 'FAIL'}  {name}: error {error:.3e} <= {tolerance:.1e}")
    assert passed, name


def wrapped_phase_difference(a, b):
    return np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))


def channels(matrix):
    return np.asarray(wp.transmission_channels(matrix, sigma=1))


def complex_array_json(array):
    array = np.asarray(array, dtype=np.complex128)
    return np.stack([array.real, array.imag], axis=-1).tolist()


def analytic_slab(n_a, n_b, thickness, theta, wavelength=1.0):
    r_a, t_a = wp.scalar_slab_rt(n_a, thickness, wavelength)
    r_b, t_b = wp.scalar_slab_rt(n_b, thickness, wavelength)
    return (wp.general_rotated_jones(theta, r_a, r_b),
            wp.general_rotated_jones(theta, t_a, t_b))


def rotate_stack(layers, angle):
    q = np.eye(3)
    q[:2, :2] = wp.rotation(angle)
    return [(q @ eps @ q.T, thickness) for eps, thickness in layers]


def flux_defect(r, t):
    return np.linalg.norm(r.conj().T @ r + t.conj().T @ t - np.eye(2))


print(f"Python {platform.python_version()}; NumPy {np.__version__}; Matplotlib {matplotlib.__version__}")
print("Time dependence exp(-i omega t); phases referenced to the physical stack faces.")

# %% [markdown]
# ## 1. Geometry, channels, and what the ideal model assumes
#
# The plate occupies $0<z<d$, with air on both sides. At normal incidence the incident Jones
# vector is $a=(E_x,E_y)^T$. The reflected amplitude $r$ is measured at $z=0$ and the transmitted
# amplitude $t$ at $z=d$. Thus even a slab of air has $J_T=e^{ik_0d}I$, not $I$.
# Keeping these reference planes fixed is essential when comparing phases.
#
# Use the real rotation $R(\theta)$ and principal indices $n_a,n_b$. The transverse permittivity is
#
# $$\varepsilon_\perp=R(\theta)
# \begin{pmatrix}n_a^2&0\\0&n_b^2\end{pmatrix}R(\theta)^T.$$
#
# The ideal Jones approximation discards reflection:
#
# $$J_{\rm ideal}=R(\theta)\operatorname{diag}(e^{ik_0n_ad},e^{ik_0n_bd})R(\theta)^T.$$
#
# For $C_\sigma=(1,i\sigma)^T/\sqrt2$, with $\sigma=\pm1$, its converted circular component has
# amplitude $i e^{i\bar\phi}\sin(\delta/2)e^{2i\sigma\theta}$, where
# $\delta=k_0(n_a-n_b)d$ and $\bar\phi=k_0(n_a+n_b)d/2$. We keep the common propagation phase.
# A half-wave plate satisfies $\delta=\pi$ modulo $2\pi$ in this ideal model.
#
# We choose $n_a=1.7$, $n_b=1.4$, and $d=\lambda_{\rm ref}/[2(n_a-n_b)]$, with
# $\lambda_{\rm ref}=1$. This makes the plate nominally half-wave while avoiding an accidental
# coincidence of transparent Fabry–Pérot resonances in both eigenchannels. The physical thickness
# and material parameters remain fixed as wavelength varies. Constant indices over this interval
# are a controlled nondispersive model, not a claim about a real material over all frequencies.

# %%
n_a, n_b = 1.7, 1.4
theta = 0.31
lambda_reference = 1.0
thickness = lambda_reference / (2 * (n_a - n_b))
epsilon = mx.dielectric_tensor(n_a, n_b, theta)
slab = [(epsilon, thickness)]

def ideal_at(wavelength):
    k0 = 2 * np.pi / wavelength
    return wp.ideal_jones(theta, k0 * (n_a - n_b) * thickness,
                          k0 * (n_a + n_b) * thickness / 2)

r_nominal, t_nominal = mx.stack_rt(slab, wavelength=lambda_reference)
r_analytic, t_analytic = analytic_slab(n_a, n_b, thickness, theta)
ideal_nominal = ideal_at(lambda_reference)
check("single plate: Berreman versus Fresnel reflection", r_nominal - r_analytic)
check("single plate: Berreman versus Fresnel transmission", t_nominal - t_analytic)
check("single plate: lossless flux matrix", flux_defect(r_nominal, t_nominal))
check("nominal ideal half-wave conversion", abs(channels(ideal_nominal)[1])**2 - 1)
nominal_record = dict(
    n_a=n_a, n_b=n_b, theta=theta, thickness=thickness, wavelength=lambda_reference,
    ideal_converted_power=float(abs(channels(ideal_nominal)[1])**2),
    maxwell_converted_power=float(abs(channels(t_nominal)[1])**2),
    maxwell_unconverted_power=float(abs(channels(t_nominal)[0])**2),
    reflected_power=float(np.linalg.norm(r_nominal @ wp.circular(1))**2),
    converted_phase_difference=float(np.angle(channels(t_nominal)[1] / channels(ideal_nominal)[1])),
    reflection=complex_array_json(r_nominal), transmission=complex_array_json(t_nominal),
)
print(f"Fixed thickness: {thickness:.8f} reference length units")
for key in ("ideal_converted_power", "maxwell_converted_power", "maxwell_unconverted_power",
            "reflected_power", "converted_phase_difference"):
    print(f"{key}: {nominal_record[key]:.8f}")

# %% [markdown]
# ## 2. The continuous Maxwell reference includes all internal reflections
#
# At normal incidence each principal polarization of a uniform slab is an independent scalar
# channel. Let $n$ be its index, $\rho=(1-n)/(1+n)$ its entrance-interface reflection coefficient,
# and $p=e^{ik_0nd}$ its single-pass propagation factor. Summing the internal reflection series gives
#
# $$t_n=\frac{(1-\rho^2)p}{1-\rho^2p^2},\qquad
# r_n=\frac{\rho(1-p^2)}{1-\rho^2p^2}.$$
#
# Rotating these two eigenchannel responses produces the exact single-slab Jones matrices.
# The Berreman calculation instead propagates the four tangential components
# $(E_x,E_y,H_x,H_y)$, matches them at each interface, and composes scattering matrices.
# It also handles stacks with different principal axes, for which one common eigenbasis is
# unavailable. Agreement of those formulations checks the reference conventions before the
# independent FEM discretization is introduced.
#
# For a general normal-incidence rotated slab, the converted transmitted amplitude is exactly
#
# $$t_{-\sigma,\sigma}(\theta)=\frac{t_a-t_b}{2}\,e^{2i\sigma\theta}.$$
#
# Reflection and absorption change the complex factor $(t_a-t_b)/2$. They need not change the
# orientation factor. Consequently “the phase changes by twice the rotation angle” does not imply
# complete conversion, large transmission, or an achromatic total phase.

# %%
wavelengths = np.linspace(0.75, 1.35, 121)
sweep = []
reference_errors = []
for wavelength in wavelengths:
    r, t = mx.stack_rt(slab, wavelength=wavelength)
    ra, ta = analytic_slab(n_a, n_b, thickness, theta, wavelength)
    reference_errors.append(max(np.linalg.norm(r - ra), np.linalg.norm(t - ta)))
    same, converted = channels(t)
    ideal_same, ideal_converted = channels(ideal_at(wavelength))
    reflected = np.linalg.norm(r @ wp.circular(1))**2
    phase_valid = abs(converted) > 1e-7 and abs(ideal_converted) > 1e-7
    sweep.append(dict(wavelength=float(wavelength), converted_power=float(abs(converted)**2),
                      unconverted_power=float(abs(same)**2), reflected_power=float(reflected),
                      ideal_converted_power=float(abs(ideal_converted)**2),
                      converted_amplitude=[float(converted.real), float(converted.imag)],
                      ideal_converted_amplitude=[float(ideal_converted.real), float(ideal_converted.imag)],
                      phase_difference=float(np.angle(converted / ideal_converted)) if phase_valid else None,
                      flux_defect=float(flux_defect(r, t)),
                      analytic_reference_error=float(reference_errors[-1])))
check("wavelength interval: independent continuous references", max(reference_errors))
check("wavelength interval: flux balance", max(row["flux_defect"] for row in sweep))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
axes[0].plot(wavelengths, [r["ideal_converted_power"] for r in sweep], "--", label="ideal converted")
axes[0].plot(wavelengths, [r["converted_power"] for r in sweep], label="Maxwell converted")
axes[0].plot(wavelengths, [r["unconverted_power"] for r in sweep], label="Maxwell unconverted")
axes[0].plot(wavelengths, [r["reflected_power"] for r in sweep], label="reflected")
axes[0].axvline(lambda_reference, color="#777777", lw=1, ls=":")
axes[0].set(xlabel=r"Wavelength $\lambda/\lambda_{\rm ref}$", ylabel="Power / incident power",
            title="A nominal half-wave thickness is not a perfect device")
axes[0].legend(fontsize=9)
axes[1].plot(wavelengths, [r["phase_difference"] for r in sweep])
axes[1].axhline(0, color="#777777", lw=1, ls=":")
axes[1].set(xlabel=r"Wavelength $\lambda/\lambda_{\rm ref}$", ylabel="Converted phase: Maxwell − ideal (rad)",
            title="Internal reflections also change the common complex factor")
plt.show()

# %% [markdown]
# ## 3. A symmetry statement, and a deliberately broken assumption
#
# With normal incidence and isotropic exterior media, a global rotation of the entire stack
# about $z$ gives
#
# $$J_T(\theta)=R(\theta)J_T(0)R(\theta)^T.$$
#
# This is rotation covariance of the Maxwell boundary-value problem. It holds for a stack whose
# individual layers have different axes, provided **all** are rotated together. The unrotated
# matrix need not be diagonal or symmetric. Since circular states are eigenvectors of real
# transverse rotations, its cross-circular amplitude still acquires $e^{2i\sigma\theta}$.
# This is a consequence of symmetry, rather than an approximation controlled by small reflection.
#
# At fixed oblique incidence, the wavevector supplies a distinguished incidence plane. Rotating
# only the material does not rotate that wavevector; it is no longer the same covariance operation.
# We test this change of assumptions explicitly. At oblique incidence we use orthonormal transverse
# electric amplitudes $(p,s)$, not raw $(E_x,E_y)$: the tangential component of a unit p wave is
# $\cos\alpha$. The wrapper applies this normalization before constructing circular combinations.
# At normal incidence those $(p,s)$ amplitudes reduce to laboratory $(E_x,E_y)$.

# %%
absorbing_slab = [(mx.dielectric_tensor(1.7 + .025j, 1.4 + .01j, theta), thickness)]
noncommuting_stack = [
    (mx.dielectric_tensor(1.8, 1.35, .23), .38),
    (mx.dielectric_tensor(1.45, 1.9, -.57), .47),
]
check("noncommuting test has different principal axes",
      float(np.linalg.norm(noncommuting_stack[0][0][:2, :2] @ noncommuting_stack[1][0][:2, :2]
                           - noncommuting_stack[1][0][:2, :2] @ noncommuting_stack[0][0][:2, :2]) < .1), 0)

rotation_angles = np.linspace(0, np.pi, 91)
rotation_records = []
rotation_cases = [("lossless single plate", slab), ("absorbing single plate", absorbing_slab),
                  ("noncommuting stack", noncommuting_stack)]
for name, layers in rotation_cases:
    r0, t0 = mx.stack_rt(layers)
    cross0 = channels(t0)[1]
    assert abs(cross0) > 1e-7
    records = []
    for angle in rotation_angles:
        r, t = mx.stack_rt(rotate_stack(layers, angle))
        q = wp.rotation(angle)
        converted = channels(t)[1]
        records.append(dict(angle=float(angle), covariance_error=float(np.linalg.norm(t - q @ t0 @ q.T)),
                            converted_power=float(abs(converted)**2),
                            converted_amplitude=[float(converted.real), float(converted.imag)],
                            orientation_phase_residual=float(np.angle(converted / cross0 * np.exp(-2j * angle)))))
    check(f"normal incidence: covariance, {name}", max(r["covariance_error"] for r in records))
    check(f"normal incidence: orientation phase, {name}", max(abs(r["orientation_phase_residual"]) for r in records))
    rotation_records.append(dict(name=name,
                                 layers=[dict(epsilon=complex_array_json(eps), thickness=d) for eps, d in layers],
                                 converted_reference=[float(cross0.real), float(cross0.imag)], rows=records))

incidence_angle = np.deg2rad(35)
_, t_oblique0 = mx.stack_rt(slab, incidence_angle=incidence_angle)
cross_oblique0 = channels(t_oblique0)[1]
oblique_records = []
for angle in rotation_angles:
    r, t = mx.stack_rt(rotate_stack(slab, angle), incidence_angle=incidence_angle)
    converted = channels(t)[1]
    valid = abs(converted) > 1e-7 and abs(cross_oblique0) > 1e-7
    oblique_records.append(dict(angle=float(angle), converted_power=float(abs(converted)**2),
                                converted_amplitude=[float(converted.real), float(converted.imag)],
                                phase_residual=float(np.angle(converted / cross_oblique0 * np.exp(-2j * angle))) if valid else None,
                                flux_defect=float(flux_defect(r, t))))
check("oblique lossless example: normalized transverse flux", max(r["flux_defect"] for r in oblique_records))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
for record in rotation_records:
    axes[0].plot(rotation_angles / np.pi, [row["converted_power"] for row in record["rows"]],
                 label=record["name"])
axes[0].set(xlabel=r"Global material rotation $\theta/\pi$", ylabel="Converted power / incident power",
            title="Normal incidence: constant efficiency under rotation")
axes[0].legend(fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.73))
axes[1].plot(rotation_angles / np.pi,
             [row["orientation_phase_residual"] for row in rotation_records[0]["rows"]], label="normal incidence")
axes[1].plot(rotation_angles / np.pi, [row["phase_residual"] for row in oblique_records],
             label="35° incidence, fixed incidence plane")
axes[1].set(xlabel=r"Material rotation $\theta/\pi$", ylabel=r"Wrapped phase residual after subtracting $2\theta$ (rad)",
            title="A fixed incidence plane breaks the normal-incidence law")
axes[1].legend(fontsize=9)
plt.show()

# %% [markdown]
# The oblique curve is one controlled example, not a universal error law. Its deviation does not
# contradict the normal-incidence symmetry statement because the boundary-value problem has
# changed. If the entire illumination geometry were rotated together with the material, the
# appropriate covariance statement would have to rotate the input and output bases as well.

# ## 4. An independent spatial discretization in C++
#
# A second formulation can catch an error that two modal calculations share. For the normal-
# incidence geometry used here, Maxwell's equations reduce exactly to
#
# $$E''(z)+k_0^2\varepsilon_\perp(z)E(z)=0,\qquad E=(E_x,E_y)^T.$$
#
# Air fields on the left are $E(z)=a e^{ik_0z}+r e^{-ik_0z}$, and on the right are
# $E(z)=t e^{ik_0(z-L)}$. Evaluating their derivatives at the slab faces gives
#
# $$E'(0)+ik_0E(0)=2ik_0a,\qquad E'(L)-ik_0E(L)=0.$$
#
# These radiation conditions are exact for the homogeneous exterior at normal incidence. No
# artificial absorbing layer is needed for this reduced geometry. They would not automatically
# be exact local boundary conditions for an arbitrary multidimensional scatterer.
#
# Multiply the differential equation by a complex-conjugated test vector, integrate by parts,
# and move the prescribed incoming term to the right. The variational equation is
#
# $$\int_0^L v'^\dagger E'\,dz-k_0^2\int_0^L v^\dagger\varepsilon_\perp E\,dz
# -ik_0v(0)^\dagger E(0)-ik_0v(L)^\dagger E(L)=-2ik_0v(0)^\dagger a.$$
#
# For a linear element of length $h$ in a constant material, its two-node blocks are
#
# $$K_e=\frac1h\begin{pmatrix}I&-I\\-I&I\end{pmatrix},\qquad
# M_e=\frac h6\begin{pmatrix}2\varepsilon_\perp&\varepsilon_\perp\\
# \varepsilon_\perp&2\varepsilon_\perp\end{pmatrix}.$$
#
# We assemble $K-k_0^2M$, add $-ik_0I$ at both exterior endpoints, and solve simultaneously for
# incident $a=(1,0)^T$ and $a=(0,1)^T$. Then $J_R=E(0)-I$ and $J_T=E(L)$.
# Conforming piecewise-linear, $H^1$ elements are legitimate for this one-dimensional transverse
# equation. This is not a proposal to replace the appropriate $H(\mathrm{curl})$ formulation by
# nodal vector elements in a general three-dimensional Maxwell problem.
#
# The new implementation is standard-library C++17. It solves the complex $2\times2$ block-
# tridiagonal system with partial pivoting inside each block and recomputes the residual using
# the original assembled matrix. There is no pivoting between blocks; a near-singular elimination
# block fails explicitly. Hard resonant or gain cases may need a globally pivoted solver.
# The normal notebook cases are small and do not need a GPU or a large worker pool.

# %%
binary, build_record = fem.build_solver()
print("Compiler:", build_record["compiler_version"])
print("C++ source SHA256:", build_record["source_sha256"])
print("The first build is cached under cpp/_build/; subsequent runs reuse the binary.")

fem_cases = [
    dict(name="lossless single plate", layers=slab,
         reference="analytic eigenchannel Fresnel amplitudes", indices=(n_a, n_b), angle=theta),
    dict(name="absorbing single plate", layers=absorbing_slab,
         reference="analytic eigenchannel Fresnel amplitudes", indices=(1.7 + .025j, 1.4 + .01j), angle=theta),
    dict(name="noncommuting two-layer stack", layers=noncommuting_stack,
         reference="four-component Berreman scattering calculation", indices=None, angle=None),
]
element_counts = [32, 64, 128, 256, 512, 1024]
amplitude_target = 1e-3
refinement_records = []
for case in fem_cases:
    if case["indices"] is not None:
        r_reference, t_reference = analytic_slab(*case["indices"], case["layers"][0][1], case["angle"])
    else:
        r_reference, t_reference = mx.stack_rt(case["layers"])
    for grading in (0.0, 0.6):
        rows = []
        for count in element_counts:
            layers = [fem.Layer(eps[:2, :2], d, count, grading if j % 2 == 0 else -grading)
                      for j, (eps, d) in enumerate(case["layers"])]
            result = fem.run_fem(layers, binary=binary)
            rows.append(dict(elements_per_layer=count,
                             reflection_error=float(np.linalg.norm(result["r"] - r_reference)),
                             transmission_error=float(np.linalg.norm(result["t"] - t_reference)),
                             relative_residual=result["relative_residual"],
                             flux_defect=float(flux_defect(result["r"], result["t"])),
                             max_output_power_eigenvalue=float(np.linalg.eigvalsh(result["r"].conj().T @ result["r"]
                                                                               + result["t"].conj().T @ result["t"])[-1]),
                             min_element_size=result["min_element_size"], max_element_size=result["max_element_size"],
                             nodes=result["nodes"], elapsed_seconds=result["elapsed_seconds"],
                             reflection=complex_array_json(result["r"]), transmission=complex_array_json(result["t"])))
        errors = np.array([max(row["reflection_error"], row["transmission_error"]) for row in rows])
        final_rates = np.log2(errors[-3:-1] / errors[-2:])
        check(f"FEM {case['name']}, grading={grading}: final complex amplitude error", errors[-1], amplitude_target)
        check(f"FEM {case['name']}, grading={grading}: residual", max(row["relative_residual"] for row in rows), 1e-9)
        check(f"FEM {case['name']}, grading={grading}: errors decrease", float(np.any(np.diff(errors) >= 0)), 0)
        check(f"FEM {case['name']}, grading={grading}: last two rates near second order",
              np.max(abs(final_rates - 2)), 0.15)
        if case["indices"] is not None and np.iscomplexobj(case["indices"]):
            check(f"FEM {case['name']}, grading={grading}: passive output power",
                  max(0.0, max(row["max_output_power_eigenvalue"] for row in rows) - 1), 1e-10)
        else:
            check(f"FEM {case['name']}, grading={grading}: lossless flux", max(row["flux_defect"] for row in rows), 1e-9)
        refinement_records.append(dict(name=case["name"], reference=case["reference"], grading=grading,
                                       layers=[dict(epsilon=complex_array_json(eps), thickness=d) for eps, d in case["layers"]],
                                       reflection_reference=complex_array_json(r_reference),
                                       transmission_reference=complex_array_json(t_reference),
                                       last_two_observed_rates=final_rates.tolist(), rows=rows))

# %% [markdown]
# ## 5. What counts as convergence?
#
# We compare **complex matrices**, so amplitude and phase errors both matter. The target of
# $10^{-3}$ in the larger Frobenius error of $J_R$ and $J_T$ was fixed before this run. Each case
# is refined on both a uniform mesh and a separately graded mesh, with material interfaces
# preserved exactly. The second-order trend expected from this smooth-within-layer problem is
# checked from the last refinements rather than assumed from one accurate-looking calculation.
#
# Two quantities that are useful but insufficient are plotted separately:
#
# - The assembled-system residual checks the linear solve, not the continuum approximation.
# - Lossless energy balance can hold on a coarse finite-element mesh. An internally conservative
#   discretization can still have the wrong transmitted phase.
#
# The lossy example checks passive output power as well as reference agreement. There,
# $I-J_R^\dagger J_R-J_T^\dagger J_T$ represents absorption and should not be forced to zero.

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for case_index, case in enumerate(fem_cases):
    ax = axes[case_index]
    for record in refinement_records:
        if record["name"] != case["name"]:
            continue
        errors = [max(row["reflection_error"], row["transmission_error"]) for row in record["rows"]]
        ax.loglog(element_counts, errors, "o-", label=f"grading {record['grading']}")
    ax.axhline(amplitude_target, color="#777777", ls=":", label="target 10⁻³")
    ax.set(xlabel="Elements per layer", ylabel="Max complex-matrix error", title=case["name"])
    ax.legend(fontsize=9)
plt.show()

uniform_lossless = refinement_records[0]
rows = uniform_lossless["rows"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.loglog(element_counts, [max(row["reflection_error"], row["transmission_error"]) for row in rows],
          "o-", label="complex-amplitude error")
ax.loglog(element_counts, [row["relative_residual"] for row in rows], "s-", label="assembled-system residual")
ax.loglog(element_counts, [max(row["flux_defect"], 1e-16) for row in rows], "^-", label="lossless flux defect")
ax.set(xlabel="Elements per layer", ylabel="Error / residual / flux defect",
       title="A small residual and energy balance do not certify the phase")
ax.legend()
plt.show()

print("Finest mesh: maximum of the reflection/transmission Frobenius errors")
for record in refinement_records:
    final = record["rows"][-1]
    error = max(final["reflection_error"], final["transmission_error"])
    rates = record["last_two_observed_rates"]
    print(f"{record['name']:31s} grading={record['grading']:.1f}: {error:.6e}; "
          f"last rates {rates[0]:.4f}, {rates[1]:.4f}")

# %% [markdown]
# ## 6. Interpretation and limits
#
# The ideal retarder provides a clear phase mechanism. The continuous Maxwell solution adds
# interfaces, internal interference, and absorption. The C++ FEM then provides an independent
# spatial discretization for the same normal-incidence boundary-value problem. Agreement is
# meaningful because field bases, reference planes, material tensors, and geometry are shared.
#
# The rotation tests distinguish two different conclusions. Under the stated normal-incidence
# symmetry, the converted-channel orientation factor follows from covariance even for a
# reflective or absorbing plate and for a globally rotated stack. Its efficiency and its phase
# relative to the ideal propagation model can nevertheless differ. At fixed oblique incidence,
# that exact covariance argument no longer applies, as illustrated by the separate example.
#
# These results do not establish a universal tolerance to disorder. They concern uniform slabs,
# not a device with a different optical-axis angle at every transverse position. Such a patterned
# element can introduce diffraction, coupling, and longitudinal fields beyond a local Jones
# description. A future multidimensional FDTD or FEM calculation must validate its mesh and
# exterior treatment independently; the exact one-dimensional radiation conditions used here
# do not remove those requirements.
#
# Other limits are explicit: the wavelength sweep uses constant material indices; no measured
# dispersive material was fitted. The FEM supplies no independent oblique-incidence validation.
# Phase is omitted when the relevant amplitude falls below a numerical threshold, and a noisy
# experiment would need its own phase-visibility criterion. None of these calculations reproduces
# a laboratory experiment or measures a fabricated wave plate.
#
# **Exercises**
#
# 1. Remove the scalar face-to-face propagation phase from both models in the same way. Which
#    plotted phase differences change, and which remain invariant?
# 2. Rotate only one layer of the noncommuting stack. Explain why global covariance no longer
#    predicts its response.
# 3. Adjust a principal index so the two eigenchannel transmissions approach equality. What
#    happens to the converted amplitude, and why should its numerical phase be masked?
# 4. Compare a coarse lossless FEM mesh with a refined one. Why can both conserve power while
#    disagreeing in complex transmission?
#
# ## Formulation and reproducibility
#
# The ideal and scalar references are in `waveplates.py`. `maxwell.py` converts the existing
# `../omega_d/multilayer.py` scattering amplitudes to the explicit transverse electric bases used
# here. The new independent discretization is in `cpp/vector_slab_fem.cpp`, with `fem.py` providing
# compilation and data exchange. The derivation above specifies its weak problem and boundary
# conditions; its C++ source uses no external numerical library.
#
# Set `CXX` to a C++17 compiler before running if none is on PATH. Generated binaries remain under
# ignored `cpp/_build/`; the compiler, flags, source hash, meshes, tensors, references, and all
# computed values are written to the numerical record below. Figures and printed results remain
# embedded in the executed notebook. No copyrighted reference material is copied into the build.

# %%
record = {
    "model": "laterally uniform anisotropic nonmagnetic slab stacks in air",
    "conventions": {"time": "exp(-i omega t)", "phase_reference": "physical stack faces",
                    "normal_basis": "laboratory Ex,Ey", "oblique_basis": "normalized transverse electric p,s",
                    "material_sweep": "fixed geometry and constant principal indices"},
    "environment": {"python": platform.python_version(), "numpy": np.__version__,
                    "matplotlib": matplotlib.__version__},
    "source_hashes": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                      for name in ("waveplates.py", "maxwell.py", "fem.py", "cpp/vector_slab_fem.cpp")},
    "cpp_build": build_record,
    "nominal": nominal_record,
    "wavelength_sweep": sweep,
    "rotation_cases": rotation_records,
    "oblique": {"incidence_angle_rad": float(incidence_angle), "rows": oblique_records,
                "converted_reference": [float(cross_oblique0.real), float(cross_oblique0.imag)],
                "layers": [dict(epsilon=complex_array_json(eps), thickness=d) for eps, d in slab],
                "independent_fem_validation": False},
    "fem": {"planned_final_amplitude_target": amplitude_target, "refinements": refinement_records},
    "checks": checks,
}
Path("results").mkdir(exist_ok=True)
destination = Path("results/fullwave_waveplates_checks.json")
destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
print(f"{len(checks)} checks passed. Stored numerical record: {destination}")
