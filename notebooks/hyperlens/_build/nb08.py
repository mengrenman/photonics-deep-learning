# %% [markdown]
# # Full-wave checks: the same device through an independent solver
#
# Our radial calculations used circular symmetry to reduce Maxwell's equations to
# ordinary differential equations. The perturbed device breaks that shortcut. Here
# we solve the two-dimensional boundary-value problem directly with a new C++ finite
# element implementation, then ask whether its fields, source work, and dissipation
# agree with the simpler models where they should.
#
# **Part A is a validated, infinitely long cylinder calculation.** It includes the
# finite corrugation amplitude, not just its first derivative. Part B will test which
# conclusions survive a finite height using an independent three-dimensional model.
# The two questions have separate acceptance gates: a good power budget is necessary,
# but it cannot establish continuum accuracy or validate a finite-height approximation.
#
# This notebook reads saved full numerical solutions and reproduces their measurements
# and plots. The C++ solver and bounded campaign scripts are included alongside it;
# notebook execution does not quietly launch a new device sweep.

# %%
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import hashlib
import json
import platform
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import scipy
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle
from IPython.display import display, Image, Markdown
from fem import FEMResult
from materials import constituents, provenance

ROOT = Path.cwd()
RESULTS, FIGURES = ROOT/"results", ROOT/"figures"
DATA = RESULTS/"nb08_fem_part_a"
FIGURES.mkdir(exist_ok=True)
K0, A, B, RHO = 2*np.pi, .6, 1.4, .45
EDGES = np.linspace(A, B, 5)
PAPER, INK = "#fbfaf7", "#253444"
BLUE, ORANGE, GREEN, PURPLE = "#2467a6", "#d56b36", "#168479", "#8257a6"
COLORS = [BLUE, ORANGE, GREEN, PURPLE]
RHS_LABELS = [r"$S_3=1$", r"pair $\theta_s=0.13$", r"pair $\theta_s=0.25$", r"pair $\theta_s=0.45$"]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 170, "font.size": 10.5,
    "axes.titlesize": 12, "figure.constrained_layout.use": True,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .16, "legend.frameon": False})
plt.ioff()
checks, figure_paths = [], []


def check(name, error, tolerance):
    error = float(np.max(abs(np.asarray(error))))
    passed = bool(np.isfinite(error) and error <= tolerance)
    checks.append(dict(name=name, error=error, tolerance=float(tolerance), passed=passed))
    print(f"{'PASS' if passed else 'FAIL'} {name}: {error:.3e} <= {tolerance:.2e}")
    assert passed, name


def save_figure(fig, name, description):
    for extension in ("png", "svg"):
        path = FIGURES/f"08_{name}.{extension}"
        fig.savefig(path)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
        figure_paths.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    display(Image(filename=str(FIGURES/f"08_{name}.png")),
            metadata={"image/png": {"alt": description}, "alt": description})


def load(name):
    return FEMResult.load(DATA/(name+".npz"))


campaign = json.loads((DATA/"summary_all.json").read_text())
controls = json.loads((DATA/"summary_controls.json").read_text())
rows = campaign["completed"]
control_rows = controls["completed"]
fine_names = ["circular_r32_a128", "N2_delta+0.020_r32_a128", "N4_delta+0.020_r32_a128"]
fine = [load(name) for name in fine_names]
print(f"Python {platform.python_version()}; NumPy {np.__version__}; SciPy {scipy.__version__}")
print(f"Saved main cases: {len(rows)}; independent controls: {len(control_rows)}")
print("Constituent permittivities:", constituents())

# %% [markdown]
# ## A1. What is held fixed?
#
# Length is measured in $L_0=0.365\,\mu\mathrm m$, frequency is $\omega L_0/c=2\pi$,
# and time dependence is $e^{-i\omega t}$. The compact comparison has four layers
# between $a=0.6$ and $b=1.4$: silver, alumina, silver, alumina, each $0.2$ thick.
# These are the same published causal constituent fits used in the radial notebooks,
# evaluated at one frequency. A monochromatic FEM calculation does not independently
# test the time-domain realization of those fits or the accuracy of a fabricated film.
#
# The five material interfaces are
#
# $$r_j(\phi)=R_j+\delta\cos[N(\phi-\alpha)],\quad N=2,4.$$
#
# All interfaces receive the same absolute displacement. The radial layer thickness
# remains constant at each angle; the direction normal to a tilted interface changes.
# We use $\delta=\pm0.005,\pm0.01,\pm0.02$, with $\alpha=0$ except a rotation control.
# Circular artificial boundaries lie in vacuum at $r_0=0.5$ and $R=1.6$.
#
# A source spectrum $S_m$ multiplies $H^{(1)}_{|m|}(k_0r)e^{im\phi}$ in the core.
# The underlying $H_0^{(1)}$ point sources represent axial magnetic-line-current
# excitation of $H_z$; an axial electric current would excite the other polarization.
# One control has $S_3=1$. The three physical source experiments are equal, in-phase
# pairs at radius $\rho=0.45$, angles $\pm\theta_s$, with
#
# $$S_m=2J_{|m|}(k_0\rho)\cos(m\theta_s),\quad
# \theta_s\in\{0.13,0.25,0.45\}.$$
#
# We retain $|m|\le40$ and explicitly test 48. All comparisons first keep these complex
# source strengths fixed. Source work depends on the device and interference, so fixed
# source strength is not fixed input power. A separate normalization divides the complete
# experiment by its actual total source work; it never normalizes coherent emitters individually.

# %%
phi_geometry = np.linspace(0, 2*np.pi, 1001)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, nfold, delta, title in zip(axes, (0, 2, 4), (0, .02, .02),
                                  ("Circular reference", "Two-fold corrugation", "Four-fold corrugation")):
    for j in range(4, -1, -1):
        radius = EDGES[j]+delta*np.cos(nfold*phi_geometry)
        color = PAPER if j == 0 else ("#b8d4df" if (j-1)%2 else "#bda186")
        ax.fill(radius*np.cos(phi_geometry), radius*np.sin(phi_geometry),
                facecolor=color, edgecolor=INK, lw=.8)
    for radius in (.5, 1.6):
        ax.add_patch(Circle((0, 0), radius, fill=False, ls="--", color=BLUE, lw=1))
    for angle in (-.13, .13):
        ax.scatter(RHO*np.cos(angle), RHO*np.sin(angle), color=ORANGE, s=34, zorder=5)
    ax.set(aspect="equal", xlim=(-1.7,1.7), ylim=(-1.7,1.7),
           xlabel=r"$x/L_0$", ylabel=r"$y/L_0$", title=title)
    ax.grid(False)
save_figure(fig, "fem_geometry", "Four physical material layers, two circular vacuum computational boundaries, and the coherent source pair for the circular, two-fold, and four-fold devices.")

# %% [markdown]
# ## A2. Maxwell's equation, the finite elements, and the open boundaries
#
# Write $h=H_z/H_\star$ and $\mathbf e=\mathbf E/(Z_0H_\star)$, with relative permeability
# one. Eliminating the electric field gives
#
# $$\nabla\cdot(\mathbf A\nabla h)+k_0^2h=0,\qquad
# \mathbf A=\frac{\mathbf e_r\mathbf e_r}{\varepsilon_\phi}
# +\frac{\mathbf e_\phi\mathbf e_\phi}{\varepsilon_r},$$
# $$e_r=\frac{i}{k_0\varepsilon_r r}\partial_\phi h,\qquad
# e_\phi=-\frac{i}{k_0\varepsilon_\phi}\partial_r h.$$
#
# The radial and angular permittivities exchange positions in the scalar operator.
# For the explicit isotropic layers, $\varepsilon_r=\varepsilon_\phi$. An EMA control
# retains cylindrical tensor axes even if its boundary is corrugated; it would be a
# different model to turn those axes with the local interface normal.
#
# Multiplying by a test function $v^*$ and integrating by parts gives the volume form
#
# $$a_V(v,h)=\int_\Omega\left[
# \frac{\partial_rv^*\partial_rh}{\varepsilon_\phi}
# +\frac{\partial_\phi v^*\partial_\phi h}{\varepsilon_r r^2}
# -k_0^2v^*h\right]r\,dr\,d\phi.$$
#
# The new C++17 code assembles this two-dimensional problem with conforming Q1 or Q2
# quadrilateral elements and solves the sparse complex system with Eigen SparseLU.
# It does not separate the device into radial channels. Q2 is used for the physical
# campaign. The analytic curved coordinate map places every material interface at its
# prescribed sine/cosine curve, so there is no polygonal staircasing error. Finite element
# and integration errors still remain. Continuity of $h$ is imposed strongly; continuity
# of the normal flux $\mathbf n\cdot\mathbf A\nabla h$, equivalently tangential electric
# field, follows weakly. Pointwise one-sided electric traces therefore need mesh refinement.
#
# In the vacuum core, $h_m=S_mH_{|m|}^{(1)}+B_mJ_{|m|}$. Eliminate the unknown regular
# coefficient $B_m$ at $r_0$:
#
# $$\partial_r h_m=T_{J,m}h_m+g_m,\quad
# T_{J,m}=k_0\frac{J'_{|m|}(k_0r_0)}{J_{|m|}(k_0r_0)},\quad
# g_m=S_m[k_0H_{|m|}^{(1)\prime}(k_0r_0)-T_{J,m}H_{|m|}^{(1)}(k_0r_0)].$$
#
# At the exterior circle, outgoing radiation means
# $\partial_rh_m=T_{H,m}h_m$ with $T_{H,m}=k_0H_{|m|}^{(1)\prime}(k_0R)/H_{|m|}^{(1)}(k_0R)$.
# These are Dirichlet-to-Neumann (DtN) maps: boundary field determines its derivative.
# Because the inner outward normal is $-\mathbf e_r$, the assembled system is
#
# $$a_V(v,h)+\langle v,T_Jh\rangle_{r_0}-\langle v,T_Hh\rangle_R
# =-\langle v,g\rangle_{r_0}.$$
#
# The boundary trace is integrated against Fourier functions, not sampled with a nodal
# FFT. The symbols are exact, but their Fourier sum is truncated; we refine that cutoff
# independently. Poles of $T_J$ at zeros of $J_m(k_0r_0)$ are singularities of this core
# elimination, not device resonances. Moving the inner circle provides an independent check.
# Stable recurrences and the positive Hankel Wronskian avoid high-order underflow and loss
# of the very small outgoing imaginary derivative.

# %% [markdown]
# ## A3. Accuracy comes from independent references and refinements
#
# The tests compare against displaced vacuum Green functions and their derivatives,
# a direct homogeneous-shell Bessel matching system, the anisotropic radial ODE,
# and the explicit multilayer solver. They include signed angular orders, Q1/Q2 refinement,
# one-sided curved-interface electric traces, and artificial subdivision of a uniform
# material. Two initial derivative checks failed their accuracy gates. Their meshes were
# refined without changing the tolerances, and the original failed report is preserved.
#
# For the actual silver/alumina device, four Q2 meshes refine both coordinates. A radial
# reference is independent of the spatial FEM assembly. The plotted complex error is
# $\max_m|c_m-c_m^{\rm ref}|/\max_m|c_m^{\rm ref}|$, where $c_m=h_m(R)$ is the outgoing
# **trace at $R=1.6$**. It is not the coefficient of an unnormalized Hankel function and
# is not the field at the physical outer radius $b=1.4$.
#
# The declared full-wave numerical target is $10^{-3}$. This is a measured scope for
# the specified geometry and source family, not an all-order or all-material guarantee.

# %%
test_root = ET.parse(RESULTS/"nb08_fem_validation.xml").getroot()
test_suites = list(test_root.iter("testsuite"))
test_count = sum(int(s.attrib.get("tests", 0)) for s in test_suites)
test_failures = sum(int(s.attrib.get("failures", 0))+int(s.attrib.get("errors", 0)) for s in test_suites)
check("Independent FEM tests have no failures", test_failures, 0)
print(f"Independent test cases: {test_count}")
circular_rows = [row for row in rows if row["N"] == 0]
nodes = [row["nodes"] for row in circular_rows]
fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.3))
for col, (label, color) in enumerate(zip(RHS_LABELS, COLORS)):
    axes[0].loglog(nodes, [row["complex_outer_coefficient_error"][col] for row in circular_rows],
                   "o-", color=color, label=label)
    power_errors = [max(row[key][col] for key in ("input_power_error", "output_power_error", "absorption_error")) for row in circular_rows]
    axes[1].loglog(nodes, power_errors, "o-", color=color, label=label)
for ax in axes:
    ax.axhline(1e-3, color=INK, ls="--", lw=1, label="declared target")
    ax.set(xlabel="Complex field degrees of freedom", ylabel="Normalized error")
axes[0].set_title("Outgoing complex trace vs radial solution")
axes[1].set_title("Largest source / output / loss power error")
axes[0].legend(fontsize=9)
save_figure(fig, "fem_radial_convergence", "Four mesh levels converge to an independent radial solution in both complex outgoing coefficients and all three measured powers.")
for key in ("complex_outer_coefficient_error", "input_power_error", "output_power_error", "absorption_error"):
    check("Finest circular mesh: "+key, circular_rows[-1][key], 1e-3)

# %% [markdown]
# ## A4. Independent numerical controls for a corrugated device
#
# Corrugation removes the exact radial reference. We therefore compare the selected
# 24-by-96 and 32-by-128 meshes, where the first number is radial elements **per material
# layer** and the second is angular elements around the entire device. Vacuum buffers
# refine too. The comparison includes all three complex field components at the common
# vacuum circle $r=1.9$, all four source experiments, and source/output/absorbed powers.
# This observation circle is a field diagnostic, not an image plane.
#
# Independent controls change integration order 12 to 20, the DtN cutoff 256 to 512,
# the source cutoff 40 to 48, and both vacuum boundary circles ($0.5,1.6$ to $0.52,1.8$).
# A final control rotates both the device and sources by $\alpha=0.173$, not aligned
# with an angular element. In polar components, active vector rotation requires
# $h'(r,\phi)=h(r,\phi-\alpha)$ and the same relation for $e_r,e_\phi$; Cartesian vector
# components would additionally rotate. Powers must remain unchanged.
#
# These tests perturb different parts of the calculation. An extremely small change
# in one control does not replace the measured mesh error.

# %%
observation_phi = np.linspace(.019, 2*np.pi+.019, 513, endpoint=False)
mesh_measurements = []
for nfold in (2, 4):
    for delta in (-.005, .005, .02):
        coarse = load(f"N{nfold}_delta{delta:+.3f}_r24_a96")
        refined = load(f"N{nfold}_delta{delta:+.3f}_r32_a128")
        field_error = []
        for col in range(4):
            actual = coarse.fields(1.9, observation_phi, rhs=col)
            reference = refined.fields(1.9, observation_phi, rhs=col)
            field_error.append([float(np.max(abs(a-b))/np.max(abs(b))) for a,b in zip(actual,reference)])
        power_error = {key: (abs(getattr(coarse,key)-getattr(refined,key))/abs(getattr(refined,key))).tolist()
                       for key in ("input_power", "output_power", "absorbed_power")}
        row = dict(N=nfold, delta=delta, field_error=field_error, power_error=power_error)
        mesh_measurements.append(row)
        check(f"N={nfold}, delta={delta:+.3f}: all complex field components", field_error, 1e-3)
        check(f"N={nfold}, delta={delta:+.3f}: all powers", list(power_error.values()), 1e-3)

control_measurements = [r for r in control_rows if "passed" in r]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
mesh_labels = [f"N={r['N']}\nδ={r['delta']:+.3f}" for r in mesh_measurements]
axes[0].semilogy(range(6), [np.max(r["field_error"]) for r in mesh_measurements], "o-", color=BLUE, label="complex vector field")
axes[0].semilogy(range(6), [np.max(list(r["power_error"].values())) for r in mesh_measurements], "s--", color=ORANGE, label="largest power change")
axes[0].set_xticks(range(6), mesh_labels, fontsize=9)
axes[0].set_title("Independent finer mesh")
control_labels = {"joint_rotation":"joint\nrotation", "quadrature":"integration", "DtN_cutoff":"DtN\ncutoff", "vacuum_circles":"vacuum\ncircles", "source_cutoff":"source\ncutoff"}
axes[1].semilogy(range(len(control_measurements)), [np.max(r["component_normalized_field_difference"]) for r in control_measurements], "o-", color=BLUE)
axes[1].semilogy(range(len(control_measurements)), [np.max(list(r["relative_power_difference"].values())) for r in control_measurements], "s--", color=ORANGE)
axes[1].set_xticks(range(len(control_measurements)), [control_labels[r["role"]] for r in control_measurements], fontsize=9)
axes[1].set_title("Different sources of numerical uncertainty")
for ax in axes:
    ax.axhline(1e-3, color=INK, ls="--", lw=1)
    ax.set(ylabel="Normalized difference", ylim=(1e-16, 3e-3))
axes[0].legend(fontsize=9)
save_figure(fig, "fem_independent_controls", "Mesh changes and five independent integration, boundary, source, and rotation controls are shown separately against the common numerical target.")
for row in control_measurements:
    check(row["role"]+": all complex field components", row["component_normalized_field_difference"], 1e-3)
    check(row["role"]+": all powers", list(row["relative_power_difference"].values()), 1e-3)

# %% [markdown]
# ## A5. Full fields: a common amplitude scale and an explicit phase reference
#
# The following maps use the narrowest coherent pair, $\theta_s=0.13$, with the same
# complex source strengths in every panel. A common logarithmic color scale preserves
# absolute amplitude differences. Phase is referenced to those fixed source coefficients;
# where amplitude is less than $10^{-4}$ of the global maximum, it is masked rather
# than given a misleading phase. The white inner disk is the excluded source region,
# not a computed zero field. The source positions are drawn only as orientation markers.
#
# Fields inside the material come from the local finite elements. Interface overlays
# show where the constitutive value changes. A bright near field or a narrow oscillation
# is not, by itself, evidence of super-resolution; Notebook 06's collection operator
# and calibrated two-source tests are needed to make an imaging claim.

# %%
radius_edges = np.linspace(.5001, 1.59, 181)
angle_edges = np.linspace(0, 2*np.pi, 481)
radius_grid = (radius_edges[:-1]+radius_edges[1:])/2
angle_grid = (angle_edges[:-1]+angle_edges[1:])/2
rr, pp = np.meshgrid(radius_grid, angle_grid, indexing="ij")
rr_edges, pp_edges = np.meshgrid(radius_edges, angle_edges, indexing="ij")
xmap, ymap = rr_edges*np.cos(pp_edges), rr_edges*np.sin(pp_edges)
map_fields = [solution.fields(rr, pp, rhs=1)[0] for solution in fine]
global_max = max(float(np.max(abs(h))) for h in map_fields)
fig, axes = plt.subplots(2, 3, figsize=(12, 8.0))
for col, (solution, h, title) in enumerate(zip(fine, map_fields,
        ("Circular reference", "Two-fold, δ = 0.02", "Four-fold, δ = 0.02"))):
    amplitude = axes[0,col].pcolormesh(xmap, ymap, abs(h), shading="flat", cmap="magma",
                          norm=LogNorm(global_max*1e-3, global_max), rasterized=True)
    phase = np.ma.masked_where(abs(h)<global_max*1e-4, np.angle(h))
    phase_image = axes[1,col].pcolormesh(xmap, ymap, phase, shading="flat", cmap="twilight_shifted",
                                      vmin=-np.pi, vmax=np.pi, rasterized=True)
    for ax in axes[:,col]:
        for rmean, displacement in zip(solution.config["bounds"][1:-1], solution.config["amplitudes"][1:-1]):
            radius = rmean+displacement*np.cos(solution.config["corrugation_order"]*phi_geometry)
            ax.plot(radius*np.cos(phi_geometry), radius*np.sin(phi_geometry), color="white", lw=.55, alpha=.65)
        ax.add_patch(Circle((0,0), .5, facecolor=PAPER, edgecolor=INK, lw=.8, zorder=4))
        for angle in (-.13,.13):
            ax.scatter(RHO*np.cos(angle), RHO*np.sin(angle), color=ORANGE, s=15, zorder=5)
        ax.set(aspect="equal", xlim=(-1.62,1.62), ylim=(-1.62,1.62), xlabel=r"$x/L_0$", ylabel=r"$y/L_0$")
        ax.grid(False)
    axes[0,col].set_title(title)
fig.colorbar(amplitude, ax=axes[0,:], label=r"$|H_z|/H_\star$ (same scale)", shrink=.85)
fig.colorbar(phase_image, ax=axes[1,:], label="Phase relative to sources (rad)", ticks=[-np.pi,0,np.pi], shrink=.85)
save_figure(fig, "fem_complex_fields", "Common-scale amplitude and source-referenced phase maps for the same coherent pair in circular and fully corrugated layered devices; the excluded source disk is white.")

# %% [markdown]
# ## A6. Angular conversion and the actual energy cost
#
# The circular device preserves $m$. A cosine with $N$ folds preserves $m$ only modulo
# $N$: the exact geometry has the rotation subgroup $C_N$ and allows $n-m=jN$.
# A first-order perturbation contains only $m\pm N$; the finite-amplitude FEM also
# includes higher allowed shifts. These are ordinary spatial-symmetry selection rules.
# They are not a Berry phase, a Chern number, or a promise of protected transport.
#
# The single-channel $S_3=1$ experiment isolates conversion. Powers are then measured
# without separately normalizing channels. In our units of $Z_0H_\star^2L_0$ per unit
# axial length,
#
# $$P_{\rm src}=\frac{\pi r_0}{k_0}\operatorname{Im}\sum_m a_m^*g_m,\qquad
# P_{\rm out}=\frac{\pi R}{k_0}\sum_m\operatorname{Im}(T_{H,m})|c_m|^2,$$
# $$P_{{\rm abs},j}=\frac{k_0}{2}\int_{\Omega_j}
# [\operatorname{Im}\varepsilon_r|e_r|^2+\operatorname{Im}\varepsilon_\phi|e_\phi|^2]\,dA.$$
#
# At real frequency in the vacuum core, $T_J$ is real, so its contribution
# $\operatorname{Im}\sum_mT_{J,m}|a_m|^2$ vanishes from the source-power expression.
# The source formula includes interference and device backaction. The absorption is
# integrated from electric fields, not defined by subtracting two fluxes. However, the
# Galerkin equations possess a discrete energy identity: even a coarse inaccurate field
# can have excellent closure. We use that identity to check consistency, and the preceding
# independent tests to establish accuracy.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.5))
for solution, label, color in zip(fine, ("circular", "N=2, δ=.02", "N=4, δ=.02"), (BLUE,ORANGE,GREEN)):
    mask = abs(solution.orders)<=19
    values = abs(solution.outer_coefficients[:,0])
    axes[0].semilogy(solution.orders[mask], np.maximum(values[mask],1e-16), "o-", ms=4, color=color, label=label)
axes[0].set(xlabel="Signed outgoing angular order n", ylabel=r"$|h_n(R)|$ for $S_3=1$", title="Finite-amplitude angular conversion", ylim=(1e-14,1))
axes[0].legend(fontsize=9)
budget_rows = []
for j, (solution, label) in enumerate(zip(fine, ("circular", "N=2", "N=4"))):
    out = float(solution.output_power[1]); loss = float(solution.absorbed_power[1]); src = float(solution.input_power[1])
    axes[1].bar(j, loss, color="#a7b8c2", label="material absorption" if j==0 else None)
    axes[1].bar(j, out, bottom=loss, color=ORANGE, label="outgoing radiation" if j==0 else None)
    axes[1].plot(j, src, "_", color=INK, ms=25, mew=2, label="actual source work" if j==0 else None)
    axes[1].annotate(f"{100*out/src:.2f}% radiated", (j,src), xytext=(0,8), textcoords="offset points", ha="center", fontsize=9)
    budget_rows.append(dict(device=label, source=src, outgoing=out, absorbed=loss, radiated_fraction=out/src))
axes[1].set_xticks(range(3), ["circular", "N=2\nδ=.02", "N=4\nδ=.02"])
axes[1].set(ylabel=r"Power / $(Z_0H_\star^2L_0)$", title=r"Same coherent pair, same source strengths ($\theta_s=.13$)", ylim=(0,max(r["source"] for r in budget_rows)*1.22))
axes[1].legend(fontsize=9, loc="upper right")
save_figure(fig, "fem_conversion_and_power", "The same incident angular channel converts only into symmetry-allowed sectors; absolute source, output, and Joule-loss powers reveal the cost for a fixed coherent source pair.")
for row in rows:
    check(row["name"]+": algebraic residual", row["relative_residual"], 1e-9)
    check(row["name"]+": independent discrete power budget", row["relative_power_residual"], 1e-8)
    if row["N"]:
        check(row["name"]+": forbidden angular sector", row["forbidden_to_max_field_ratio"], 1e-9)
display(Markdown("| Device | Source work | Outgoing power | Absorbed power | Outgoing / source |\n|---|---:|---:|---:|---:|\n"+
                 "\n".join(f"| {r['device']} | {r['source']:.7f} | {r['outgoing']:.7f} | {r['absorbed']:.7f} | {r['radiated_fraction']:.4%} |" for r in budget_rows)))

# %% [markdown]
# The outgoing/source column is the result after rescaling the *entire* coherent source
# vector to unit total work. It answers a different question from absolute outgoing
# power at fixed source strength. Here most source work becomes material loss. A change
# in an outgoing pattern therefore needs both its absolute signal and its energy budget.
# Notebook 07 compares the saved complex FEM amplitudes against its shape derivative;
# finite-amplitude disagreement is a reduced-model error, kept separate from the mesh
# uncertainty measured here. No image-improvement conclusion follows from this plot alone.

# %% [markdown]
# ## A7. Reproduction, resource use, and the boundary of the claim
#
# The finite manifests were written before the campaigns. Each saved case includes
# all nodal fields, source spectra, material/geometry settings, boundary Fourier traces,
# powers, solver timings, and compiler/source hashes. The C++ executable is a generated
# local artifact; it is ignored by Git. Saved arrays can be read without recompiling.
#
# To reproduce the solver tests and campaigns, use the project Python environment and
# its explicit worktree `PYTHONPATH`, keep numerical libraries at one thread, and pin
# the process to a permitted core. The commands are `python -m pytest -q tests/test_hyperlens_fem.py`,
# `python notebooks/hyperlens/cpp/run_validation.py --stage all`, and
# `python notebooks/hyperlens/cpp/run_controls.py`. Campaign scripts deliberately reject
# an existing output path; preserve the current evidence and choose a fresh output
# directory for a new run. Consult the shared workstation running log before expanding
# the workload. The measured resource receipt below describes this run, not an estimate
# for a future three-dimensional mesh.
#
# **Validated here:** the circular reference and the selected $N=2,4$ corrugations
# at $\delta=+0.02$ and $\pm0.005$, with four source spectra, complex exterior fields,
# source/output/loss powers, and the listed numerical controls. The remaining coarse
# intermediate-amplitude cases support the model comparison in Notebook 07; each has
# algebraic and energy checks, but not an individual finer-mesh control here.
# **Not established here:** a finite-height device, arbitrary fine
# layers or resonances, manufactured-film accuracy, or detector resolution. The tests
# are deliberately bounded; none supplies a universal FEM convergence guarantee.

# %%
print((DATA/"resource_controls.txt").read_text())
summary = dict(schema="nb08-fem-notebook-v1", scope="Part A: two-dimensional H_z C++ FEM",
               checks=checks, all_checks_passed=all(c["passed"] for c in checks),
               tests=dict(cases=test_count, failures=test_failures),
               circular_finest=circular_rows[-1], mesh_comparisons=mesh_measurements,
               controls=control_measurements, fixed_source_pair_budgets=budget_rows,
               figures=figure_paths, material_provenance=provenance(),
               sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (ROOT/"fem.py", ROOT/"cpp"/"annular_fem.cpp", ROOT/"_build"/"nb08.py")})
(RESULTS/"nb08_fem_part_a_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(f"Passed {len(checks)} embedded checks. Saved results/nb08_fem_part_a_summary.json")

# %% [markdown]
# ## Part B. Finite height: a separate physical and numerical question
#
# Part A is complete. The independently implemented time-domain and three-dimensional
# comparisons will be appended here after their own material, vacuum, discretization,
# boundary, and source-normalization checks are assessed. They must first recover the
# two-dimensional invariant limit before finite-height differences can be interpreted
# physically. Excellent energy closure alone will not be used to certify a poorly
# converged curved interface. Pending results are not evidence for or against a
# finite-height hyperlens.
