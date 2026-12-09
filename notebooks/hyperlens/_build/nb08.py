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
# finite corrugation amplitude, not just its first derivative. Part B tests which
# conclusions survive a finite height using an independent three-dimensional model;
# its first actual-device convergence gate remains unresolved.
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
# A finite device changes Maxwell's problem, not just a drawing of the cross section.
# Fields can leave through both ends, all six vector components can matter, and the
# source has a finite axial extent. We first test the material implementation and
# the dimensional reduction, then establish the accuracy of a full-vector solver.
# A numerical failure is retained as evidence about the calculation; it is not a
# physical finding that the device does or does not work.

# %% [markdown]
# ## B1. The same causal materials in a different solver
#
# The published silver Lorentz–Drude and alumina Lorentz models from Notebook 04
# are represented by auxiliary polarization equations in the existing C++ Meep
# engine. We verify their complex permittivities and test a plane wave incident
# normally on slabs of thickness $0.2$ and $0.4$. Independent Fresnel formulas give
# the complex reflection and transmission amplitudes, including the propagation
# phase between the reference planes. Refining spatial resolution is distinct from
# extending the time window, changing the absorbing boundary, or reducing the time
# step. All four controls are stored.
#
# For these declared planar cases, interfaces lie between electric-field grid
# points. A separate boundary-on-node control exposes the sensitivity to how the
# abrupt susceptibility is sampled; its continuum reference is not shifted to
# make the result agree. The converged planar result validates the material and
# normalization implementation in this geometry. It does not certify a curved metal
# interface at the same resolution.
#
# Absorption is integrated from collocated Yee-grid electric and displacement fields,
# $2\pi f\int\operatorname{Im}(\mathbf E^*\cdot\mathbf D)\,dV$, using Meep's
# native frequency-domain flux normalization. Multiplying an interpolated electric
# field by an independently averaged scalar permittivity fails at the discontinuity.
# The factor of two differs from the conventional phasor power used in Part A;
# comparisons always use a common source calibration and power convention.

# %%
material_gate = json.loads((RESULTS/"fdtd_material_control_reproduced.json").read_text())
for name, passed in material_gate["gates"].items():
    check("FDTD slab: "+name, int(not passed), 0)
slab_rows = [row for row in material_gate["runs"] if row["control"]=="resolution"]
fig, axes = plt.subplots(1, 2, figsize=(11.9, 4.5))
for index, (material, thickness) in enumerate((('silver',.2),('silver',.4),('alumina',.2),('alumina',.4))):
    selected = sorted([row for row in slab_rows if row["material"]==material and row["thickness"]==thickness],
                      key=lambda row:row["resolution"])
    color = COLORS[index]
    resolution = [row["resolution"] for row in selected]
    label = f"{material}, d={thickness}"
    axes[0].loglog(resolution,[max(row['complex_t_error'],row['complex_r_error']) for row in selected],
                   'o-',color=color,label=label)
    axes[1].loglog(resolution,[row['power_error'] for row in selected],'o-',color=color)
for ax in axes:
    ax.axhline(1e-3,color=INK,ls='--',lw=1)
    ax.set(xlabel=r"Grid points per $L_0$",ylabel="Absolute normalized error")
    ax.set_xticks([40,80,160,320],[40,80,160,320])
    ax.minorticks_off()
axes[0].set_title("Complex amplitudes vs Fresnel reference")
axes[1].set_title("Reflected / transmitted power vs reference")
axes[0].legend(fontsize=9)
save_figure(fig,"causal_material_validation","Two material models and two slab thicknesses converge to independent Fresnel amplitudes and powers; the dashed line is the declared numerical target.")
print("Worst final complex slab error:",material_gate['worst_complex_error'])
print("Worst final power error:",material_gate['worst_power_error'])
print("Largest independent power-budget residual:",material_gate['worst_energy_residual'])

# %% [markdown]
# ## B2. A closed energy budget does not establish field accuracy
#
# The compact four-layer cylinder provides an exact radial reference for a Cartesian
# FDTD grid. The excitation is a bounded Gaussian magnetic current centered at
# $(0.45,0)$, with transverse standard deviation $0.025$. A vacuum calculation at
# each resolution fixes one complex source factor; that same factor then predicts
# the device field and power without any further fitting. The radial reference
# includes the same finite source spectrum to the tested accuracy.
#
# Below, the field discrepancy remains much larger than the energy residual. This
# is possible because a discrete approximation can conserve its own energy very
# accurately while approximating the continuum boundary conditions poorly. The
# material gate above and the small energy-budget residual do not replace this test.
# For this implementation and grid ladder, curved-interface accuracy is unresolved.
# We therefore investigate a conforming full-vector FEM using the existing C++
# NGSolve/Netgen engine, which represents material boundaries with curved elements.
#
# Before changing the physical dimension, a periodic 3D extrusion with a
# $z$-independent source reproduces the same discrete 2D FDTD solution. Its total
# powers divided by the axial period agree with the 2D powers. This is a precise
# dimensional/source-normalization check; the two calculations share the same
# unresolved continuum interface error.

# %%
fdtd_rows = [json.loads((RESULTS/'fdtd'/f'radial_comparison_r{r}_finite_source.json').read_text()) for r in (64,96,128)]
for row in fdtd_rows:
    check(f"FDTD source spectrum at resolution {row['resolution']}: independent quadrature",
          row['source_quadrature_difference'],1e-10)
extrusion = json.loads((RESULTS/'fdtd'/'extrusion_validation.json').read_text())
check('FDTD periodic extrusion: complex field',extrusion['field_difference'],1e-10)
for name in ('radiation_per_length_ratio','source_work_per_length_ratio','absorption_per_length_ratio'):
    check('FDTD periodic extrusion: '+name,extrusion[name]-1,1e-10)
fig, axes = plt.subplots(1,2,figsize=(11.9,4.5))
resolutions = [row['resolution'] for row in fdtd_rows]
for key,label,color in [('device_field_error','layered-device field',ORANGE),('vacuum_field_error','vacuum field',BLUE)]:
    axes[0].loglog(resolutions,[row[key] for row in fdtd_rows],'o-',label=label,color=color)
for key,label,color in [('radiation_error','outgoing power error',ORANGE),('source_work_error','source-work error',PURPLE),('energy_residual','energy-budget residual',GREEN)]:
    axes[1].loglog(resolutions,[abs(row[key]) for row in fdtd_rows],'o-',label=label,color=color)
for ax in axes:
    ax.axhline(1e-3,color=INK,ls='--',lw=1,label='declared target')
    ax.set(xlabel=r'Grid points per $L_0$',ylabel='Normalized error / residual')
    ax.set_xticks([64,96,128],[64,96,128]);ax.minorticks_off()
    ax.legend(fontsize=9)
axes[0].set_title('Independent radial reference')
axes[1].set_title('Conservation and accuracy are different tests')
save_figure(fig,'fdtd_interface_convergence','Curved-interface FDTD field and power errors remain above target even when the independent discrete energy residual is small. Vacuum convergence and the unresolved device convergence are separate curves.')
display(Markdown('| Resolution | Device field error | Outgoing power error | Energy residual |\n|---:|---:|---:|---:|\n'+
    '\n'.join(f"| {r['resolution']} | {r['device_field_error']:.6f} | {r['radiation_error']:.6f} | {r['energy_residual']:+.3e} |" for r in fdtd_rows)))

# %% [markdown]
# ## B3. What the finite 3D source means
#
# The finite-height experiment uses the same bounded magnetic current in every
# device: its direction is $\hat{\mathbf z}$, transverse standard deviation is
# $0.025$, axial standard deviation is $0.08$, and support is
# $|x-0.45|,|y|\leq0.1$, $|z|\leq0.32$.
# These quantities are in units of $L_0$; the source is a specified regularization,
# not a point dipole whose divergent self-field can be sampled directly. No device
# rescales this current. Actual source work includes the backaction of the device.
#
# Define dimensionless fields and current by
# $\mathbf h=\mathbf H_{\rm physical}/H_\star$,
# $\mathbf e=\mathbf E_{\rm physical}/(Z_0H_\star)$, and
# $\mathbf M=L_0\mathbf M_{\rm physical}/(Z_0H_\star)$, with coordinates divided
# by $L_0$. The implemented Gaussian current has unit peak in these units. Below,
# $\mathbf H$ denotes the dimensionless magnetic field $\mathbf h$ for continuity
# with the solver notation. Maxwell's equations are
#
# $$\nabla\times\mathbf H=-ik_0\varepsilon\mathbf e,\qquad
# \nabla\times\mathbf e=ik_0\mathbf H-\mathbf M.$$
#
# Eliminating the electric field gives the vector problem
#
# $$\nabla\times(\varepsilon^{-1}\nabla\times\mathbf H)-k_0^2\mathbf H
# =ik_0\mathbf M,\qquad \mathbf e=\frac{i}{k_0\varepsilon}\nabla\times\mathbf H.$$
#
# Curl-conforming elements represent tangential magnetic-field continuity. The weak
# form supplies the corresponding tangential electric-field condition. All gradient
# degrees of freedom are retained. An outgoing perfectly matched layer surrounds
# the finite device. Its position, thickness, and absorption must be tested
# independently of element size and polynomial order.
#
# With conventional phasors, the work and power balance are
#
# $$P_{\rm src}=-\frac12\operatorname{Re}\int\mathbf H^*\cdot\mathbf M\,dV,
# \quad P_{\rm abs}=\frac{k_0}{2}\int\operatorname{Im}\varepsilon\,|\mathbf e|^2\,dV,
# \quad P_{\rm out}=\frac12\operatorname{Re}\oint(\mathbf e\times\mathbf H^*)\cdot\hat{\mathbf n}\,dA.$$
#
# The finite three-dimensional power unit is $Z_0H_\star^2L_0^2$. In the invariant
# two-dimensional problem, $Z_0H_\star^2L_0$ is power **per unit axial length**.
# These quantities cannot be compared without specifying the source's axial extent.
#
# The closed observation cylinder includes its side and **both** end faces. Excluding
# the ends would mislabel axial radiation as loss or a failure of energy conservation.
# The two mirror planes allow an exact quarter-domain calculation: the physical
# eigenvalues of the axial magnetic source are $-1$ under the vertical $y$ mirror
# and $+1$ under the horizontal $z$ mirror. Thus the $y=0$ plane has zero tangential
# **electric** field, supplied by the natural boundary condition of the H formulation;
# its normal magnetic component vanishes by parity. The $z=0$ plane instead has zero
# tangential **magnetic** field as an essential boundary condition.
# This is the axial-vector distinction introduced in Notebook 02.
#
# Increasing the device height with this fixed, localized source does **not** produce
# the infinite line-source problem. The separately matched, $z$-uniform periodic
# control establishes the two-dimensional limit; finite-emitter height trends answer
# a different physical question.

# %%
fig=plt.figure(figsize=(11.9,5.7))
theta_cut=np.linspace(0,1.5*np.pi,181)
height_draw=2.
for panel,(delta,label) in enumerate([(0.,'Circular baseline'),(.02,'Two-fold corrugation')],1):
    ax=fig.add_subplot(1,2,panel,projection='3d')
    for index,(inner,outer) in enumerate(zip(EDGES[:-1],EDGES[1:])):
        color='#9ca8b8' if index%2==0 else '#a8cec8'
        radial=np.linspace(inner,outer,4)
        tt,rr=np.meshgrid(theta_cut,radial)
        radius=rr+delta*np.cos(2*tt)
        for zface in [-height_draw/2,height_draw/2]:
            ax.plot_surface(radius*np.cos(tt),radius*np.sin(tt),np.full(tt.shape,zface),
                            color=color,alpha=.95,linewidth=0,shade=True)
        for angle in [0,1.5*np.pi]:
            rr,zz=np.meshgrid(radial,np.linspace(-height_draw/2,height_draw/2,3))
            radius=rr+delta*np.cos(2*angle)
            ax.plot_surface(radius*np.cos(angle),radius*np.sin(angle),zz,
                            color=color,alpha=.95,linewidth=0,shade=True)
    for base in [A,B]:
        tt,zz=np.meshgrid(theta_cut,np.linspace(-height_draw/2,height_draw/2,8))
        radius=base+delta*np.cos(2*tt)
        ax.plot_surface(radius*np.cos(tt),radius*np.sin(tt),zz,color=GREEN,alpha=.15,linewidth=0)
    for edge in EDGES:
        radius=edge+delta*np.cos(2*theta_cut)
        ax.plot(radius*np.cos(theta_cut),radius*np.sin(theta_cut),height_draw/2,
                color=INK,lw=.65,alpha=.7)
    u,v=np.meshgrid(np.linspace(0,2*np.pi,49),np.linspace(0,np.pi,25))
    ax.plot_surface(RHO+.05*np.cos(u)*np.sin(v),.05*np.sin(u)*np.sin(v),.16*np.cos(v),
                    color=ORANGE,linewidth=0,shade=True)
    ax.quiver(RHO,0,-.25,0,0,.5,color=ORANGE,arrow_length_ratio=.15,linewidth=1.7)
    ax.set(xlim=(-1.5,1.5),ylim=(-1.5,1.5),zlim=(-1.25,1.25),
           xlabel=r'$x/L_0$',ylabel=r'$y/L_0$',zlabel=r'$z/L_0$',
           title=label+f' · δ = {delta:g}',xticks=[-1,0,1],yticks=[-1,0,1],zticks=[-1,0,1])
    ax.view_init(elev=24,azim=-48);ax.set_box_aspect((1,1,.8))
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.pane.fill=False
    ax.grid(False)
fig.suptitle('Finite layered devices · quarter cutaway for visibility',fontsize=14)
fig.text(.5,.015,'Representative height 2 L₀. Gray: silver. Green: alumina. Orange: source direction and two-standard-deviation ellipsoid.',
         ha='center',fontsize=9,color=INK)
with plt.rc_context({'savefig.bbox':'tight'}):
    save_figure(fig,'finite_device_geometry','A geometric quarter cutaway reveals four concentric layers in circular and two-fold corrugated finite-height devices. The cutaway is only a visualization; physical simulations retain the complete device. The fixed localized magnetic source is shown in orange.')

# %% [markdown]
# ## B4. An independent three-dimensional vacuum reference
#
# A vacuum control is still a vector wave problem with the same localized source,
# mirrors, mesh, and outgoing boundary. Outside its support, the source field is
# computed independently by integrating the outgoing dyadic Green function,
# $\mathbf G=(\mathbf I+k_0^{-2}\nabla\nabla)e^{ik_0R}/(4\pi R)$.
# The electric field follows from its curl. No ordinary quadrature is applied to
# the singular interior/contact term. Independently, the source's spatial Fourier
# transform determines its radiation at infinity and total emitted power.
#
# We compare complex vector fields on an equatorial circle **and** a full sphere.
# The norm is the Euclidean norm across all sampled positions and three Cartesian
# components, divided by the same norm of the reference field. An equatorial trace
# alone can conceal a three-dimensional error. These observations are finite-radius
# probes; neither is labeled a far-field image.
#
# The ladder below uses the same physical source, geometry, and background mesh
# controls. It increases element order together with appropriate integration controls:
# curved-geometry order changes from 3 to 5 at p6, volume integration from 12 to 16,
# and surface quadrature progresses from 12×48 to 32×128 and then 48×192 points per
# surface family. It is therefore not a pure element-order-only experiment.
# Curved-boundary order and static condensation have separate checks. A second
# experiment compares p4/**curve5** at source-mesh sizes 0.045 and 0.025; the plotted
# p4 ladder point uses curve3. This source-only refinement improves source work
# but does not remove the dominant exterior electric-field error. This distinguishes
# accurate excitation from accurate propagation across the rest of the mesh.

# %%
vacuum_names=['fem3d_vacuum_p2_quarter','fem3d_vacuum_p3_quarter',
              'fem3d_vacuum_p4_quarter','fem3d_vacuum_p5_curve3','fem3d_vacuum_p6_curve5',
              'fem3d_vacuum_p7_curve5']
vacuum_rows=[json.loads((RESULTS/(name+'.json')).read_text()) for name in vacuum_names]
source_control=json.loads((RESULTS/'fem3d_vacuum_p4_source_h025.json').read_text())
geometry_control=json.loads((RESULTS/'fem3d_geometry_validation.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11.9,4.5))
for key,label,color,marker in [
    ('vacuum_E_relative_error','equatorial E',BLUE,'o'),
    ('vacuum_sphere_E_relative_error','spherical E',ORANGE,'s'),
    ('vacuum_sphere_H_relative_error','spherical H',GREEN,'^')]:
    rows_with_probe=[row for row in vacuum_rows if key in row]
    axes[0].semilogy([row['spec']['order'] for row in rows_with_probe],
                     [row[key] for row in rows_with_probe],marker+'-',color=color,label=label)
axes[0].plot(4,source_control['vacuum_sphere_E_relative_error'],'x',color=INK,ms=9,mew=2,
             label='p=4, finer source mesh')
for key,label,color in [('vacuum_source_work_relative_error','source work',BLUE),
                       ('vacuum_radiation_relative_error','closed-surface radiation',ORANGE)]:
    rows_with_power=[row for row in vacuum_rows if key in row]
    axes[1].semilogy([row['spec']['order'] for row in rows_with_power],
                     [row[key] for row in rows_with_power],'o-',color=color,label=label)
for ax in axes:
    ax.axhline(1e-3,color=INK,ls='--',lw=1)
    ax.set(xlabel='Vector element polynomial order p',ylabel='Normalized error',xticks=range(2,8))
    ax.legend(fontsize=9)
axes[0].set_title('Three-dimensional fields vs dyadic Green integral')
axes[1].set_title('Powers vs source Fourier radiation')
save_figure(fig,'fem3d_vacuum_convergence','The vector finite-element order ladder is tested against independent dyadic Green fields and exact-source radiation. A finer source mesh is a separate control, not a substitute for exterior-field convergence.')
vacuum_table=[]
for row in vacuum_rows:
    vector_error=max(row[key] for key in row if key.startswith('vacuum_') and key.endswith('_relative_error') and ('_E_' in key or '_H_' in key))
    work_error=f"{row['vacuum_source_work_relative_error']:.3e}" if 'vacuum_source_work_relative_error' in row else 'not recorded'
    vacuum_table.append(f"| {row['spec']['order']} | {row['ndof']:,} | {vector_error:.3e} | {work_error} | {row['total_seconds']:.1f} | {row['peak_rss_gib']:.2f} |")
display(Markdown('| Order | Complex unknowns | Worst sampled vector error | Source-work error | Seconds | Peak GiB |\n|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(vacuum_table)))
print('Source-only refinement: sphere E error',source_control['vacuum_sphere_E_relative_error'])
print('Source-only refinement: source-work error',source_control['vacuum_source_work_relative_error'])
vacuum_acceptance=json.loads((RESULTS/'fem3d_vacuum_acceptance.json').read_text())
for name,passed in vacuum_acceptance['gates'].items():
    check('Finite-source vacuum: '+name,int(not passed),0)
print('All declared vacuum controls passed:',vacuum_acceptance['all_passed'])

# %% [markdown]
# ## B5. Recovering the invariant layered cylinder with a vector 3D solver
#
# A separate validation cell is periodic in $z$ and has a source uniform along
# that direction. The continuum solution must be independent of $z$ and agree
# with the radial $H_z$ calculation. This tests the actual silver/alumina interfaces
# with the same finite transverse source spectrum, independently of the finite
# end faces that will be introduced afterward. Total powers are divided by the
# periodic cell height before comparison with power per unit length.
#
# Zero Bloch phase means periodicity, not necessarily axial constancy: it still
# permits harmonics $e^{i2\pi nz/L}$ for every integer $n$. Continuous translation
# symmetry of the source and material selects $n=0$ in the exact problem. An
# unstructured tetrahedral mesh need not preserve that continuous symmetry, so
# spurious axial harmonics can appear at finite resolution. This is the translational
# counterpart of the angular-sector checks in Notebooks 02 and 07.
#
# Checking only an axial average would miss spurious axial variation. Acceptance
# therefore uses all sampled field components on the complete cylindrical probe
# surface, together with the axial variation, source work, outgoing power, and
# positive material absorption. Separate controls change the period height, element
# mesh, polynomial order, integration order, curved geometry, and outgoing absorber.
# For each of $u=H_z,e_r,e_\phi$, the full-surface error is
# $[\sum_{j\ell}w_j|u(z_j,\phi_\ell)-u_{\rm ref}(\phi_\ell)|^2/
# \sum_\ell|u_{\rm ref}(\phi_\ell)|^2]^{1/2}$, with normalized axial Gauss weights
# $\sum_jw_j=1$. This componentwise surface norm differs from B4's sampled vector norm.
# In the independent-controls figure, the left panel supplies this full-surface gate;
# the right panel compares **axially averaged** fields between two numerical runs.
# The latter remains a diagnostic and cannot replace the former.
#
# The initial mapped-absorber implementation did not reproduce vacuum. Its errors
# and failed receipts are preserved. An independent transformation-optics tensor
# implements radial stretching while leaving the periodic axial coordinate unchanged.
# This alternative converges to the independent radial reference. The failed path
# is an implementation diagnostic; it is not, by itself, a demonstrated library bug.
# The final acceptance receipt below distinguishes passed controls from retained
# failures without replacing full-surface errors by their smaller axial averages.
# The longer-period case needed sixth-order elements after two fifth-order attempts
# remained above target. The tolerances were not changed.

# %%
periodic_acceptance=json.loads((RESULTS/'fem3d_extruded/acceptance.json').read_text())
check('Periodic vector FEM: complete declared acceptance',int(not periodic_acceptance['all_passed']),0)
check('Periodic vector FEM: independent C++ / radial reference',periodic_acceptance['cpp_radial_error'],1e-3)
for row in periodic_acceptance['physical_controls']:
    check(row['name']+': full cylindrical surface',row['full_surface_error'],1e-3)
    check(row['name']+': all reference powers',list(row['reference_power_error'].values()),1e-3)
    check(row['name']+': spurious axial variation',row['axial_variation'],1e-3)
    check(row['name']+': forbidden vector components',row['forbidden_vector_fraction'],1e-3)
for name,description in [
    ('periodic_3d_convergence','Vacuum and explicit-layer periodic vector FEM converge toward independent radial complex fields, powers, and axial invariance.'),
    ('periodic_3d_controls','Independent periodic FEM controls include the full cylindrical field surface and three powers. Both fifth-order longer-period failures are retained, alongside the passing sixth-order refinement.')]:
    figure_paths.extend([f'figures/08_{name}.png',f'figures/08_{name}.svg'])
    display(Image(filename=str(FIGURES/f'08_{name}.png')),metadata={'image/png':{'alt':description},'alt':description})
display(Markdown('| Periodic control | Largest full-surface error | Largest power error | Axial variation |\n|---|---:|---:|---:|\n'+
    '\n'.join(f"| {r['name']} | {max(r['full_surface_error']):.3e} | {max(r['reference_power_error'].values()):.3e} | {r['axial_variation']:.3e} |" for r in periodic_acceptance['physical_controls'])))

# %% [markdown]
# ## B6. From a closed near-field surface to outgoing radiation
#
# An exterior field slice is not yet a radiation pattern. For a closed surface in
# vacuum, the equivalent currents are $\mathbf J_s=\hat{\mathbf n}_s\times\mathbf H$
# and $\mathbf M_s=-\hat{\mathbf n}_s\times\mathbf e$. Their Fourier integrals
# $\widehat{\mathbf J}_s(\hat{\mathbf n})$ and
# $\widehat{\mathbf M}_s(\hat{\mathbf n})$ include
# $e^{-ik_0\hat{\mathbf n}\cdot\mathbf r_s}dA_s$. The asymptotic electric amplitude is
#
# $$\mathbf F(\hat{\mathbf n})=\frac{ik_0}{4\pi}
# \left[\widehat{\mathbf J}_s-\hat{\mathbf n}
# (\hat{\mathbf n}\cdot\widehat{\mathbf J}_s)
# -\hat{\mathbf n}\times\widehat{\mathbf M}_s\right],\qquad
# \mathbf e(r\hat{\mathbf n})\sim\frac{e^{ik_0r}}{r}\mathbf F(\hat{\mathbf n}).$$
#
# Consequently $dP/d\Omega=|\mathbf F|^2/2$ is a positive **radiated** power density.
# This positivity follows from the outgoing far field; it is not obtained by
# clipping signed radial flux near the device. The helper is checked against the
# complete complex field of a displaced, elliptically polarized magnetic dipole
# using two different enclosing surfaces, plus its known total radiation.
# Radiation errors use the solid-angle-weighted vector norm
# $[\int|\Delta\mathbf F|^2d\Omega/\int|\mathbf F_{\rm ref}|^2d\Omega]^{1/2}$.
#
# For the finite device, collection means the polarization-summed power within a
# circular cone of half-angle $60^\circ$ about $+x$. Its solid angle is $\pi$.
# We refine this cone integral separately from the integral over the complete
# sphere. Dividing cone power by actual source work gives collection efficiency
# at fixed total work. This is **not** Notebook 06's image-forming operator or a
# two-source resolution measurement; it is a declared three-dimensional power
# measurement. Any image claim would additionally require vector collection optics,
# a pixel model, and independent single-source calibration.
#
# Surface sampling, the position of the enclosing surface, and the FEM solution
# itself have separate refinement controls. Side-versus-end-face flux is useful for
# understanding a particular observation surface, but that partition changes when
# the surface moves. Far-field directions provide a surface-independent description
# once the field and surface integration have converged. The same closed-surface
# principle is illustrated in the [Meep near-to-far documentation](https://meep.readthedocs.io/en/latest/Python_Tutorials/Near_to_Far_Field_Spectra/).

# %%
radiation_names=['fem3d_vacuum_p4_curve5','fem3d_vacuum_p5_curve3','fem3d_vacuum_p6_curve5','fem3d_vacuum_p7_curve5']
radiation_rows=[json.loads((RESULTS/(name+'_radiation.json')).read_text()) for name in radiation_names]
fig,axes=plt.subplots(1,2,figsize=(11.9,4.3))
orders_far=[4,5,6,7]
axes[0].semilogy(orders_far,[r['vacuum_complex_far_field_error'] for r in radiation_rows],'o-',color=BLUE,label='complex radiation amplitude')
axes[0].semilogy(orders_far,[r['vacuum_far_power_error'] for r in radiation_rows],'s-',color=ORANGE,label='total radiated power')
axes[1].semilogy(orders_far,[r['surface_to_far_power_difference'] for r in radiation_rows],'o-',color=GREEN,label='surface vs far-field power')
axes[1].semilogy(orders_far,[r['angular_quadrature_difference'] for r in radiation_rows],'s-',color=BLUE,label='whole-sphere quadrature')
axes[1].semilogy(orders_far,[r['cone_quadrature_difference'] for r in radiation_rows],'^-',color=PURPLE,label='collection-cone quadrature')
for ax in axes:
    ax.axhline(1e-3,color=INK,lw=1,ls='--')
    ax.set(xlabel='Vector element polynomial order p',ylabel='Normalized error / difference',xticks=orders_far)
    ax.legend(fontsize=9)
axes[0].set_title('Radiation vs exact finite-source Fourier field')
axes[1].set_title('Independent surface and angular measurements')
save_figure(fig,'fem3d_radiation_controls','Complex outgoing radiation is checked against the exact bounded-source Fourier transform. Whole-sphere and collection-cone quadrature are refined independently; agreement of integrated powers does not replace vector-field convergence.')
for key in ['vacuum_complex_far_field_error','vacuum_far_power_error','surface_to_far_power_difference',
            'angular_quadrature_difference','cone_quadrature_difference']:
    check('Vacuum radiation: '+key,radiation_rows[-1][key],1e-3)
for surface,row in radiation_rows[-1]['surface_controls'].items():
    for key in ['complex_field_difference','radiation_relative_difference','collection_relative_difference']:
        check(surface+': '+key,row[key],1e-3)

# %% [markdown]
# ## B7. The finite device introduces a new convergence problem
#
# Truncating the layered cylinder in $z$ adds material end faces and their edges.
# It removes continuous axial translation symmetry: a single conserved propagation
# constant $\beta$ no longer describes the finite scattering problem. A circular
# finite cylinder still has continuous rotations about its axis, however, so its
# angular sectors remain separate. The selected $\cos(2\phi)$ corrugation retains
# the corresponding discrete rotational selection rule from Notebook 07. Curvature,
# finite height, and angular symmetry breaking are distinct physical changes.
#
# The finite-source vacuum and periodic material controls are necessary prerequisites.
# They cannot certify fields at the new material end faces. We therefore begin with
# the **same height-1 circular device** at two adjacent element orders, keeping its
# physical geometry, mesh, source, and absorber fixed. No fitted complex amplitude or
# phase aligns the solutions before comparison. The plot reports observed numerical
# differences; it is not an error bound relative to an unknown exact finite-device field.
#
# This first pair fails the declared target. The power balance is much smaller than
# several field and radiation differences: absorption accounts for most of the work,
# so normalizing an energy residual by source work can obscure a larger fractional
# error in the weaker outgoing radiation. Accurate absorption or a small algebraic
# residual therefore cannot replace convergence of the outgoing fields.

# %%
device_refinement=json.loads((RESULTS/'fem3d_device_h1_circular_p6_p7_attempt1_refinement.json').read_text())
device_p7=json.loads((RESULTS/'fem3d_device_h1_circular_p7_attempt1.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(12.6,4.0))
groups=[('Sampled complex vectors',device_refinement['field_differences']),
        ('Individual integrated powers',device_refinement['power_differences']),
        ('Outgoing measurement',device_refinement['radiation_differences'])]
names={'circle_E':'circle E','circle_H':'circle H','sphere_E':'sphere E','sphere_H':'sphere H',
       'source_work':'source work','radiation':'closed-surface output','volume_absorption':'absorption',
       'complex_amplitude':'complex far field','radiated_power':'far-field power',
       'collected_power':'cone power','collection_efficiency':'collection / work'}
for ax,(title,values) in zip(axes,groups):
    labels=[names[key] for key in values]
    x=np.arange(len(values))
    ax.bar(x,list(values.values()),color=[ORANGE if value>1e-3 else GREEN for value in values.values()],width=.65)
    ax.axhline(1e-3,color=INK,ls='--',lw=1)
    ax.set_yscale('log');ax.set_ylim(5e-5,.06)
    ax.set_xticks(x,labels,rotation=28,ha='right')
    ax.set(title=title,ylabel='p6–p7 difference / p7 norm')
fig.suptitle('First finite-device refinement · accuracy gate remains unresolved',fontsize=14)
save_figure(fig,'finite_device_first_refinement','The first height-1 circular device fails the0.1% numerical target in complex fields and several outgoing powers. Absorption is more stable, illustrating that individual observables require separate convergence.')
display(Markdown(f"The largest sampled field difference is **{max(device_refinement['field_differences'].values()):.3%}**, "
    f"and the solid-angle-weighted far-field difference is **{device_refinement['radiation_differences']['complex_amplitude']:.3%}**. "
    f"The p7 energy residual, divided by source work, is only **{abs(device_p7['energy_residual']):.3%}**. "
    "This device has **not** passed the full-wave accuracy gate."))

# %% [markdown]
# There is also an independent measurement issue. At fixed FEM coefficients,
# changing only surface sampling changes the extracted complex radiation. A global
# Gauss rule crosses the unstructured mesh's element boundaries, where the recovered
# electric-field approximation need not be perfectly continuous. We preserve the
# complete numerical field and refine composite surface panels independently in
# axial, radial, and angular directions, including shifted angular nodes. Both
# enclosing surfaces need their own integration control before their difference
# can be attributed to the Maxwell discretization. Interpolating an existing surface
# grid would not constitute that independent check.
#
# The actual p6–p7 near-field differences still require a better Maxwell
# approximation; surface integration cannot repair them. The next bounded control
# concentrates mesh resolution near the material end edges while preserving the
# sharp-edge geometry and fixed source. The other heights remain pending until
# the finite-device controls establish the requested accuracy. No finite-height
# imaging or collection improvement is inferred from these pilot fields.

# %% [markdown]
# The fixed-coefficient measurement experiment is now complete. Its independently
# refined composite panels pass the target on **both** cylinders, including
# shifted angular nodes and the individual cap/side powers on each unchanged
# surface. Their remaining mutual discrepancy exceeds the measured sampling changes.
# The partition between caps and side is deliberately not required to remain
# unchanged when the cylinder moves: that partition is geometric, whereas the
# complete outgoing field should be independent of the enclosing vacuum surface.

# %%
surface_audit=json.loads((RESULTS/'fem3d_p6_surface_audit_attempt1/summary.json').read_text())
surface_comparisons=surface_audit['comparisons']
fig,ax=plt.subplots(figsize=(10.4,5.1))
y=np.arange(len(surface_comparisons))
for offset,key,color,label in [(-.15,'complex_amplitude',BLUE,'complex far-field norm'),
                              (0.,'radiated_power',ORANGE,'total radiated power'),
                              (.15,'collected_power',GREEN,'collected cone power')]:
    ax.scatter([row['changes'][key] for row in surface_comparisons],y+offset,color=color,label=label,s=38,zorder=3)
ax.axvline(1e-3,color=INK,ls='--',lw=1,label='declared target')
ax.set_yticks(y,[row['control'] for row in surface_comparisons])
ax.set(xscale='log',xlabel='Normalized measurement difference',
       title='Fixed p6 field · refine integration, then move the surface',xlim=(3e-7,.008))
ax.invert_yaxis();ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2,fontsize=9)
save_figure(fig,'finite_surface_quadrature','Composite surface quadratures converge independently on both cylinders. Moving between those converged surfaces still changes the complex radiation above target, exposing residual Maxwell discretization error.')
display(Markdown(f"Same-surface quadrature controls: **{'passed' if surface_audit['quadrature_passed'] else 'unresolved'}**. "
    f"Independent-surface field comparison: **{'passed' if surface_audit['surface_position_passed'] else 'unresolved'}**. "
    "This is a measurement audit with fixed FEM coefficients, not complete device acceptance."))

# %% [markdown]
# ## Reproducibility and current status
#
# The passing reference checks and the failed device experiments are recorded
# separately. The former establish the equations, material implementation, vector
# symmetries, and measurement operations in their exercised regimes. The latter
# prevent an unsupported finite-device conclusion. The source code, immutable
# numerical snapshots, raw complex fields, and failed attempts remain available
# beside this notebook. Rebuilding this reading copy uses stored outputs; it does
# not repeat a matrix factorization or launch the remaining heights.

# %%
evidence=[RESULTS/'nb08_fem_part_a_summary.json',RESULTS/'fdtd_material_control_reproduced.json',
          RESULTS/'fem3d_extruded/acceptance.json',RESULTS/'fem3d_vacuum_acceptance.json',
          RESULTS/'fem3d_device_h1_circular_p6_p7_attempt1_refinement.json',
          RESULTS/'fem3d_device_h1_circular_p7_attempt1.json',
          RESULTS/'fem3d_p6_surface_audit_attempt1/summary.json']
evidence.extend(RESULTS/(name+'_radiation.json') for name in radiation_names)
progress=dict(schema='nb08-progress-v1',status='finite_device_accuracy_unresolved',
              reference_checks=checks,all_reference_checks_passed=all(row['passed'] for row in checks),
              finite_device_refinement_passed=device_refinement['refinement_passed'],
              finite_device_surface_quadrature_passed=surface_audit['quadrature_passed'],
              finite_device_surface_invariance_passed=surface_audit['surface_position_passed'],
              complete_device_acceptance=False,figure_paths=figure_paths,
              remaining='Actual-device accuracy, independent controls, six-device height family, and final synthesis',
              evidence_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in evidence},
              source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                             for name in ['_build/nb08.py','fem.py','materials.py','radiation.py']})
(RESULTS/'nb08_progress_summary.json').write_text(json.dumps(progress,indent=2)+'\n')
print(f"{len(checks)} reference checks passed; the finite-device accuracy gate remains unresolved.")
