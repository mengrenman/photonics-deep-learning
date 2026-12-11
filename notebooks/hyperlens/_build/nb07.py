# %% [markdown]
# # Breaking circular symmetry: which angular channels can talk?
#
# A perfectly concentric hyperlens preserves every signed angular label $m$ separately.
# A controlled ripple changes that rule. It can transfer angular momentum between the field
# and the device, redirect a source's radiation, or change the phase relationships that an
# image needs. Symmetry predicts which conversions are allowed; it does not promise that
# the conversion is useful, efficient, or large.
#
# We derive the **first shape derivative** of the exact layered Maxwell solution. Then we
# compare two-fold and four-fold corrugations, account for source work and material loss,
# and pass the outgoing fields through the same declared collection optics as Notebook 06.
# Independent C++ FEM checks distinguish a numerical error from a finite-amplitude correction
# omitted by the first-order model.
#
# **Scope.** These are infinitely long cylinders with $H_z$ polarization and $e^{-i\omega t}$.
# A Taylor approximation in interface displacement is not a nonlinear full-wave solution.
# We retain absolute amplitudes and source backaction, identify the small parameter, and
# do not infer a resolved image from angular conversion or an interference minimum alone.

# %%
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.special import hankel1
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Circle
from IPython.display import display, Markdown, Image

from materials import constituents, provenance
from perturbation import CorrugatedStack
from evanescent import cylindrical_profile
from imaging import (source_spectrum, source_work, collection_operator,
                     refine_single_source, visual_resolution)

ROOT = Path.cwd()
FIGURES, RESULTS = ROOT/"figures", ROOT/"results"
FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
K0, A, B, RHO, M = 2*np.pi, .6, 1.4, .45, 36
EDGES = np.linspace(A, B, 5)
EPS_AG, EPS_AL = map(complex, constituents())
EPS = np.array([EPS_AG, EPS_AL, EPS_AG, EPS_AL])
ORDERS = np.arange(-M, M+1)
AMPLITUDES = [.005, .01, .02]
BLUE, ORANGE, GREEN, PURPLE = "#2467a6", "#d56b36", "#168479", "#8257a6"
PAPER, INK = "#fbfaf7", "#253444"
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
        path = FIGURES/f"07_{name}.{extension}"
        fig.savefig(path)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
        figure_paths.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    display(Image(filename=str(FIGURES/f"07_{name}.png")),
            metadata={"image/png": {"alt": description}, "alt": description})


def ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


models = {n: CorrugatedStack(ORDERS, K0, EDGES, EPS, n) for n in (2, 4)}
print(f"Python {platform.python_version()}; NumPy {np.__version__}; SciPy {scipy.__version__}")
print(f"Silver epsilon: {EPS_AG}; alumina epsilon: {EPS_AL}")

# %% [markdown]
# ## 1. One compact device and one bounded family of deformations
#
# The compact full-wave comparison uses $a=0.6$, $b=1.4$, source radius $\rho=0.45$,
# and four layers of equal radial thickness $0.2$. Moving outward, they are silver,
# alumina, silver, alumina. This is a new, explicitly stated geometry; its performance
# is not inherited from the larger device in Notebooks 04–06. Lengths are in the common
# reference wavelength, $0.365\,\mu\mathrm m$. The dispersive constituent models and
# frequency are unchanged. Their published fits are not a measured thin-film sample.
# Each point source denotes a scalar outgoing $H_0^{(1)}(k_0|\mathbf r-\mathbf r_s|)$
# excitation of $H_z$, with the axial magnetic-line-source interpretation established in
# Notebook 03. It is not an axial electric-current excitation, which would require a different
# polarization problem. Coherent source amplitudes and relative phases are held fixed before
# calculating their total work.
#
# All five material interfaces move according to
#
# $$R_j(\phi)=R_j+\delta\cos[N(\phi-\alpha)],\qquad N=2\text{ or }4.$$
#
# The primary orientation is $\alpha=0$, with $\delta=0.005,0.01,0.02$ and selected
# negative displacements. Equal displacement at each angle preserves the radial layer
# thicknesses exactly. The smallest source-to-interface radial gap is at least
# $a-|\delta|-\rho=0.13$ for the largest displacement. This keeps sources outside material.
# The slope scale is $N|\delta|/a$; displacement must also be small relative to layer and
# field-variation scales. A small fraction of a wavelength alone is not a convergence test.
#
# The cosine geometry retains vertical mirrors: its point group is $C_{Nv}$. The rotation
# subgroup implies the **exact** selection rule $n-m=jN$. At first order in a single cosine,
# only $n=m\pm N$ is generated. Higher allowed shifts require higher orders of the shape
# response. A forbidden amplitude that is zero by construction in a reduced model is not
# evidence that a separate numerical mesh respects the same symmetry.

# %%
geometry_phi = np.linspace(0, 2*np.pi, 1201)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, harmonic, delta, title in zip(axes, (0, 2, 4), (0, .02, .02),
        ("Circular reference", r"$C_{2v}$: two-fold ripple", r"$C_{4v}$: four-fold ripple")):
    for j in range(4, -1, -1):
        radius = EDGES[j]+delta*np.cos(harmonic*geometry_phi)
        color = PAPER if j == 0 else ("#adc9d8" if (j-1)%2 else "#bc9a7b")
        ax.fill(radius*np.cos(geometry_phi), radius*np.sin(geometry_phi), color=color,
                edgecolor=INK, lw=.8)
    for angle in (-.13, .13):
        ax.scatter(RHO*np.cos(angle), RHO*np.sin(angle), color=ORANGE, s=35, zorder=5)
    ax.set(aspect="equal", xlim=(-1.55,1.55), ylim=(-1.55,1.55),
           xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$", title=title)
    ax.grid(False)
save_figure(fig, "geometry", "Circular and weakly corrugated compact silver/alumina devices with the same four radial layer thicknesses and two interior sources.")

# %% [markdown]
# ## 2. Differentiate the interface conditions, including its tilted normal
#
# Let $[g]=g_+-g_-$ mean the outer material trace minus the inner trace. In each
# isotropic region, $h=H_z/H_\star$ satisfies the scalar Maxwell equation. The interface
# conditions are continuity of $h$ and of $(1/\varepsilon)\partial_n h$. Write
# $h=h^{(0)}+\delta h^{(1)}+O(\delta^2)$ and put $f(\phi)=\cos[N(\phi-\alpha)]$.
# Expanding the conditions at the original radius $R$ gives
#
# $$[h^{(1)}]=-f[\partial_r h^{(0)}],$$
# $$[\varepsilon^{-1}\partial_r h^{(1)}]
# =-f[\varepsilon^{-1}\partial_r^2h^{(0)}]
# +\frac{f'}{R^2}[\varepsilon^{-1}\partial_\phi h^{(0)}].$$
#
# The last term comes from the tilted normal. Dropping it would give the wrong angular
# coupling. For input order $m$ and output order $n$, use the circular radial equation
# and the continuous state $q=R h'/\varepsilon$ to obtain
#
# $$[h_n^{(1)}]_{m}=-\frac{f_{n-m}}{R}[\varepsilon]q_m^{(0)},\qquad
# [q_n^{(1)}]_{m}=-\frac{mn}{R}f_{n-m}[\varepsilon^{-1}]h_m^{(0)}.$$
#
# Here $f_{+N}=e^{-iN\alpha}/2$ and $f_{-N}=e^{iN\alpha}/2$. Both source excitation
# and radial propagation remain in the calculation: $h_m^{(0)},q_m^{(0)}$ are the
# **matched layered fields**, not an incident field with reflections discarded.
#
# We solve these jump conditions with two independent radial solutions for each target $n$:
# $v_n$, regular at the core axis, and $u_n$, outgoing outside the shell. Their state
# determinant $D_n=v_hu_q-v_qu_h$ is radius-independent between and across the circular
# interfaces. A jump $d=(d_h,d_q)$ contributes
#
# $$C_n^{(1)}=\frac{v_h d_q-v_q d_h}{D_n},\qquad
# A_n^{(1)}=\frac{u_h d_q-u_q d_h}{D_n}.$$
#
# The first multiplies $u_n$ outside that interface; the second multiplies the regular
# solution inside it. Sum the five interfaces. This is a first-order boundary-value
# solution with the same fixed source and outgoing condition as the circular reference.
# Exterior coefficients use the basis $H_{|n|}^{(1)}(k_0r)/H_{|n|}^{(1)}(k_0b)$.
# After corrugation, $b$ is only its normalization reference: parts of that original circle
# can lie inside material. All actual exterior comparisons use $R=1.6$, outside every interface.

# %%
selection_rows = []
for harmonic, model in models.items():
    difference = ORDERS[:, None]-ORDERS[None, :]
    forbidden = abs(difference) != harmonic
    check(f"N={harmonic}: first-order support is m to m±N", model.outer_derivative[forbidden], 0.)
    check(f"N={harmonic}: mirror-related channel derivatives agree",
          np.max(abs(model.outer_derivative-model.outer_derivative[::-1, ::-1])) /
          np.max(abs(model.outer_derivative)), 2e-12)
    selection_rows.append(dict(N=harmonic, forbidden_max=float(np.max(abs(model.outer_derivative[forbidden])))))

display_orders = np.arange(-8, 9)
display_index = np.searchsorted(ORDERS, display_orders)
# Equal incident magnetic trace on the original inner circle is a declared
# visualization normalization. It is not equal total source work.
incident_trace_scale = 1/hankel1(abs(display_orders), K0*A)
conversion = {}
for harmonic, model in models.items():
    derivative = model.outer_derivative[np.ix_(display_index, display_index)]
    conversion[harmonic] = .01*np.sqrt(np.pi/K0*model.currents[display_index, None]) * derivative * incident_trace_scale
nonzero = np.concatenate([abs(c)[abs(c)>0] for c in conversion.values()])
color_norm = LogNorm(max(nonzero.min(), nonzero.max()*1e-6), nonzero.max())
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, harmonic in zip(axes, (2, 4)):
    image = ax.imshow(np.ma.masked_equal(abs(conversion[harmonic]), 0), origin="lower",
                      extent=(-8.5,8.5,-8.5,8.5), norm=color_norm, cmap="magma", interpolation="nearest")
    ax.set(xlabel="Input angular label m", ylabel="Output angular label n",
           title=rf"$N={harmonic}$: allowed sidebands at first order")
    ax.grid(False)
fig.colorbar(image, ax=axes, label=r"Outgoing power amplitude, $\delta=0.01$; unit incident trace")
save_figure(fig, "conversion_magnitude", "Complex-channel conversion magnitudes with a common logarithmic scale, incident trace normalization, and exact first-order selection bands.")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, harmonic in zip(axes, (2, 4)):
    phase = np.ma.array(np.angle(conversion[harmonic]), mask=abs(conversion[harmonic])==0)
    image = ax.imshow(phase, origin="lower", extent=(-8.5,8.5,-8.5,8.5),
                      vmin=-np.pi, vmax=np.pi, cmap="twilight", interpolation="nearest")
    ax.set(xlabel="Input angular label m", ylabel="Output angular label n",
           title=rf"$N={harmonic}$: conversion also changes phase")
    ax.grid(False)
fig.colorbar(image, ax=axes, ticks=[-np.pi,0,np.pi], label="Phase of the converted power amplitude (rad)")
save_figure(fig, "conversion_phase", "Phase of each nonzero first-order conversion, distinguishing allowed coupling from faithful phase transfer.")

# %% [markdown]
# ## 3. Check the approximation before interpreting an image
#
# The independent tests compare the shape derivative with centered finite differences of
# **exact shifted circular interfaces**. That control uses $f=1$, not an angular ripple,
# and verifies the signs and both source/exterior normalizations without another perturbation
# implementation. Other controls remove every material contrast, reconstruct every interface
# jump, and check rotation covariance. These are distinct from the algebraic zero pattern above.
#
# For the actual corrugation, we refine the angular basis independently of the radial solver.
# This matters especially for source work: weak high-order exterior radiation does not imply
# that high-order fields near the source contribute negligibly to absorption and backaction.

# %%
primary_source = source_spectrum(ORDERS, K0, RHO, [-.13,.13])
budgets = {n: model.power_variations(primary_source, quadrature_order=40) for n, model in models.items()}
refinement_rows = []
cutoff_models = {}
for harmonic in (2,4):
    reference = budgets[harmonic]
    for maximum in (20,28,36):
        if maximum == M:
            model = models[harmonic]
        else:
            model = CorrugatedStack(np.arange(-maximum,maximum+1), K0, EDGES, EPS, harmonic)
        if maximum == 28:
            cutoff_models[harmonic] = model
        source = source_spectrum(model.orders, K0, RHO, [-.13,.13])
        budget = model.power_variations(source, quadrature_order=32)
        refinement_rows.append(dict(N=harmonic, cutoff=maximum,
            source_work_error=abs(budget["source_0"]-reference["source_0"])/reference["source_0"],
            derivative_error=abs(budget["source_1"]-reference["source_1"])/max(abs(reference["source_1"]),1e-300)))
    final = refinement_rows[-2]
    check(f"N={harmonic}: source work converged from |m|≤28 to 36", final["source_work_error"], 1e-6)
    check(f"N={harmonic}: shape derivative converged from |m|≤28 to 36", final["derivative_error"], 1e-6)
    finer = CorrugatedStack(ORDERS, K0, EDGES, EPS, harmonic, rtol=3e-12, atol=3e-14, max_step=.0125)
    old_c = models[harmonic].outer_derivative@primary_source
    fine_c = finer.outer_derivative@primary_source
    check(f"N={harmonic}: independent radial refinement of converted source field",
          np.linalg.norm(fine_c-old_c)/np.linalg.norm(fine_c), 1e-7)
fig, axes = plt.subplots(1,2,figsize=(10.5,3.7))
for harmonic, color in ((2,BLUE),(4,ORANGE)):
    rows = [row for row in refinement_rows if row["N"]==harmonic and row["cutoff"]<M]
    axes[0].semilogy([r["cutoff"] for r in rows], [r["source_work_error"] for r in rows], "o-", color=color, label=f"N={harmonic}")
    axes[1].semilogy([r["cutoff"] for r in rows], [r["derivative_error"] for r in rows], "o-", color=color, label=f"N={harmonic}")
for ax in axes:
    ax.axhline(1e-6,color=INK,ls=":",lw=1)
    ax.set(xlabel="Angular cutoff M", ylabel="Relative difference from M=36")
    ax.legend()
axes[0].set_title("Actual source work")
axes[1].set_title("First variation of source work")
save_figure(fig,"reduced_convergence","Separate angular refinement of source work and its first variation, compared with the final angular cutoff.")

# %%
worst_work_cutoff_error = 0.
for harmonic in (2,4):
    for center in (0.,.12):
        for half_angle in (.13,.25,.45):
            for phase in (0.,np.pi/2,np.pi):
                for delta in (-.01,.02):
                    values=[]
                    for model in (cutoff_models[harmonic],models[harmonic]):
                        s=source_spectrum(model.orders,K0,RHO,[center-half_angle,center+half_angle],[1,np.exp(1j*phase)])
                        _,regular=model.coefficients(s,delta)
                        values.append(source_work(s,regular,K0))
                    worst_work_cutoff_error=max(worst_work_cutoff_error,abs(values[0]-values[1])/abs(values[1]))
check("Angular source-work refinement over all placements, separations, and coherent phases",
      worst_work_cutoff_error,1e-6)

# %% [markdown]
# ## 4. Moving boundaries contribute to the loss budget
#
# Keeping the source strength fixed does not keep its work fixed. With core field
# $S_m H_{|m|}^{(1)}+B_mJ_{|m|}$, the normalized work is
# $P_{\rm src}=2k_0^{-1}\sum_m(|S_m|^2+\operatorname{Re}S_m^*B_m)$.
# Outgoing power is $P_{\rm out}=\pi k_0^{-1}\sum_m\mathcal J_m|C_m|^2$.
# The powers are per unit axial length, in units $Z_0H_\star^2\lambda_0$.
#
# The first variation of absorption has **two** parts: the field changes inside every
# original layer, and each moving interface replaces a thin strip of one material by the
# other. The latter is $\int f R(w_--w_+)d\phi$, where
# $w=(k_0/2)\operatorname{Im}\varepsilon\,|\mathbf e|^2$ uses the proper one-sided
# electric field. Omitting this boundary term breaks the first-order budget.
# We independently integrate both parts and require
#
# $$P_{\rm src}^{(0)}=P_{\rm out}^{(0)}+P_{\rm abs}^{(0)},\qquad
# P_{\rm src}^{(1)}=P_{\rm out}^{(1)}+P_{\rm abs}^{(1)}.$$
#
# The squared first-order field also contains terms proportional to $\delta^2$. Keeping
# those in a positive detector signal is useful, but does not supply the missing second-order
# field. We therefore distinguish a positive signal from the approximate field from a fully
# second-order-accurate prediction, and compare finite amplitudes with FEM below.

# %%
for harmonic, budget in budgets.items():
    check(f"N={harmonic}: circular source/output/Joule budget", budget["balance_0"]/budget["source_0"], 1e-7)
    check(f"N={harmonic}: first-order source/output/Joule budget",
          budget["balance_1"]/max(abs(budget["source_1"]),1), 1e-7)
fig, axes = plt.subplots(1,2,figsize=(11,3.8))
for ax, harmonic in zip(axes,(2,4)):
    budget=budgets[harmonic]
    labels=["Source","Radiation","Bulk loss","Moving boundary"]
    values=[budget["source_1"],budget["output_1"],budget["absorption_1_bulk"],budget["absorption_1_surface"]]
    ax.bar(np.arange(4),values,color=[BLUE,ORANGE,GREEN,PURPLE])
    ax.axhline(0,color=INK,lw=.8)
    ax.set(xticks=np.arange(4),xticklabels=labels,ylabel=r"First variation $dP/d\delta$",
           title=f"N={harmonic}: radiation + both loss terms = source")
    ax.tick_params(axis="x",labelsize=9)
save_figure(fig,"power_variation","First variations of source work, outgoing radiation, bulk loss, and the moving-interface loss contribution.")

# %% [markdown]
# ## 5. A common detector, coherent and incoherent sources
#
# We retain the declared ideal collection optic: a $60^\circ$ half-aperture around $+x$,
# norm-preserving polarization matching, a fixed focus phase with $x=\rho=0.45$, and
# square-law pixels on $u\in[-6,6]$. No exterior-circle intensity is substituted for this
# image. The same optic acts on the circular and corrugated outgoing fields.
#
# Sources have half-separations $0.13,0.25,0.45$ radians, at centers $0$ and $0.12$.
# We include relative phases $0,\pi/2,\pi$ and an incoherent sum of the two separately
# calculated images and source works. A fixed-work comparison rescales the entire coherent
# source vector together; an incoherent mixture is normalized after summing its works.
# The single-source alternative has free nonnegative brightness and a continuously refined
# angle over the entire source circle, including the back side and the periodic angular seam.
# Expected peak positions come from separate single-source responses through the same device.
# An interference null or a better least-squares residual alone is not a resolution claim.

# %%
collection = collection_operator(ORDERS,K0,B,focus_x=RHO,pupil_order=256)
pixel_centers=(collection.pixel_edges[:-1]+collection.pixel_edges[1:])/2
device_cases=[dict(name="circular",N=2,delta=0.)]
for harmonic in (2,4):
    for delta in [.005,.01,.02,-.01]:
        device_cases.append(dict(name=f"N{harmonic}_d{delta:+.3f}",N=harmonic,delta=float(delta)))
image_rows, images, primary_images = [], {}, {}
fit_angles=np.linspace(-np.pi,np.pi,721,endpoint=False)
for case in device_cases:
    model,delta=models[case["N"]],case["delta"]
    transfer=np.diag(model.circular_outer)+delta*model.outer_derivative
    core_transfer=np.diag(model.circular_core)+delta*model.core_derivative
    def single_image(angle):
        s=source_spectrum(ORDERS,K0,RHO,[angle])
        return collection.measure(transfer@s)["pixels"]
    templates=np.stack([single_image(angle) for angle in fit_angles],axis=1)
    for center in (0.,.12):
        for half_angle in (.13,.25,.45):
            angles=[center-half_angle,center+half_angle]
            singles=[source_spectrum(ORDERS,K0,RHO,[angle]) for angle in angles]
            single_signals=[collection.measure(transfer@s) for s in singles]
            expected=[float(pixel_centers[np.argmax(signal["pixels"])]) for signal in single_signals]
            for coherence,phase in (("in_phase",0.),("quadrature",np.pi/2),("out_of_phase",np.pi),("incoherent",None)):
                if phase is None:
                    signal={key:sum(part[key] for part in single_signals) for key in ("pixels","pupil_power","detector_power")}
                    work=sum(source_work(s,core_transfer@s,K0) for s in singles)
                else:
                    s=singles[0]+np.exp(1j*phase)*singles[1]
                    signal=collection.measure(transfer@s)
                    work=source_work(s,core_transfer@s,K0)
                if work <= 0:
                    raise AssertionError("The first-order source work is not positive in this case.")
                fit=refine_single_source(signal["pixels"],templates,fit_angles,single_image,periodic=True)
                gate=visual_resolution(signal["pixels"],pixel_centers,expected)
                row={**case,"center":center,"half_angle":half_angle,"coherence":coherence,
                     "source_work_linear":work,"collected_power":signal["pupil_power"],
                     "detector_power":signal["detector_power"],"collection_efficiency_approx":signal["pupil_power"]/work,
                     "single_source_residual":fit["relative_residual"],"best_single_angle":fit["angle"],
                     "fit_refinement_change":fit["grid_to_refined_change"],
                     "calibrated_peak_positions":expected,**gate}
                image_rows.append(row)
                if center==0 and half_angle==.13:
                    key=f"{case['name']}_{coherence}"
                    images[key]=signal["pixels"]
                    if coherence=="in_phase":
                        primary_images[case["name"]]=(signal["pixels"],work,fit["image"])
    print(f"Measured {case['name']} with all declared phase, separation, and placement controls")

# %%
fig, axes=plt.subplots(1,3,figsize=(12.8,3.8))
for name,color,label in (("circular",INK,"Circular"),("N2_d+0.010",BLUE,"N=2, δ=.01"),("N4_d+0.010",ORANGE,"N=4, δ=.01")):
    pixels,work,fit=primary_images[name]
    axes[0].plot(pixel_centers,pixels,color=color,label=label,lw=2)
    axes[1].plot(pixel_centers,pixels/work,color=color,label=label,lw=2)
    axes[2].plot(pixel_centers,pixels-fit,color=color,label=label,lw=2)
for ax in axes:
    ax.set(xlim=(-2,2),xlabel=r"Detector coordinate $u/\lambda_0$")
    ax.legend(fontsize=8)
axes[0].set(title="Same source strengths",ylabel="Power in each pixel")
axes[1].set(title="One unit of total source work",ylabel="Pixel power / total source work")
axes[2].set(title="Departure from a fitted single source",ylabel="Pair signal − fitted single signal")
save_figure(fig,"detector_comparison","Absolute and fixed-total-work detector images plus residuals from a fitted single-source alternative for the in-phase primary pair.")
fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
for ax,coherence,title in zip(axes.flat,("in_phase","quadrature","out_of_phase","incoherent"),
        ("Equal in-phase sources",r"Relative phase $\pi/2$",r"Relative phase $\pi$","Mutually incoherent sources")):
    for name,color,label in (("circular",INK,"Circular"),("N2_d+0.010",BLUE,"N=2"),("N4_d+0.010",ORANGE,"N=4")):
        ax.plot(pixel_centers,images[f"{name}_{coherence}"],color=color,lw=2,label=label)
    ax.set(xlim=(-2,2),title=title,ylabel="Power in each pixel",xlabel=r"$u/\lambda_0$")
    ax.legend(fontsize=9)
save_figure(fig,"source_coherence","Positive pixel signals for equal in-phase, quadrature, out-of-phase, and incoherent sources with fixed source strengths.")

# %%
refined_collection=collection_operator(ORDERS,K0,B,focus_x=RHO,pupil_order=384,
                                      pixel_order=5,pixel_edges=np.linspace(-6,6,1203))
detector_refinement=[]
for harmonic,delta in ((2,0.),(2,.02),(4,.02)):
    c,_=models[harmonic].coefficients(primary_source,delta)
    coarse=collection.measure(c)
    fine=refined_collection.measure(c)
    rebinned=fine["pixels"].reshape(-1,2).sum(axis=1)
    error=np.linalg.norm(rebinned-coarse["pixels"])/np.linalg.norm(rebinned)
    check(f"N={harmonic}, delta={delta}: independent pupil/pixel refinement",error,1e-7)
    detector_refinement.append(dict(N=harmonic,delta=delta,relative_image_error=float(error)))

# %% [markdown]
# The image curves above are obtained by squaring a first-order field. Their positivity
# is exact for that field; their accuracy at finite displacement is not. The next comparison
# therefore tests complex fields before interpreting small differences between detector images.

# %% [markdown]
# ## 6. Independent full-wave verification: approximation error is not mesh error
#
# Notebook 08 supplies independently assembled C++ finite elements on the actual corrugated
# geometry. The field uses quadratic elements, vacuum buffers with exact modal outgoing and
# regular-core conditions, and direct source forcing. No radial transfer solver enters that
# assembly. We read its stored outputs here; this notebook does not silently launch a campaign.
#
# The primary mesh has 24 radial elements per material layer and 96 angular elements;
# selected cases use 32 and 128. Source cutoffs, vacuum-circle placement, quadrature, and
# exterior modal-boundary truncation have separate controls in Notebook 08. We compare the
# same signed angular coefficients on the vacuum circle $R=1.6$. The FEM source expansion
# extends to $|m|=40$; the reduced model uses 36, with the source-work truncation checked above.
# We also record the FEM field outside the shared comparison band rather than hiding it.
#
# For each displacement, compare the first-order field with the full finite-displacement
# field. Separately, estimate the derivative with the **centered** difference
# $[h(+\delta)-h(-\delta)]/(2\delta)$. Its leading truncation error is quadratic.
# Combining the $0.005$ and $0.01$ centered differences as $(4D_{0.005}-D_{0.01})/3$
# removes that leading term. Mesh refinement, finite-amplitude error, and derivative
# extrapolation answer different questions and are plotted separately.

# %%
FEM_ROOT=RESULTS/"nb08_fem_part_a"
fem_files={}


def read_fem(name):
    path=FEM_ROOT/f"{name}.npz"
    with np.load(path) as data:
        record={key:data[key].copy() for key in ("orders","outer_coefficients","source_orders",
                "source_coefficients","input_power","output_power","absorption_by_region","bounds")}
        record["metadata"]=json.loads(str(data["metadata"]))
    fem_files[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    record["shared"]=record["outer_coefficients"][np.searchsorted(record["orders"],ORDERS)]
    record["source"]=record["source_coefficients"][np.searchsorted(record["source_orders"],ORDERS)]
    return record


outer_radius=1.6
radial_to_fem=np.array([cylindrical_profile(outer_radius,m,K0,B)[0] for m in ORDERS])
fem_cases={}
fem_rows,mesh_rows,derivative_rows=[],[],[]
for harmonic in (2,4):
    model=models[harmonic]
    for delta in [-.02,-.01,-.005,.005,.01,.02]:
        record=read_fem(f"N{harmonic}_delta{delta:+.3f}_r24_a96")
        fem_cases[harmonic,delta]=record
        prediction=radial_to_fem[:,None]*(model.circular_outer[:,None]*record["source"]
                                         +delta*(model.outer_derivative@record["source"]))
        error=np.linalg.norm(record["shared"]-prediction,axis=0)/np.linalg.norm(record["shared"],axis=0)
        outside=abs(record["orders"])>M
        tail=np.linalg.norm(record["outer_coefficients"][outside],axis=0)/np.linalg.norm(record["outer_coefficients"],axis=0)
        forbidden=(record["orders"]-3)%harmonic != 0
        leakage=np.max(abs(record["outer_coefficients"][forbidden,0]))/np.max(abs(record["outer_coefficients"][:,0]))
        power_residual=abs(record["input_power"]-record["output_power"]-record["absorption_by_region"].sum(axis=0))/record["input_power"]
        fem_rows.append(dict(N=harmonic,delta=delta,relative_complex_error=error.tolist(),
                            outside_shared_band=tail.tolist(),forbidden_amplitude= float(leakage),
                            relative_power_residual=power_residual.tolist()))
        check(f"FEM N={harmonic}, delta={delta}: forbidden channels",leakage,1e-8)
        check(f"FEM N={harmonic}, delta={delta}: source/output/loss budget",power_residual,1e-8)
    for delta in (-.005,.005,.02):
        fine=read_fem(f"N{harmonic}_delta{delta:+.3f}_r32_a128")
        coarse=fem_cases[harmonic,delta]
        field_error=np.linalg.norm(fine["shared"]-coarse["shared"],axis=0)/np.linalg.norm(fine["shared"],axis=0)
        power_error=abs(fine["output_power"]-coarse["output_power"])/fine["output_power"]
        work_error=abs(fine["input_power"]-coarse["input_power"])/fine["input_power"]
        fine_forbidden=(fine["orders"]-3)%harmonic != 0
        fine_leakage=np.max(abs(fine["outer_coefficients"][fine_forbidden,0]))/np.max(abs(fine["outer_coefficients"][:,0]))
        mesh_rows.append(dict(N=harmonic,delta=delta,field_error=field_error.tolist(),
                             output_power_error=power_error.tolist(),source_work_error=work_error.tolist(),
                             forbidden_amplitude=float(fine_leakage)))
        check(f"FEM N={harmonic}, delta={delta}: independent mesh refinement",
              max(np.max(field_error),np.max(power_error),np.max(work_error)),1e-3)
        check(f"FEM N={harmonic}, delta={delta}: refined forbidden-channel leakage",fine_leakage,1e-8)
    slopes=[]
    for delta in AMPLITUDES:
        plus,minus=fem_cases[harmonic,delta],fem_cases[harmonic,-delta]
        slope=(plus["shared"]-minus["shared"])/(2*delta)
        analytic=radial_to_fem[:,None]*(model.outer_derivative@plus["source"])
        error=np.linalg.norm(slope-analytic,axis=0)/np.linalg.norm(analytic,axis=0)
        derivative_rows.append(dict(N=harmonic,delta=delta,relative_derivative_error=error.tolist()))
        slopes.append(slope)
    extrapolated=(4*slopes[0]-slopes[1])/3
    error=np.linalg.norm(extrapolated-analytic,axis=0)/np.linalg.norm(analytic,axis=0)
    derivative_rows.append(dict(N=harmonic,delta=0.,method="centered Richardson extrapolation",
                                relative_derivative_error=error.tolist()))
    check(f"N={harmonic}: independent FEM derivative after step extrapolation",error,1e-3)
    positive=[row for row in fem_rows if row["N"]==harmonic and row["delta"]>0]
    for column in range(4):
        local_orders=np.log2(np.array([row["relative_complex_error"][column] for row in positive[1:]]) /
                            np.array([row["relative_complex_error"][column] for row in positive[:-1]]))
        check(f"N={harmonic}, source column {column}: resolved quadratic field error",
              max(0.,1.7-float(np.min(local_orders)),float(np.max(local_orders))-2.3),0.)

circular_fem=read_fem("circular_r32_a128")
circular_prediction=radial_to_fem[:,None]*models[2].circular_outer[:,None]*circular_fem["source"]
circular_error=np.linalg.norm(circular_fem["shared"]-circular_prediction,axis=0)/np.linalg.norm(circular_fem["shared"],axis=0)
check("Independent FEM recovers the circular layered solution",circular_error,1e-3)
rotation_reference=read_fem("N4_delta+0.010_r32_a128")
rotation_control=read_fem("rotation_N4_delta+0.010_alpha0.173")
rotation_angle=.173
rotation_expected=rotation_reference["shared"]*np.exp(-1j*ORDERS[:,None]*rotation_angle)
rotation_error=np.linalg.norm(rotation_control["shared"]-rotation_expected,axis=0)/np.linalg.norm(rotation_expected,axis=0)
check("Independent FEM joint device/source rotation away from mesh alignment",rotation_error,1e-8)
control_path=FEM_ROOT/"summary_controls.json"
control_receipt=json.loads(control_path.read_text())
assert len(control_receipt["completed"])==len(control_receipt["manifest"]["cases"])
fem_files[str(control_path.relative_to(ROOT))]=hashlib.sha256(control_path.read_bytes()).hexdigest()
independent_controls=[]
for record in control_receipt["completed"]:
    if record["role"]=="rotation_reference":
        continue
    field_change=float(np.max(record["component_normalized_field_difference"]))
    power_change=max(float(np.max(value)) for value in record["relative_power_difference"].values())
    check(f"Stored independent FEM control: {record['role']}",max(field_change,power_change),1e-3)
    independent_controls.append(dict(role=record["role"],field_change=field_change,power_change=power_change))
fig,axes=plt.subplots(2,2,figsize=(11,6),sharex=True,gridspec_kw={"height_ratios":[2,1]})
incident_index=int(np.flatnonzero(ORDERS==3)[0])
reference_amplitude=abs(circular_fem["shared"][incident_index,0])
for column,harmonic in enumerate((2,4)):
    ax=axes[0,column]
    for shift,color,label in ((harmonic,BLUE,"First sideband: m+N"),(2*harmonic,ORANGE,"Higher allowed sideband: m+2N")):
        index=int(np.flatnonzero(ORDERS==3+shift)[0])
        values=[abs(fem_cases[harmonic,d]["shared"][index,0])/reference_amplitude for d in AMPLITUDES]
        ax.loglog(AMPLITUDES,values,"o-",color=color,label=label)
        if shift==harmonic:
            linear=[abs(d*radial_to_fem[index]*models[harmonic].outer_derivative[index,incident_index])/reference_amplitude for d in AMPLITUDES]
            ax.loglog(AMPLITUDES,linear,"--",color=INK,label="First-order prediction")
    leakage=[next(row["forbidden_amplitude"] for row in fem_rows if row["N"]==harmonic and row["delta"]==d) for d in AMPLITUDES]
    axes[1,column].loglog(AMPLITUDES,leakage,"s:",color=GREEN)
    axes[1,column].set(xlabel=r"Displacement $\delta/\lambda_0$",ylabel="Forbidden / largest field",
                      ylim=(1e-16,1e-12))
    ax.set(ylabel="Amplitude / circular m=3 field",title=f"N={harmonic}: allowed conversion")
    ax.legend(fontsize=8)
save_figure(fig,"allowed_channels","Independent FEM resolves first and higher allowed sidebands as displacement increases, while symmetry-forbidden amplitudes remain near numerical roundoff.")

fig,axes=plt.subplots(1,3,figsize=(13,3.8))
for harmonic,color in ((2,BLUE),(4,ORANGE)):
    rows=[r for r in fem_rows if r["N"]==harmonic and r["delta"]>0]
    axes[0].loglog([r["delta"] for r in rows],[r["relative_complex_error"][1] for r in rows],"o-",color=color,label=f"N={harmonic}")
    rows=[r for r in derivative_rows if r["N"]==harmonic and r["delta"]>0]
    axes[1].loglog([r["delta"] for r in rows],[r["relative_derivative_error"][1] for r in rows],"o-",color=color,label=f"N={harmonic}")
    rows=[r for r in mesh_rows if r["N"]==harmonic and r["delta"]>0]
    axes[2].loglog([r["delta"] for r in rows],[r["field_error"][1] for r in rows],"o-",color=color,label=f"N={harmonic}")
for ax in axes:
    ax.set(xlabel=r"Interface displacement $\delta/\lambda_0$",ylabel="Relative complex-field difference")
    ax.legend()
axes[0].set_title("First-order model versus actual geometry")
axes[1].set_title("Centered shape derivative versus theory")
axes[2].set_title("Independent FEM mesh refinement")
axes[2].axhline(1e-3,color=INK,ls=":")
save_figure(fig,"fem_convergence","Finite-amplitude model error, centered-derivative error, and independent FEM discretization error are compared separately for the same source pair.")

# %% [markdown]
# The first-order errors shrink quadratically with displacement for the single angular
# source and all three source-pair separations. The extrapolated FEM derivatives agree
# with the analytical shape derivative within the declared numerical target. The larger
# finite-amplitude discrepancies therefore reflect omitted higher-order physics rather
# than a failed mesh check. In particular, four-fold corrugation changes the source field
# more rapidly in this device, and its first-order approximation needs a smaller displacement
# for the same accuracy. Allowed higher-order channels do not violate the $C_{Nv}$ rule.
# The non-mesh-aligned joint rotation test also rotates the sources, as a physical symmetry
# operation must. Its detector would need to rotate too for a statement about an unchanged
# collected image; the modal field comparison itself requires no change of detector model.

# %%
fem_measurements=[]
fem_image_examples={}
for harmonic in (2,4):
    for delta in AMPLITUDES:
        record=fem_cases[harmonic,delta]
        for column,half_angle in enumerate((.13,.25,.45),start=1):
            # Convert the vacuum trace at 1.6 to the outgoing basis normalized at b.
            actual_coefficients=record["shared"][:,column]/radial_to_fem
            actual=collection.measure(actual_coefficients)
            predicted,_=models[harmonic].coefficients(record["source"][:,column],delta)
            linearized=collection.measure(predicted)
            work_approx=source_work(record["source"][:,column],
                models[harmonic].coefficients(record["source"][:,column],delta)[1],K0)
            image_error=np.linalg.norm(actual["pixels"]-linearized["pixels"])/np.linalg.norm(actual["pixels"])
            fem_measurements.append(dict(N=harmonic,delta=delta,half_angle=half_angle,
                relative_detector_image_error=float(image_error),
                source_work_fem=float(record["input_power"][column]),source_work_linear=work_approx,
                collected_power_fem=actual["pupil_power"],collected_power_approx=linearized["pupil_power"],
                efficiency_fem=actual["pupil_power"]/float(record["input_power"][column]),
                efficiency_approx=linearized["pupil_power"]/work_approx))
            if column==1 and delta==.02:
                fem_image_examples[harmonic]=(actual,linearized,float(record["input_power"][column]),work_approx)
fig,axes=plt.subplots(1,2,figsize=(11.5,4))
for ax,harmonic,color in zip(axes,(2,4),(BLUE,ORANGE)):
    actual,approximate,work_actual,work_approx=fem_image_examples[harmonic]
    ax.plot(pixel_centers,actual["pixels"]/work_actual,color=color,lw=2.5,label="Independent full-wave FEM")
    ax.plot(pixel_centers,approximate["pixels"]/work_approx,color=INK,ls="--",lw=1.8,label="First-order field and work")
    ax.set(xlim=(-1.7,1.7),xlabel=r"Detector coordinate $u/\lambda_0$",
           ylabel="Pixel power / actual or approximate work",
           title=f"N={harmonic}, δ=.02: finite-amplitude check")
    ax.legend(fontsize=9)
save_figure(fig,"fem_detector","Independent FEM and first-order detector signals normalized by their separately computed source works expose finite-amplitude model limitations.")

# %%
table=["| N | Displacement | Complex-field error | Pixel-signal error |", "|---|---:|---:|---:|"]
for row in fem_measurements:
    if row["half_angle"] != .13:
        continue
    field_error=next(item["relative_complex_error"][1] for item in fem_rows
                     if item["N"]==row["N"] and item["delta"]==row["delta"])
    table.append(f"| {row['N']} | {row['delta']:.3f} | {100*field_error:.3f}% | {100*row['relative_detector_image_error']:.3f}% |")
display(Markdown("**Stored full-wave comparison for the primary in-phase pair.** "
                 "These are errors of the finite-amplitude first-order approximation, not FEM mesh errors.\n\n"+
                 "\n".join(table)))

# %% [markdown]
# ## 7. What the comparison establishes
#
# Angular symmetry breaking is a controlled way to couple previously separate sectors.
# The exact surviving label is the residue class of $m$ modulo $N$, with mirror parity
# adding another constraint. The field may exchange axial angular momentum with the device;
# there is no longer an independent conservation law for every signed $m$ sector.
#
# This calculation establishes the first-order coupling mechanism, verifies it against an
# independent full-wave solver, and identifies where the finite-amplitude approximation fails.
# It does not establish a general improvement in resolution. The primary in-phase images
# remain dominated by a single central feature. Increased signal per unit approximate source
# work is a different result from separating two sources, and the FEM comparison shows why
# the approximation in that normalization must be checked.
#
# The complete reduced-model phase/separation/placement matrix is stored below. Some
# interference patterns can satisfy a visual two-peak test; that is not automatically a
# two-source resolution result. No improvement over the circular device is claimed unless
# the signal is distinguishable from the calibrated single-source alternative by more than
# the numerical and model discrepancies. Only selected in-phase finite-amplitude cases have
# full-wave cross-checks here. A geometry optimizer, fabrication tolerances, noise-limited
# camera performance, and three-dimensional end effects are outside this notebook.
#
# **Reading connections.** The field-transformations and selection-rule discussion connects
# to Hergert and Geilhufe, *Group Theory in Solid State Physics and Photonics* (2018),
# Chapters 2, 5, and 10–11. The importance of treating actual electromagnetic interface
# conditions is discussed more generally by S. G. Johnson et al.,
# [*Perturbation theory for Maxwell's equations with shifting material boundaries*,
# Physical Review E 65, 066611 (2002)](https://doi.org/10.1103/PhysRevE.65.066611).
# Their eigenproblem treatment motivates care with discontinuous fields; the driven cylindrical
# jump equations and source-work calculation used here are derived above, not quoted as that
# paper's eigenfrequency formula. Constituent-model provenance is recorded separately.

# %%
summary={"schema":"hyperlens-nb07-v1","conventions":{"time":"exp(-i omega t)","k0":K0,
    "field_state":"h=Hz/H_star; q=r h_prime/epsilon","power_unit":"Z0 H_star^2 lambda0",
    "approximation":"first derivative at delta=0; squared first-order field for positive image signals"},
    "geometry":{"a":A,"b":B,"rho":RHO,"edges":EDGES.tolist(),"interface_displacement":"delta cos(N(phi-alpha)) on all five interfaces"},
    "constituent_provenance":provenance(),"constituents":[[z.real,z.imag] for z in EPS],
    "angular_cutoff":M,"checks":checks,"selection":selection_rows,"source_work_variations":budgets,
    "angular_refinement":refinement_rows,"worst_work_cutoff_error_all_sources":worst_work_cutoff_error,
    "detector_refinement":detector_refinement,"detector_rows":image_rows,
    "fem_finite_amplitude":fem_rows,"fem_mesh_refinement":mesh_rows,
    "fem_shape_derivative":derivative_rows,"fem_detector_comparison":fem_measurements,
    "fem_joint_rotation_error":rotation_error.tolist(),
    "fem_independent_controls":independent_controls,
    "fem_circular_reference_error":circular_error.tolist(),"external_result_sha256":fem_files,
    "figures":figure_paths,"verified_resolution_improvement_claimed":False,
    "versions":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"matplotlib":matplotlib.__version__},
    "source_sha256":{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (ROOT/"perturbation.py",ROOT/"layers.py",ROOT/"evanescent.py",ROOT/"materials.py",ROOT/"imaging.py",ROOT/"_build"/"nb07.py")}}
(RESULTS/"nb07_summary.json").write_text(json.dumps(summary,indent=2,default=ready)+"\n")
arrays={"orders":ORDERS,"pixel_centers":pixel_centers,"edges":EDGES,"eps":EPS,"primary_source":primary_source}
for harmonic,model in models.items():
    arrays[f"N{harmonic}_outer_derivative"]=model.outer_derivative
    arrays[f"N{harmonic}_core_derivative"]=model.core_derivative
    arrays[f"N{harmonic}_circular_outer"]=model.circular_outer
for key,value in images.items():
    arrays[f"image_{key}"]=value
np.savez_compressed(RESULTS/"nb07_fields.npz",**arrays)
display(Markdown(f"**Execution record:** {len(checks)} checks passed; {len(figure_paths)//2} calculated figures; "
                 f"{len(image_rows)} declared detector cases. The full-wave files are read from the stored "
                 "Notebook 08 campaign, with their hashes recorded. No resolution improvement is claimed."))
