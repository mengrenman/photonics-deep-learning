# %% [markdown]
# # Crossed gratings: which rule for which component
#
# In a lamellar grating each field component meets the walls in one way, and notebook 02 could say once and for all which product needs which rule. In a crossed grating, periodic along $x$ and $y$, the in-plane field $E_x$ is normal to the walls that face along $x$ and tangential to those that face along $y$. A single rule applied to $D_x=\varepsilon E_x$ is therefore wrong on half of the walls whichever it is. Li (1997) resolved this for edges parallel to the axes by applying the two rules in the two directions in turn. This notebook builds the three candidate operators in a vector FMM for a rectangular inclusion, checks them where an exact answer exists, and compares them on a genuinely two-dimensional structure.
#
# ## What this notebook shows
#
# - A vector FMM for crossed gratings that reproduces a three-medium slab (the Airy formula) at conical incidence and, for an inclusion that fills the cell along $y$, the one-dimensional operators of notebooks 01 and 02 to rounding.
# - In that lamellar limit, where the exact modal method gives the answer, Laurent's rule everywhere fails for H along the grooves and the inverse rule everywhere fails for E along the grooves, each converging as $M^{-1}$; Li's mixed rule converges at the rates of the correct one-dimensional operators for both, about $M^{-3}$ for E and $M^{-2.6}$ for H along the grooves (at truncations that are multiples of 5; for this fill of 2/5 the slope of the transmitted order's error depends on $M$ modulo 5, see notebook 02). A single rule cannot serve both components.
# - For a square array of square pillars at oblique incidence, Li's specular reflection changes by less than $10^{-4}$ between $M=8$ and $M=18$ but is still drifting; at $M=12$ Laurent's rule differs from it by about $3\times10^{-3}$ and the inverse rule everywhere by about $5\times10^{-2}$. All three conserve energy to rounding.
#
# ## Conventions
#
# As in the other notebooks, with a second period $\Lambda_y$ along $y$ and orders $(p,q)$, $|p|\le M_x$, $|q|\le M_y$. The fields are $(E_x,E_y,H_x,H_y)$ with $H$ multiplied by the impedance of vacuum, so that $\nabla\times\mathbf E=ik_0\mathbf H$ and $\nabla\times\mathbf H=-ik_0\varepsilon\mathbf E$. Incidence from the cover at polar angle $\theta$ and azimuth $\phi$; "s" has $\mathbf E$ perpendicular to the plane of incidence and "p" has it in that plane. The code is in `crossed.py`.

# %%
SETUP

# %%
import sys, pathlib, time, warnings
from matplotlib.ticker import NullFormatter
sys.path.insert(0, str(pathlib.Path.cwd()))          # fmm.py and crossed.py sit next to this notebook
import fmm
import crossed as cr

warnings.filterwarnings("ignore", category=RuntimeWarning)
K0 = fmm.K0
RULES = ("li", "laurent", "inverse")
RULE_NAME = {"li": "Li (1997), mixed", "laurent": "Laurent everywhere", "inverse": "inverse everywhere"}
RULE_COLOR = {"li": CAT[0], "laurent": CAT[1], "inverse": CAT[3]}

# %% [markdown]
# ## 1. The vector problem
#
# In a layer that is uniform along $z$, eliminating $E_z$ and $H_z$ from Maxwell's equations leaves
#
# $$\partial_z\begin{pmatrix}E_x\\E_y\end{pmatrix}=iP\begin{pmatrix}H_x\\H_y\end{pmatrix},\qquad\partial_z\begin{pmatrix}H_x\\H_y\end{pmatrix}=iQ\begin{pmatrix}E_x\\E_y\end{pmatrix},$$
#
# $$P=\frac1{k_0}\begin{pmatrix}K_x\mathcal E_z^{-1}K_y&k_0^2-K_x\mathcal E_z^{-1}K_x\\K_y\mathcal E_z^{-1}K_y-k_0^2&-K_y\mathcal E_z^{-1}K_x\end{pmatrix},\qquad Q=\frac1{k_0}\begin{pmatrix}-K_xK_y&K_x^2-k_0^2\mathcal E_y\\k_0^2\mathcal E_x-K_y^2&K_yK_x\end{pmatrix},$$
#
# where $\mathcal E_x$, $\mathcal E_y$ and $\mathcal E_z^{-1}$ stand for the Fourier-space versions of $D_x=\varepsilon E_x$, $D_y=\varepsilon E_y$ and $E_z=D_z/\varepsilon$. The modes are the eigenvectors of $PQ$. For $E_z$ there is no choice: it is tangential to every wall and continuous, so Laurent's rule applies to $D_z=\varepsilon E_z$, and $\mathcal E_z^{-1}=[\![\varepsilon]\!]^{-1}$ is the inverse of that Laurent matrix (not the $[\![1/\varepsilon]\!]^{-1}$ of the inverse rule). For the in-plane components there are three candidates:
#
# - Laurent everywhere: $\mathcal E_x=\mathcal E_y=[\![\varepsilon]\!]$, the conventional formulation.
# - Inverse everywhere: $\mathcal E_x=\mathcal E_y=[\![1/\varepsilon]\!]^{-1}$, the one-dimensional cure applied to both.
# - Li's mixed rule for a rectangular inclusion: for $D_x$, the inverse rule along $x$ on each line $y=$ const, where $E_x$ jumps with $\varepsilon$, and then Laurent's rule along $y$, where $E_x$ is continuous; for $D_y$ the same with $x$ and $y$ exchanged.
#
# Checks: a uniform layer that differs from both cover and substrate, at conical incidence, against the three-medium Airy formula, for $R$ and $T$, both polarizations and all three rules; an inclusion that fills the cell along $y$, which is a lamellar grating, against the one-dimensional code of notebooks 01 and 02 with the operator each rule reduces to, for $R$ and $T$; and the mirror symmetry of a square array about its diagonal at normal incidence, which maps $x$-polarized light to $y$-polarized light and the order $(p,q)$ to $(q,p)$, checked order by order.

# %%
th, ph = np.radians(35), np.radians(25)
EA, EL, EB, DL = 1.0, 4.0, 2.25, 0.6


def airy_RT(pol):
    qa, q, qb = (fmm.sqrt_branch(K0 ** 2 * e - (K0 * np.sin(th)) ** 2) for e in (EA, EL, EB))
    w = (1.0, 1.0, 1.0) if pol == "s" else (EA, EL, EB)
    ya, y, yb = qa / w[0], q / w[1], qb / w[2]
    r1, r2 = (ya - y) / (ya + y), (y - yb) / (y + yb)
    t1, t2 = 2 * ya / (ya + y), 2 * y / (y + yb)
    p_ = np.exp(1j * q * DL)
    r = (r1 + r2 * p_ * p_) / (1 + r1 * r2 * p_ * p_)
    t = t1 * t2 * p_ / (1 + r1 * r2 * p_ * p_)
    ratio = (qb / w[2]).real / (qa / w[0]).real                 # power per unit |u|^2 is Re(q/w)
    return abs(r) ** 2, abs(t) ** 2 * ratio


worst = 0.0
cell_u = cr.Cell(1.0, 0.8, 0.5, 0.4, EL, EL)
for rule in RULES:
    for pol in "sp":
        out = cr.solve(cell_u, DL, EA, EB, th, ph, pol, 3, 3, rule)
        c = len(out["R"]) // 2
        R_a, T_a = airy_RT(pol)
        worst = max(worst, abs(out["R"][c] - R_a), abs(out["T"][c] - T_a), np.abs(np.delete(out["R"], c)).max(), np.abs(np.delete(out["T"], c)).max())
check("uniform layer (eps 4 between air and glass), conical incidence: R0 and T0 against Airy, both polarizations, all rules", worst, 1e-12)

L1 = dict(eps_r=2.25, eps_g=1.0, fill=0.4, period=1.3, depth=0.8, theta=np.radians(10))
cell_l = cr.Cell(L1["period"], 0.5, L1["fill"] * L1["period"], 0.5, L1["eps_r"], L1["eps_g"])
one_d = {("li", "s"): "II", ("li", "p"): "II", ("laurent", "s"): "II", ("laurent", "p"): "LI", ("inverse", "p"): "II"}
worst = 0.0
for (rule, pol), r1d in one_d.items():                      # for s the 1D code has one operator; the rule string is ignored
    out = cr.solve(cell_l, L1["depth"], 1.0, 2.25, L1["theta"], 0.0, pol, 8, 1, rule)
    R2, T2 = out["R"].reshape(3, 17), out["T"].reshape(3, 17)
    R1, T1 = fmm.grating(1.0, L1["eps_r"], L1["eps_g"], 2.25, L1["fill"], L1["period"], L1["depth"], np.sin(L1["theta"]), 8, pol, r1d)[1]
    worst = max(worst, np.abs(R2[1] - R1).max(), np.abs(T2[1] - T1).max(), np.abs(R2[[0, 2]]).max(), np.abs(T2[[0, 2]]).max())
check("inclusion filling the cell along y: R and T against the 1D operators (Li: s, p II; Laurent: s, p LI; inverse: p II)", worst, 1e-12)

cell_sq = cr.Cell(1.2, 1.2, 0.6, 0.6, 6.25, 1.0)
worst = 0.0
for rule in RULES:
    a = cr.solve(cell_sq, 0.5, 1.0, 2.25, 0.0, 0.0, "p", 5, 5, rule)                  # E along x
    b = cr.solve(cell_sq, 0.5, 1.0, 2.25, 0.0, np.pi / 2, "p", 5, 5, rule)            # E along y
    worst = max(worst, np.abs(a["R"].reshape(11, 11) - b["R"].reshape(11, 11).T).max(), np.abs(a["T"].reshape(11, 11) - b["T"].reshape(11, 11).T).max())
check("square array, normal incidence: R and T order by order, x-polarized (p, q) against y-polarized (q, p), all rules", worst, 1e-12)

# %% [markdown]
# With E along the grooves of a lamellar grating, the "inverse everywhere" operator has no one-dimensional counterpart in notebooks 01 and 02, because there the inverse rule was never applied to $E_y$. It is what the next section measures.

# %% [markdown]
# ## 2. The lamellar limit: one rule per component
#
# For the inclusion that fills the cell along $y$, the exact modal method of notebook 01 gives the answer. With incidence in the $xz$ plane only the orders $q=0$ are excited, and the three rules reduce to one-dimensional operators: Li's to the correct one for each polarization, Laurent's to the conventional operator for H along the grooves (LI in notebook 02), and the inverse rule to an operator that treats $D_y=\varepsilon E_y$ as if $E_y$ jumped at the walls. This is a test of the implementation in a case with an exact answer; it does not test the mixing of the two directions that Li's rule does in a genuinely crossed grating.

# %%
Ms = [5, 10, 20, 40, 80]
ref, err = {}, {}
for pol in "sp":
    lams = fmm.real_modes(L1["eps_r"], L1["eps_g"], L1["fill"], L1["period"], np.sin(L1["theta"]), 1281, pol)
    ref[pol] = fmm.grating(1.0, L1["eps_r"], L1["eps_g"], 2.25, L1["fill"], L1["period"], L1["depth"], np.sin(L1["theta"]), 640, pol, method="emm", lams=lams)[1][1][640]
    r320 = fmm.grating(1.0, L1["eps_r"], L1["eps_g"], 2.25, L1["fill"], L1["period"], L1["depth"], np.sin(L1["theta"]), 320, pol, method="emm", lams=lams)[1][1][320]
    print(f"{pol}: reference T0 (exact modes, M = 640) {ref[pol]:.12f}; change from M = 320: {abs(ref[pol] - r320):.1e}")
    for rule in RULES:
        err[(pol, rule)] = np.array([abs(cr.solve(cell_l, L1["depth"], 1.0, 2.25, L1["theta"], 0.0, pol, M, 0, rule)["T"][M] - ref[pol]) for M in Ms])
print("error of the transmitted order 0:")
slopes = {}
for pol in "sp":
    for rule in RULES:
        slopes[(pol, rule)] = np.polyfit(np.log(Ms[2:]), np.log(err[(pol, rule)][2:]), 1)[0]
        print(f"  {pol}, {RULE_NAME[rule]:20s} " + " ".join(f"{e:.1e}" for e in err[(pol, rule)]) + f"   slope (M = 20..80) {slopes[(pol, rule)]:.2f}")
print("local slopes 20-40 and 40-80:", "; ".join(f"{pol} {rule}: " + ", ".join(f"{np.log(err[(pol, rule)][i + 1] / err[(pol, rule)][i]) / np.log(2):.2f}" for i in (2, 3)) for pol in "sp" for rule in RULES))
check("Li, s: slope", slopes[("s", "li")], 0.05, -3.1)
check("Li, p: slope", slopes[("p", "li")], 0.05, -2.6)
check("inverse everywhere, s: slope", slopes[("s", "inverse")], 0.05, -0.9)
check("Laurent everywhere, p: slope", slopes[("p", "laurent")], 0.05, -1.0)

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), sharey=True)
for ax, pol, title in ((axes[0], "s", "E along the grooves"), (axes[1], "p", "H along the grooves")):
    for rule, mk in zip(RULES, ("o-", "s--", "^:")):
        ax.loglog(Ms, err[(pol, rule)], mk, color=RULE_COLOR[rule], label=RULE_NAME[rule])
    e0 = err[(pol, "li")][2]
    ax.loglog(Ms, e0 * (np.array(Ms) / 20.0) ** (-3.0 if pol == "s" else -2.6), color=INK2, lw=0.8, ls=":", label=r"$\propto M^{-3}$" if pol == "s" else r"$\propto M^{-2.6}$")
    bad = "inverse" if pol == "s" else "laurent"
    ax.loglog(Ms, err[(pol, bad)][2] * (np.array(Ms) / 20.0) ** -1.0, color=INK2, lw=0.8, ls="-.", label=r"$\propto M^{-1}$")
    ax.set(xlabel="truncation $M_x$", title=f"Lamellar limit, {title}", xticks=Ms, xticklabels=[str(m) for m in Ms])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=8, loc="lower left")
axes[0].set_ylabel("error of the transmitted order 0")
plt.show()

# %% [markdown]
# In each panel one curve is hidden under Li's: Laurent's rule coincides with Li's for E along the grooves, and the inverse rule coincides with it for H along the grooves, because in this limit they are the same operator. Each one-rule operator is right for one polarization and wrong for the other, and Li's operator is right for both. In a crossed grating every mode has both kinds of component.

# %% [markdown]
# ## 3. A square array of square pillars
#
# Pillars of permittivity 6.25 (index 2.5), side 0.6 wavelengths, height 0.5, in a square lattice of period 1.2, on glass, lit from air at $\theta=20^\circ$, $\phi=30^\circ$ in p polarization. At this angle no mirror symmetry of the array survives, so no symmetry decouples any subset of orders. There is no exact reference. The truncation is $M_x=M_y=M$, so the number of orders is $(2M+1)^2$ and the eigenproblem has twice that size; Li's rule is run up to $M=18$ (1369 orders).

# %%
Ms2 = [2, 4, 6, 8, 10, 12]
TH2, PH2 = np.radians(20), np.radians(30)
res, secs = {}, {}
t0 = time.time()
for rule in RULES:
    for M in Ms2 + ([14, 16, 18] if rule == "li" else []):
        t1 = time.time()
        out = cr.solve(cell_sq, 0.5, 1.0, 2.25, TH2, PH2, "p", M, M, rule)
        secs[(rule, M)] = time.time() - t1
        c = len(out["R"]) // 2
        res[(rule, M)] = (out["R"][c], out["T"][c], out["R"].sum() + out["T"].sum())
print(f"{time.time() - t0:.0f} s in all; one solve with Li's rule takes {secs[('li', 12)]:.0f} s at M = 12, {secs[('li', 14)]:.0f} s at M = 14, {secs[('li', 18)]:.0f} s at M = 18")
print("   M    orders   " + "   ".join(f"{RULE_NAME[r]:>27s}" for r in RULES))
print("                 " + "   ".join(f"{'R0':>13s} {'T0':>13s}" for r in RULES))
for M in Ms2 + [14, 16, 18]:
    row = f"{M:4d} {(2 * M + 1) ** 2:8d}   "
    for r in RULES:
        row += "   " + (f"{res[(r, M)][0]:13.7f} {res[(r, M)][1]:13.7f}" if (r, M) in res else " " * 27)
    print(row)
check("largest energy defect over all rules and truncations (lossless structure)", max(abs(v[2] - 1) for v in res.values()), 1e-11)

# %% [markdown]
# How settled each number is. For $R_0$, Li's values are compared with its largest truncation; their changes from step to step are printed. For $T_0$, Li's values decrease monotonically from $M=8$ on, and fits of $v_\infty+CM^{-p}$ through three successive truncations give estimates of the limit; their spread is a rough uncertainty. The other two rules are compared with these at $M=12$.

# %%
def extrapolate(m, v):
    """v_inf and p from v(M) = v_inf + C M^-p through three points (needs monotone v)."""
    from scipy.optimize import brentq
    r = (v[2] - v[1]) / (v[1] - v[0])
    f = lambda p: (m[2] ** -p - m[1] ** -p) / (m[1] ** -p - m[0] ** -p) - r
    p = brentq(f, 0.05, 10.0)
    C = (v[1] - v[0]) / (m[1] ** -p - m[0] ** -p)
    return v[2] - C * m[2] ** -p, p


ML = [8, 10, 12, 14, 16, 18]
R_li = np.array([res[("li", M)][0] for M in ML])
T_li = np.array([res[("li", M)][1] for M in ML])
print("Li, R0 for M = 8..18:", " ".join(f"{v:.7f}" for v in R_li), "| changes:", " ".join(f"{d:+.1e}" for d in np.diff(R_li)))
R_best = R_li[-1]
fits = [extrapolate(ML[i:i + 3], T_li[i:i + 3]) for i in range(len(ML) - 2)]
T_inf = np.mean([f_[0] for f_ in fits[-2:]])
print("Li, T0 extrapolated from M = (8,10,12), (10,12,14), (12,14,16), (14,16,18):", ", ".join(f"{v:.5f} (p = {p:.2f})" for v, p in fits))
dR = {r: abs(res[(r, 12)][0] - R_best) for r in RULES}
dT = {r: abs(res[(r, 12)][1] - T_inf) for r in RULES}
print("at M = 12:          |R0 - Li(M = 18)|    |T0 - mean of the last two extrapolations|")
for r in RULES:
    print(f"  {RULE_NAME[r]:20s} {dR[r]:16.1e} {dT[r]:22.1e}")
check("Li: largest change of R0 between successive truncations, M = 8..18", np.abs(np.diff(R_li)).max(), 1e-4)
check_range("ordering at M = 12: |R0 - Li(18)| for Laurent over that for Li", dR["laurent"] / dR["li"], lo=10.0)
check_range("ordering at M = 12: |R0 - Li(18)| for the inverse rule over that for Laurent", dR["inverse"] / dR["laurent"], lo=10.0)

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
for ax, k, name, line in ((axes[0], 0, r"$|R_0-R_0^{\rm Li}(M=18)|$", R_best), (axes[1], 1, r"$|T_0-T_0^{\rm extrapolated}|$", T_inf)):
    for rule, mk in zip(RULES, ("o-", "s--", "^:")):
        Mr = [M for M in Ms2 + [14, 16, 18] if (rule, M) in res and not (rule == "li" and M == 18 and k == 0)]
        ax.semilogy(Mr, [abs(res[(rule, M)][k] - line) for M in Mr], mk, color=RULE_COLOR[rule], label=RULE_NAME[rule])
    ax.set(xlabel="truncation $M$ ($(2M+1)^2$ orders)", ylabel=name)
axes[0].legend(fontsize=8, loc="lower left")
plt.show()

# %% [markdown]
# Li's specular reflection changes by less than $10^{-4}$ between $M=8$ and $M=18$, but from $M=12$ on it rises by 1.7 to $1.9\times10^{-5}$ per step of two in $M$, with no sign yet of leveling off, so its uncertainty is of order $10^{-4}$ (the rise from $M=12$ to 18 is $5.5\times10^{-5}$ and has not stopped). Laurent's rule is still drifting by about $5\times10^{-4}$ per step at $M=12$, and the inverse rule everywhere by about $10^{-2}$. At $M=12$ the transmitted order is further from its estimated limit than the specular one is from Li's value at $M=18$, for every rule (table above), and Li's extrapolated limit of the transmitted order is uncertain at least by the spread of the printed fits. For this structure the inverse rule everywhere, which is right on half of the walls of each component, is the worst of the three; why it is worse than Laurent's rule everywhere, which is also right on half of them, was not investigated, and in the lamellar limit of section 2 their errors are of similar size.
#
# The cost of these truncations is that of a dense eigenproblem of size $2(2M+1)^2$, which grows as $M^6$; the times per solve are printed above. That is why the factorization matters more in two dimensions than in one: there is little room to buy accuracy with orders.

# %% [markdown]
# ## Summary
#
# - The vector FMM for a rectangular inclusion reproduces a three-medium slab at conical incidence, the one-dimensional operators in the lamellar limit to rounding, and the diagonal mirror symmetry of a square array order by order.
# - In the lamellar limit, where the exact answer is known, each single-rule operator converges as $M^{-1}$ for one of the two polarizations, and Li's mixed operator at about $M^{-3}$ (E along the grooves) and $M^{-2.6}$ (H along the grooves, at truncations that are multiples of 5), the rates of the correct one-dimensional operators at those truncations. A single rule cannot be right for both components of the in-plane field.
# - For a two-dimensional array of pillars, Li's specular reflection changes by less than $10^{-4}$ from $M=8$ (289 orders) to $M=18$ (1369 orders) but is still rising (by $5.5\times10^{-5}$ from $M=12$ to 18), so its uncertainty is of order $10^{-4}$; at $M=12$ Laurent's operator is off by about $3\times10^{-3}$ and the inverse rule everywhere by about $5\times10^{-2}$ (table above), measured against Li's own largest truncation. At $M=12$ the transmitted order is further from its estimated limit, for every rule.
#
# ## Caveats and open ends
#
# - Rectangular inclusions only. For other shapes Li's mixed rule does not apply as it stands, and the normal-vector methods (Popov and Nevière; Schuster and coworkers) are the usual extension; they were not implemented.
# - The two-dimensional comparison uses Li's own results as the yardstick. That is a consistency estimate, not an independent reference.
# - One dielectric structure at one angle. No metallic crossed grating was computed; after notebooks 02 and 03 slower convergence is expected there, but it was not tested.
# - The lamellar check uses incidence in the plane of the grating vector only. Conical incidence on a lamellar grating, which couples the two polarizations, was not compared with an exact reference.
# - The tolerances of the slope checks were set with the results in view.
