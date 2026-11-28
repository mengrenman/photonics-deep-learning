# %% [markdown]
# # Patterned polarization devices: a three-dimensional FDTD comparison
#
# A rotated wave plate makes a clean prediction: in a suitable circular channel, its
# orientation contributes the phase $2\sigma\theta$. The preceding notebooks established
# that result for ideal Jones matrices and for laterally uniform Maxwell slabs. A patterned
# device poses a different question. **If we rotate a dielectric fin while keeping its
# periodic lattice fixed, how well does the same phase law describe the transmitted field?**
#
# We now study fields that vary in all three spatial directions. A rectangular fin, a pair
# of fins, and two twisted layers are simulated with **Meep's C++ FDTD engine**, controlled
# through Python. This is an existing, independently developed Maxwell solver; the project
# code specifies geometry, normalization, measurements, and the bounded campaign. It is not
# a newly written C++ FDTD implementation. The independent reference for the aligned fin is
# the existing Fourier-modal method (FMM).
#
# This notebook reads saved JSON outputs and makes small NumPy calculations and plots. It
# launches no FDTD jobs and requires no Meep installation to execute. Numerical convergence
# is a result to inspect: a failed precision gate remains visible, and is not converted into
# a passing assertion by relaxing its tolerance. The materials are lossless, nondispersive,
# scalar dielectrics in vacuum at one wavelength. These are model calculations, not measured
# device performance.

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
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.rcParams.update({
    "figure.dpi": 110, "figure.figsize": (7, 4),
    "figure.constrained_layout.use": True,
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .22, "legend.frameon": False,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "font.family": "DejaVu Sans", "svg.fonttype": "none",
    "axes.prop_cycle": matplotlib.cycler(color=["#2369b4", "#d65d34", "#13856d", "#8b55a5"]),
})

checks, gates, input_hashes, figure_files = [], [], {}, []


def show_and_export(fig, stem):
    folder = Path("figures")
    folder.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        destination = folder / f"04_{stem}.{extension}"
        fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        if extension == "svg":
            text = destination.read_text(encoding="utf-8")
            destination.write_text("\n".join(line.rstrip() for line in text.splitlines()) + "\n",
                                   encoding="utf-8")
        figure_files.append(str(destination))
    plt.show()


def read_record(path):
    path = Path(path)
    data = path.read_bytes()
    input_hashes[str(path)] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def check(name, error, tolerance=3e-12):
    """Assert analysis identities and record integrity, not a physical hypothesis."""
    error = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(error) and error <= tolerance)
    checks.append(dict(name=name, error=error, tolerance=tolerance, passed=passed))
    assert passed, f"{name}: {error} > {tolerance}"


def gate(name, value, target, category, **details):
    """Keep numerical acceptance failures as data so the notebook still explains them."""
    observable = value is not None and np.isfinite(value)
    row = dict(name=name, value=float(value) if observable else None, target=target,
               passed=bool(observable and value <= target), category=category, **details)
    gates.append(row)
    text = f"{value:.6g}" if observable else "undefined / below phase threshold"
    print(f"{'PASS' if row['passed'] else 'FAIL'}  {name}: {text}; target {target:g}")
    return row


def decode(array):
    array = np.asarray(array, dtype=float)
    return array[..., 0] + 1j * array[..., 1]


def encode(array):
    array = np.asarray(array, dtype=complex)
    return np.stack((array.real, array.imag), axis=-1).tolist()


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


c_plus = np.array([1., 1j]) / np.sqrt(2)
c_minus = c_plus.conj()


def circular_channels(matrix):
    output = matrix @ c_plus
    return np.array([np.vdot(c_plus, output), np.vdot(c_minus, output)])


def matrices(row):
    return decode(row["reflection"]), decode(row["transmission"])


def matrix_change(a, b):
    return float(max(np.max(abs(x-y)) for x, y in zip(matrices(a), matrices(b))))


def phase_change(a, b):
    if min(abs(a)**2, abs(b)**2) < phase_minimum_power:
        return None
    return float(abs(np.angle(a / b)))


manifest = read_record("results/fdtd/campaign.json")
retry_manifest = read_record("results/fdtd_retry/manifest.json")
reduced_validation = read_record("results/fdtd_reduced_reference_validation.json")
fmm = read_record("results/patterned_fmm_reference.json")
slab_control = read_record("results/fdtd_slab_control.json")
grid_diagnostics = read_record("results/fdtd_grid_diagnostics.json")
field_validation = read_record("results/fdtd_fields/validation.json")
targets = manifest["targets"]
amplitude_target = targets["max_complex_entry_change"]
phase_target = targets["converted_phase_change_rad"]
phase_minimum_power = targets["phase_minimum_power"]
boundary_target = targets["boundary_time_change_target"]
records, record_sources = {}, {}
for path in sorted(Path("results/fdtd").glob("*.json")):
    if path.name == "campaign.json":
        continue
    row = json.loads(path.read_text())
    if "reflection" in row and "transmission" in row:
        records[path.stem] = read_record(path)
        record_sources[path.stem] = str(path)

# Only these explicit retry rows can replace an absent original output. The
# original failed attempts remain in their campaign manifest and in this analysis.
retry_tags = {"fin_a30_r80", "pair_a0_r80", "pair_a0_r60_padding_duration"}
for tag in sorted(retry_tags):
    path = Path("results/fdtd_retry") / (tag+".json")
    if path.exists():
        if tag in records:
            raise RuntimeError(f"Ambiguous original/retry outputs for {tag}")
        records[tag] = read_record(path)
        record_sources[tag] = str(path)

required = [f"fin_r{r}" for r in (40, 60, 80)]
required += [f"{name}_a{angle}_r{r}" for name, angle in
             (("fin", 30), ("pair", 0), ("twisted", 0)) for r in (40, 60, 80)]
required += [job["tag"] for job in manifest["jobs"]]
required += [job["tag"] for job in retry_manifest["jobs"]]
required += ["fin_a90_r40_exact"]
missing = sorted(set(required) - set(records))
if missing:
    raise RuntimeError(f"This saved-results notebook awaits these outputs: {missing}")

driver_snapshot = Path("campaigns/snapshots/fdtd_a006f39.py")
driver_hash = hashlib.sha256(driver_snapshot.read_bytes()).hexdigest()
input_hashes[str(driver_snapshot)] = driver_hash
check("campaign matches its frozen driver", int(driver_hash != manifest["driver_sha256"]), 0)
original_attempts = {row["tag"]: row for row in manifest["completed"]}
for job in manifest["jobs"]:
    tag = job["tag"]
    original_success = original_attempts[tag].get("returncode") == 0
    if original_success:
        check(f"campaign source provenance: {tag}",
              int(records[tag]["provenance"]["source_sha256"] != manifest["driver_sha256"]), 0)
        check(f"successful original is not replaced: {tag}",
              int(record_sources[tag] != f"results/fdtd/{tag}.json"), 0)
    else:
        check(f"failed original has an explicit retained retry: {tag}",
              int(tag not in retry_tags or record_sources[tag] != f"results/fdtd_retry/{tag}.json"), 0)
retry_driver_hash = hashlib.sha256(Path(retry_manifest["driver"]).read_bytes()).hexdigest()
check("retry driver matches its own manifest", int(retry_driver_hash != retry_manifest["driver_sha256"]), 0)
for tag in retry_tags:
    provenance = records[tag]["provenance"]
    check(f"separate retry source provenance: {tag}", int(provenance["source_sha256"] != retry_driver_hash), 0)
    check(f"retry retains frozen 3D device solver: {tag}",
          int(provenance["frozen_3d_driver_sha256"] != driver_hash), 0)
check("reduced-reference validation matches retry source",
      int(reduced_validation["source_hash_at_import"] != retry_driver_hash), 0)
corrected_driver_hash = hashlib.sha256(Path("fdtd.py").read_bytes()).hexdigest()
check("exact-cardinal control uses its corrected driver",
      int(records["fin_a90_r40_exact"]["provenance"]["source_sha256"] != corrected_driver_hash), 0)
for path, digest in fmm["source_hashes"].items():
    check(f"FMM source provenance: {path}", int(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest), 0)
for row in slab_control["matched_3d_comparisons"]:
    check(f"matched slab input digest at resolution {row['resolution']}",
          int(hashlib.sha256(Path(row["source"]).read_bytes()).hexdigest() != row["sha256"]), 0)
for row in grid_diagnostics["input_files"]:
    check(f"grid diagnostic input digest: {row['path']}",
          int(hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() != row["sha256"]), 0)

print(f"Loaded {len(records)} 3D simulation records; campaign status: {manifest['status']}")
print(f"Original attempts: {sum(row.get('returncode') == 0 for row in original_attempts.values())} successful; "
      f"{sum(row.get('returncode') != 0 for row in original_attempts.values())} failed/time-limited and retained.")
print(f"Separate retry campaign status: {retry_manifest['status']}; actual device calculations remain 3D.")
print(f"Analysis environment: Python {platform.python_version()}, NumPy {np.__version__}")
print("Matrix changes below use the maximum absolute complex entry across R and T.")
print("This differs from the Frobenius matrix norm used in notebook 03.")

# %% [markdown]
# ## 1. What changed from a uniform slab?
#
# In notebook 03 the material varied only with $z$. The transverse fields obeyed a coupled
# one-dimensional equation; the new C++ FEM could solve that exact reduction. A fin has side
# walls and corners. Its permittivity varies with $x,y,z$, and the full vector fields include
# longitudinal components near the structure. The response depends on surrounding cells as
# well as on the fin itself.
#
# All lengths below are in units of the reference vacuum wavelength, $\lambda_0=1$. Every
# block has $\varepsilon_r=6.25$, or index $n=2.5$, surrounded by vacuum. The incident field
# propagates normally along $+z$. The computational cell repeats indefinitely in $x$ and $y$.
#
# | Geometry | Transverse periods | Blocks and placement |
# |---|---|---|
# | Rotated fin | $0.55\times0.55$ | One $0.28\times0.18\times0.43$ fin, with its long axis at $30^\circ$ |
# | Fin pair | $0.8\times0.8$ | Two $0.24\times0.10\times0.43$ fins centered at $x=\mp0.17$, with angles $\pm20^\circ$ |
# | Twisted layers | $0.55\times0.55$ | Two $0.28\times0.18\times0.25$ fins centered at $z=\mp0.20$, with angles $0^\circ,40^\circ$ |
#
# The pair is an **infinite periodic array of pairs**, not two isolated particles in open
# space. In the twisted geometry, the layer faces leave a vacuum spacer of $0.15$, and the
# total bounding height is $0.65$. The baseline aligned-fin control uses the first geometry
# at $0^\circ$. Separate calculations at $90^\circ$ test the square lattice's exact discrete
# rotational symmetry.
#
# Every period is smaller than the vacuum wavelength. Thus only the zero diffraction order
# propagates outside these devices at normal incidence. Higher spatial harmonics remain
# important inside and near them even though they carry no far-field power to infinity.
# Larger-period or oblique problems would require accounting for every propagating order.

# %%
groups = {
    "Rotated fin": [f"fin_a30_r{r}" for r in (40, 60, 80)],
    "Periodic fin pair": [f"pair_a0_r{r}" for r in (40, 60, 80)],
    "Twisted layers": [f"twisted_a0_r{r}" for r in (40, 60, 80)],
}


def rectangle_vertices(block):
    sx, sy, _ = block["size"]
    points = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) / 2
    return points @ rotation(np.deg2rad(block["angle_deg"])).T + np.array(block["center"][:2])


fig = plt.figure(figsize=(12, 7))
for column, (name, tags) in enumerate(groups.items()):
    spec = records[tags[0]]["device"]
    px, py = spec["period"]
    ax = fig.add_subplot(2, 3, column+1)
    ax.add_patch(Rectangle((-px/2, -py/2), px, py, fill=False, ls="--", lw=1.5, ec="#555555"))
    for j, block in enumerate(spec["blocks"]):
        ax.add_patch(Polygon(rectangle_vertices(block), closed=True, alpha=.55,
                             facecolor=["#2369b4", "#d65d34"][j % 2], edgecolor="#333333"))
    ax.set(xlim=(-px*.57, px*.57), ylim=(-py*.57, py*.57), aspect="equal",
           xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$", title=name + ": top view")
    ax = fig.add_subplot(2, 3, column+4, projection="3d")
    for j, block in enumerate(spec["blocks"]):
        xy = rectangle_vertices(block)
        z = block["center"][2] + np.array([-1, 1]) * block["size"][2]/2
        bottom = np.column_stack((xy, np.full(4, z[0])))
        top = np.column_stack((xy, np.full(4, z[1])))
        faces = [bottom, top] + [[bottom[k], bottom[(k+1)%4], top[(k+1)%4], top[k]] for k in range(4)]
        ax.add_collection3d(Poly3DCollection(faces, alpha=.48, linewidths=.6,
                            edgecolors="#333333", facecolors=["#2369b4", "#d65d34"][j % 2]))
    ax.set(xlim=(-px/2, px/2), ylim=(-py/2, py/2), zlim=(-spec["height"]*.6, spec["height"]*.6),
           xlabel=r"$x/\lambda_0$", ylabel=r"$y/\lambda_0$", zlabel=r"$z/\lambda_0$")
    ax.set_box_aspect((px, py, spec["height"]))
    ax.view_init(elev=23, azim=-53)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune="both"))
        axis._axinfo["grid"]["color"] = (0.5, 0.5, 0.5, 0.22)
    ax.tick_params(labelsize=9)
show_and_export(fig, "periodic_geometries")
print("Geometry views depict the specified continuous blocks, not sampled field data or a mesh rendering.")

# %% [markdown]
# ## 2. From Maxwell fields to the same Jones measurement
#
# In units where the vacuum speed is one, the source-free equations in these nonmagnetic
# media are $\partial_t\mathbf H=-\nabla\times\mathbf E$ and
# $\partial_t\mathbf D=\nabla\times\mathbf H$, with $\mathbf D=\varepsilon\mathbf E$.
# FDTD approximates the spatial derivatives and advances the fields on staggered spatial
# and temporal grids. The calculation uses all three spatial coordinates, periodic side
# boundaries, and absorbing perfectly matched layers (PMLs) along $z$. A Gaussian current
# pulse excites the cell; Fourier accumulators extract one frequency. The recorded resolution
# is grid points per reference length, and the Courant factor controls the time step.
# [Meep's introduction](https://meep.readthedocs.io/en/latest/Introduction/) describes this formulation.
#
# Meep's subpixel dielectric averaging is enabled. It improves how interfaces are represented,
# but does not remove the need for refinement, especially at sharp corners. We measure fields
# in vacuum away from the interfaces. See the project's
# [subpixel-smoothing documentation](https://meep.readthedocs.io/en/latest/Subpixel_Smoothing/).
#
# A Jones matrix remains a useful *far-field measurement* even when the interior is fully 3D.
# Illuminate once with laboratory $E_x$ and once with $E_y$. Each output column is obtained by
# averaging the complex transverse electric field over a transverse unit cell. At zero Bloch
# wavevector this average selects the zero Fourier order. The two columns form $J_R,J_T$.
#
# We use $e^{-i\omega t}$, so a forward vacuum wave varies as $e^{+ik_0z}$. Let the bounding
# faces be $z=-h/2$ and $z=+h/2$, with monitors a distance $g$ outside them. For source column
# $j$, write $E^{(0)}$ for the same-grid empty-cell reference. The stored extraction is
#
# $$[J_R]_{:j}=\frac{\langle E_{\rm front}\rangle-\langle E^{(0)}_{\rm front}\rangle}
# {\langle E^{(0)}_{{\rm front},j}\rangle}\,e^{-2ik_0g},\qquad
# [J_T]_{:j}=\frac{\langle E_{\rm back}\rangle}
# {\langle E^{(0)}_{{\rm back},j}\rangle}\,e^{ik_0h}.$$
#
# The first ratio subtracts the incident field. The second divides out the empty propagation
# to the exit monitor. The exponential factors place both results at the physical faces;
# vacuum therefore has $J_T=e^{ik_0h}I$. These continuum phase factors do not eliminate all
# finite-grid dispersion error, which must be assessed with refinement. Independent integrated
# Poynting-flux monitors provide a normalization diagnostic. The same-grid subtraction follows
# [Meep's normalization procedure](https://meep.readthedocs.io/en/latest/Python_Tutorials/Basics/#transmittance-spectrum-of-a-waveguide-bend).
#
# Two original high-resolution jobs reached their time limits under concurrent load. Their
# attempts were preserved. The explicitly labeled retries use the exact **one-dimensional
# vacuum reference reduction**, with the same longitudinal grid and pulse, while retaining
# the original full three-dimensional device solves. Stored validation compares the empty
# fields and a complete fin Jones calculation with the original procedure. This optimization
# changes neither the fin geometry nor its spatial discretization. Its reflected scalar-flux
# diagnostic subtracts incident flux from net front flux; the original diagnostic subtracts
# Fourier fields first. The complex electric-field subtraction defining $J_R$ is unchanged,
# and the small finite-grid difference between these flux diagnostics is retained.

# %%
analysis_rows = {}
for tag, row in records.items():
    r, t = matrices(row)
    check(f"finite matrix entries: {tag}", int(not (np.isfinite(r).all() and np.isfinite(t).all())), 0)
    check(f"double-precision engine: {tag}", int(row["provenance"]["single_precision"]), 0)
    recovered_r, recovered_t = np.zeros((2, 2), complex), np.zeros((2, 2), complex)
    k0 = 2*np.pi/row["settings"]["wavelength"]
    for j, column in enumerate(row["columns"]):
        reference, actual = decode(column["reference_fields"]), decode(column["device_fields"])
        recovered_r[:, j] = (actual[0, :2]-reference[0, :2])/reference[0, j] * np.exp(-2j*k0*row["settings"]["gap"])
        recovered_t[:, j] = actual[1, :2]/reference[1, j] * np.exp(1j*k0*row["device"]["height"])
    check(f"reflection reconstructed from monitors: {tag}", r-recovered_r)
    check(f"transmission reconstructed from monitors: {tag}", t-recovered_t)
    co, cross = circular_channels(t)
    check(f"stored circular amplitudes: {tag}", [co-decode(row["co_amplitude"]), cross-decode(row["cross_amplitude"])])
    check(f"stored circular powers: {tag}", [abs(co)**2-row["unconverted_power"], abs(cross)**2-row["converted_power"]])
    transmission_power = np.linalg.norm(t @ c_plus)**2
    check(f"orthogonal-channel power identity: {tag}", abs(co)**2+abs(cross)**2-transmission_power)
    analysis_rows[tag] = dict(resolution=row["settings"]["resolution"],
                             co_amplitude=encode(co), cross_amplitude=encode(cross),
                             converted_power=float(abs(cross)**2), unconverted_power=float(abs(co)**2),
                             reflected_power=float(np.linalg.norm(r @ c_plus)**2),
                             flux_matrix_defect=row["flux_matrix_defect"],
                             flux_vs_amplitude_error=row["flux_vs_amplitude_error"])
print(f"Verified monitor reconstruction, channel identities, and provenance for {len(records)} stored 3D records.")

# %% [markdown]
# ## 3. Near fields from the three-dimensional simulations
#
# The following maps show the **recorded Fourier electric fields**, not a Jones-model
# reconstruction. Each is normalized to the empty-reference incident $C_+$ field amplitude
# at the device's physical entrance face. The plotted quantity is
# $|\mathbf E|^2/|E_{\rm inc}|^2=\sum_{j=x,y,z}|E_j|^2/|E_{\rm inc}|^2$.
# This electric-field enhancement is neither Poynting power nor local electromagnetic energy
# density. A local electric-field maximum in a standing wave is not a transmitted-power measurement.
#
# Every geometry uses resolution 60. The exact monitor coordinates come from Meep's saved
# metadata. The same color normalization is used across all maps so field enhancement can
# be compared visually. The outlines indicate the specified dielectric boundaries. These
# maps illustrate the spatial response; values at sharp interfaces have not been certified
# by pointwise field convergence. Far-field convergence and near-interface convergence are
# distinct questions. Even the saved empty-cell map can differ slightly from unit enhancement
# because of finite-grid interpolation and dispersion. No visual interpolation is added to
# the sampled maps. The pair uses 80 time units after the source; the fin and twisted layers
# use 40. Their direct complex-valued circular excitation is compared below with the Jones
# matrix assembled from separate linear excitations at matching settings.
# **The pair is a finite-window illustration: its temporal convergence is not established.**
# The longer-window pair run changes the far-field Jones matrix beyond the stated tolerance.
# Its map must not be interpreted as a converged steady-state response.
#
# [View the harmonic phase animation](figures/04_field_phase_cycle.gif) for the fin and
# twisted layers. It reconstructs $\operatorname{Re}[(E_x/E_{\rm inc})e^{-i\phi}]$ from
# these simulated complex fields over one cycle, with a shared signed color scale. It is a
# single-frequency reconstruction, not a movie of the original Gaussian-pulse transient.

# %%
# This cell reads field exports produced separately; it never imports or runs Meep.
field_specs = [
    ("fin_a30_r60", "Rotated fin", ["xy", "xz"]),
    ("pair_r60", "Periodic fin pair", ["xy", "xz"]),
    ("twisted_r60", "Twisted layers", ["xy_bottom", "xy_top", "xz"]),
]
field_records = []
for stem, label, slices in field_specs:
    metadata_path = Path("results/fdtd_fields") / (stem + ".json")
    data_path = metadata_path.with_suffix(".npz")
    if not metadata_path.exists() or not data_path.exists():
        raise RuntimeError(f"Awaiting the separately computed field map: {stem}")
    metadata = read_record(metadata_path)
    check(f"field source is incident C+: {stem}", metadata["source"]["empty_polarization_error"], 1e-10)
    check(f"field capture uses frozen original device driver: {stem}",
          int(metadata["provenance"]["fdtd_driver_sha256"] != driver_hash), 0)
    input_hashes[str(data_path)] = hashlib.sha256(data_path.read_bytes()).hexdigest()
    check(f"field artifact digest: {stem}",
          int(input_hashes[str(data_path)] != metadata["artifact"]["npz_sha256"]), 0)
    with np.load(data_path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    for plane in slices:
        intensity = arrays[plane + "_intensity"]
        field = arrays[plane + "_E"]
        check(f"electric-field norm identity: {stem}/{plane}", intensity-np.sum(abs(field)**2, axis=-1))
        check(f"finite field intensity: {stem}/{plane}", int(not np.isfinite(intensity).all()), 0)
        incident_amplitude = decode(metadata["normalization"]["incident_amplitude_at_entrance_face"])
        check(f"field normalization: {stem}/{plane}", field-arrays[plane+"_E_raw"]/incident_amplitude)
    field_records.append(dict(stem=stem, label=label, slices=slices, metadata=metadata, arrays=arrays))

field_source_comparisons = []
for row in field_records:
    reference_tag = {"fin_a30_r60": "fin_a30_r60", "pair_r60": "pair_a0_r60_duration",
                     "twisted_r60": "twisted_a0_r60"}[row["stem"]]
    r, t = matrices(records[reference_tag])
    response = row["metadata"]["circular_response"]
    error = max(np.max(abs(decode(response["reflection_vector"])-r @ c_plus)),
                np.max(abs(decode(response["transmission_vector"])-t @ c_plus)))
    gate("direct circular field source versus Jones columns: "+row["stem"], error,
         boundary_target, "field_source")
    field_source_comparisons.append(dict(field_capture=row["stem"], matching_jones_record=reference_tag,
                                         max_complex_vector_entry_change=float(error)))

maximum_intensity = max(float(np.max(row["arrays"][plane+"_intensity"]))
                        for row in field_records for plane in row["slices"])
field_norm = Normalize(vmin=0., vmax=maximum_intensity)
field_summaries = []
for row in field_records:
    panel_aspects = []
    for plane in row["slices"]:
        x_span = np.ptp(row["arrays"][plane+"_x"])
        other_span = np.ptp(row["arrays"][plane+("_z" if plane == "xz" else "_y")])
        panel_aspects.append(float(x_span/other_span))
    fig, axes = plt.subplots(1, len(row["slices"]),
                             figsize=(4.3*sum(panel_aspects)+1.4, 4.8), squeeze=False,
                             gridspec_kw={"width_ratios": panel_aspects})
    settings = row["metadata"]["settings"]
    fig.suptitle(f"{row['label']} · circular illumination\n"
                 f"Resolution {settings['resolution']}; post-source window {settings['after_sources']:g} "
                 r"in units of $\lambda_0/c$", fontsize=12, fontweight="bold")
    for ax, plane in zip(axes[0], row["slices"]):
        arrays = row["arrays"]
        horizontal = np.asarray(arrays[plane+"_x"]).reshape(-1)
        vertical_coordinate = "z" if plane == "xz" else "y"
        vertical = np.asarray(arrays[plane+"_"+vertical_coordinate]).reshape(-1)
        intensity = arrays[plane+"_intensity"]
        if intensity.shape != (len(horizontal), len(vertical)):
            raise ValueError(f"Coordinate/data shape mismatch in {row['stem']}/{plane}")
        image = ax.pcolormesh(horizontal, vertical, intensity.T, shading="auto", cmap="magma",
                             norm=field_norm, rasterized=True)
        ax.set(xlabel=r"$x/\lambda_0$", ylabel=rf"${vertical_coordinate}/\lambda_0$", aspect="equal")
        fixed_coordinate = "y" if plane == "xz" else "z"
        fixed_value = float(np.asarray(arrays[plane+"_"+fixed_coordinate]).reshape(-1)[0])
        ax.set_title(f"{plane.replace('_', ' ')} plane, {fixed_coordinate} = {fixed_value:g}")
        for block in row["metadata"]["device"]["blocks"]:
            xy = rectangle_vertices(block)
            if plane != "xz":
                if abs(fixed_value-block["center"][2]) <= block["size"][2]/2 + 1e-12:
                    ax.add_patch(Polygon(xy, closed=True, fill=False, edgecolor="white", linewidth=.9))
            else:
                intersections = []
                for a, b in zip(xy, np.roll(xy, -1, axis=0)):
                    if abs(a[1]-b[1]) < 1e-12:
                        if abs(a[1]-fixed_value) < 1e-12:
                            intersections.extend([a[0], b[0]])
                    elif min(a[1], b[1])-1e-12 <= fixed_value <= max(a[1], b[1])+1e-12:
                        fraction = (fixed_value-a[1])/(b[1]-a[1])
                        intersections.append(a[0]+fraction*(b[0]-a[0]))
                if intersections:
                    left, right = min(intersections), max(intersections)
                    ax.add_patch(Rectangle((left, block["center"][2]-block["size"][2]/2),
                                           right-left, block["size"][2], fill=False,
                                           edgecolor="white", linewidth=.9))
        ax.grid(False)
    colorbar = fig.colorbar(image, ax=axes[0].tolist(), shrink=.82, pad=.025)
    colorbar.set_label(r"$|\mathbf{E}|^2 / |E_{\mathrm{inc}}|^2$  (shared linear scale)")
    if row["stem"] == "pair_r60":
        fig.supxlabel("Finite-window illustration; temporal convergence is not established", fontsize=10, color="#9a3c24")
    show_and_export(fig, "fields_"+row["stem"])
    field_summaries.append(dict(stem=row["stem"], slices=row["slices"],
                                maximum_intensity={plane: float(np.max(row["arrays"][plane+"_intensity"]))
                                                   for plane in row["slices"]},
                                scale="shared linear electric-field enhancement", shared_vmin=0., shared_vmax=maximum_intensity,
                                settings=row["metadata"]["settings"], provenance=row["metadata"]["provenance"]))

# %% [markdown]
# ## 4. Controls before a patterned-device interpretation
#
# The homogeneous slab has an independent analytic answer. With $n=2.5$, $h=0.43$,
# $\rho=(1-n)/(1+n)$ and $p=e^{ik_0nh}$, its scalar amplitudes are
# $r=\rho(1-p^2)/(1-\rho^2p^2)$ and $t=(1-\rho^2)p/(1-\rho^2p^2)$.
# Both Jones matrices are scalar multiples of the identity. A saved one-dimensional Meep
# reduction extends this inexpensive reference ladder, while matched 3D slab calculations
# check the dimensional reduction. It is the **same FDTD engine**, not a second independent
# FDTD solver. Its reference is the analytic Fresnel solution, and slab isotropy supplies the
# second diagonal polarization. This control does not certify convergence for side walls.
#
# The aligned fin has no such scalar formula. We instead compare with the independent FMM,
# which expands the fields in transverse spatial harmonics and composes layer scattering
# matrices. Its supported centered, axis-aligned rectangle matches this control geometry.
# The saved reference includes square and rectangular truncations, not only one ladder.
# Arbitrarily rotating a fin is outside this particular FMM implementation's supported geometry.
#
# Every error below concerns **complex amplitude**, not just transmitted power. A small
# lossless flux defect can coexist with a much larger phase or amplitude error.

# %%
n, h, wavelength = (slab_control["physical"][key] for key in ("index", "thickness", "wavelength"))
rho, propagation = (1-n)/(1+n), np.exp(2j*np.pi*n*h/wavelength)
denominator = 1-rho*rho*propagation*propagation
analytic_slab_r = np.eye(2)*rho*(1-propagation*propagation)/denominator
analytic_slab_t = np.eye(2)*(1-rho*rho)*propagation/denominator
check("saved analytic slab reflection", decode(slab_control["analytic_reflection"])-analytic_slab_r)
check("saved analytic slab transmission", decode(slab_control["analytic_transmission"])-analytic_slab_t)
slab_ladder = slab_control["refinement_ladder"]
for row in slab_ladder:
    error = max(np.max(abs(decode(row["reflection"])-analytic_slab_r)),
                np.max(abs(decode(row["transmission"])-analytic_slab_t)))
    check(f"recomputed slab error at resolution {row['resolution']}", error-row["max_complex_amplitude_error"])
gate("finest scalar slab versus Fresnel", slab_ladder[-1]["max_complex_amplitude_error"],
     amplitude_target, "reference")
vacuum = records["vacuum_r40"]
rv, tv = matrices(vacuum)
vacuum_error = max(np.max(abs(rv)), np.max(abs(tv-np.eye(2)*np.exp(2j*np.pi*vacuum["device"]["height"]/vacuum["settings"]["wavelength"]))))
gate("vacuum face-phase control", vacuum_error, amplitude_target, "reference")

fin_reference = next(row for row in fmm["cases"] if (row["Mx"], row["My"]) == (13, 13))
fmm_matrices = (decode(fin_reference["zero_order_reflection"]), decode(fin_reference["zero_order_transmission"]))
fin_comparisons = []
for resolution in (40, 60, 80):
    row = records[f"fin_r{resolution}"]
    r, t = matrices(row)
    error = max(np.max(abs(r-fmm_matrices[0])), np.max(abs(t-fmm_matrices[1])))
    cross = circular_channels(t)[1]
    fmm_cross = circular_channels(fmm_matrices[1])[1]
    fin_comparisons.append(dict(resolution=resolution, max_complex_entry_error=float(error),
                                converted_phase_error_rad=phase_change(cross, fmm_cross),
                                converted_power=float(abs(cross)**2)))
gate("aligned fin, finest FDTD versus M13 FMM", fin_comparisons[-1]["max_complex_entry_error"],
     amplitude_target, "independent_solver")
gate("aligned fin, converted phase versus M13 FMM", fin_comparisons[-1]["converted_phase_error_rad"],
     phase_target, "independent_solver")
fmm_final = [fmm["convergence"]["square_successive_changes"][-1]] + fmm["convergence"]["independent_axis_changes"][-2:]
for comparison in fmm_final:
    label = f"FMM {tuple(comparison['from_truncation'])} to {tuple(comparison['to_truncation'])}"
    gate(label, comparison["maximum_change"], amplitude_target, "fourier_refinement")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].loglog([x["resolution"] for x in slab_ladder], [x["max_complex_amplitude_error"] for x in slab_ladder],
               "o-", label="slab versus analytic Fresnel")
axes[0].loglog([x["resolution"] for x in slab_ladder], [x["flux_matrix_defect"] for x in slab_ladder],
               "s--", label="slab flux defect")
axes[0].set(xlabel="Grid points per reference length", ylabel="Error / flux defect", title="Homogeneous control: same FDTD engine")
axes[1].loglog([x["resolution"] for x in fin_comparisons], [x["max_complex_entry_error"] for x in fin_comparisons],
               "o-", label="3D aligned fin versus FMM M13")
axes[1].set(xlabel="Grid points per reference length", ylabel="Maximum complex-entry error", title="Independent method: patterned fin")
axes[0].set_xticks([20, 40, 80, 160, 240], labels=["20", "40", "80", "160", "240"])
axes[1].set_xticks([40, 60, 80], labels=["40", "60", "80"])
for ax in axes:
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axhline(amplitude_target, ls=":", color="#555555", label="amplitude target")
    ax.legend(fontsize=8)
show_and_export(fig, "reference_convergence")
print("Matched 1D/3D homogeneous-slab differences:")
for row in slab_control["matched_3d_comparisons"]:
    print(f"  resolution {row['resolution']}: {row['max_complex_amplitude_difference']:.6g}")
print("The FMM reference has finite-truncation uncertainty; agreement with it is not comparison with an exact patterned solution.")

# %% [markdown]
# ## 5. Conversion, relative phase, and mesh refinement
#
# Keep the same circular states as before: $C_\sigma=(1,i\sigma)^T/\sqrt2$.
# For incident $C_+$, define $t_{\rm co}=C_+^\dagger J_T C_+$ and
# $t_{\rm cross}=C_-^\dagger J_T C_+$. Because both exterior media are vacuum,
# their powers are $|t_{\rm co}|^2$ and $|t_{\rm cross}|^2$. They add to transmitted
# power for this incident state. A phase assigned to a nearly zero amplitude is not a reliable
# comparison; the predetermined threshold here is channel power $10^{-3}$.
#
# The converted phase below is measured relative to the coarsest mesh **of the same geometry**.
# This isolates numerical change without comparing devices with different thicknesses or
# reference paths. A physical interferometer would need a specified reference beam in the
# same selected output polarization, just as in notebooks 01 and 02. Total transmitted light
# without an analyzer is a different interference measurement.
#
# Three resolutions are sampled for each device. The finest two are compared against the
# original amplitude and phase targets. Passing a finite set of refinements is evidence of
# stability at these settings; failing identifies work still needed. Neither outcome alone
# proves a universal law about arbitrary arrays.

# %%
mesh_comparisons = []
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for label, tags in groups.items():
    rows = [records[tag] for tag in tags]
    resolutions = [row["settings"]["resolution"] for row in rows]
    cross = [circular_channels(matrices(row)[1])[1] for row in rows]
    powers = [abs(z)**2 for z in cross]
    relative_phase = [np.angle(z/cross[0]) if min(abs(z)**2, abs(cross[0])**2) >= phase_minimum_power else np.nan for z in cross]
    differences = [matrix_change(rows[j-1], rows[j]) for j in range(1, len(rows))]
    axes[0].plot(resolutions, powers, "o-", label=label)
    axes[1].plot(resolutions, relative_phase, "o-", label=label)
    axes[2].semilogy(resolutions[1:], differences, "o-", label=label)
    amp_gate = gate(label + ": finest two grid amplitudes", differences[-1], amplitude_target, "grid")
    phase_gate = gate(label + ": finest two converted phases", phase_change(cross[-1], cross[-2]), phase_target, "grid")
    mesh_comparisons.append(dict(device=label, tags=tags, resolutions=resolutions,
                                successive_matrix_changes=differences,
                                converted_powers=[float(v) for v in powers],
                                phase_relative_to_coarsest_rad=[float(v) if np.isfinite(v) else None for v in relative_phase],
                                amplitude_passed=amp_gate["passed"], phase_passed=phase_gate["passed"]))
axes[0].set(xlabel="Grid points per reference length", ylabel="Converted power / incident power", title="Efficiency is an independent observable")
axes[1].set(xlabel="Grid points per reference length", ylabel="Phase change from coarsest grid (rad)", title="Same geometry and reference faces")
axes[2].set(xlabel="Finer resolution in each pair", ylabel="Maximum complex-entry change", title="Successive grid comparison")
axes[2].axhline(amplitude_target, ls=":", color="#555555", label="amplitude target")
handles, labels = axes[0].get_legend_handles_labels()
target_handles, target_labels = axes[2].get_legend_handles_labels()
fig.legend(handles+[target_handles[-1]], labels+[target_labels[-1]],
           loc="outside lower center", ncol=4, fontsize=9)
show_and_export(fig, "device_mesh_convergence")

# %% [markdown]
# ## 6. Mesh size is only one numerical control
#
# We separately vary the absorbing-layer thickness, post-pulse observation time, outer vacuum
# padding, time-step factor, pulse bandwidth, and the fin's position relative to the grid.
# The last perturbation translates the **entire infinite array** at normal incidence. Its
# continuum zero-order response is unchanged; any difference measures numerical registration
# sensitivity, not an intended fabrication change. All these controls use resolution 60.
# Their amplitude target is stricter, $2\times10^{-4}$, to keep these errors smaller than the
# proposed mesh/reference budget. The phase target is checked directly as well.
#
# A thicker PML checks the absorbing boundary; more padding separates it farther from the
# device. Longer observation checks whether relevant transients have decayed. A shorter time
# step probes temporal discretization. Changing pulse bandwidth checks the finite-time source
# and extraction procedure at the same frequency. These are distinct controls: one cannot
# substitute for the others. [Meep's PML guidance](https://meep.readthedocs.io/en/latest/Perfectly_Matched_Layer/)
# explains why finite-grid absorbing boundaries require convergence checks.
#
# The pair and twisted array have separate time and PML checks. They do not yet have the full
# six-control set applied to the rotated fin. The campaign measures one perturbation at a time,
# rather than a factorial combination of all numerical settings.
# An additional pair calculation holds the longer 80-unit window fixed and increases outer
# air padding. This comparison changes padding without confounding it with a different window.

# %%
control_comparisons = []
control_groups = [
    ("fin_a30_r60", ["pml", "duration", "padding", "courant", "shift", "bandwidth"]),
    ("pair_a0_r60", ["duration", "pml"]),
    ("twisted_a0_r60", ["duration", "pml"]),
]
control_pairs = [(base, base+"_"+suffix) for base, suffixes in control_groups for suffix in suffixes]
control_pairs.append(("pair_a0_r60_duration", "pair_a0_r60_padding_duration"))
for base, tag in control_pairs:
    a, b = records[base], records[tag]
    error = matrix_change(a, b)
    phase_error = phase_change(circular_channels(matrices(a)[1])[1], circular_channels(matrices(b)[1])[1])
    amp_gate = gate(tag, error, boundary_target, "numerical_control")
    phase_gate = gate(tag + ": converted phase", phase_error, phase_target, "numerical_control")
    control_comparisons.append(dict(baseline=base, perturbed=tag, max_complex_entry_change=error,
                                    converted_phase_change_rad=phase_error,
                                    amplitude_passed=amp_gate["passed"], phase_passed=phase_gate["passed"]))

fig, ax = plt.subplots(figsize=(10, 5))
y = np.arange(len(control_comparisons))
values = [row["max_complex_entry_change"] for row in control_comparisons]
colors = ["#13856d" if row["amplitude_passed"] else "#d65d34" for row in control_comparisons]
control_labels = {
    "fin_a30_r60_pml": "Fin: PML thickness",
    "fin_a30_r60_duration": "Fin: recording window",
    "fin_a30_r60_padding": "Fin: outer air padding",
    "fin_a30_r60_courant": "Fin: time step",
    "fin_a30_r60_shift": "Fin: grid registration",
    "fin_a30_r60_bandwidth": "Fin: pulse bandwidth",
    "pair_a0_r60_duration": "Pair: recording window",
    "pair_a0_r60_pml": "Pair: PML thickness",
    "twisted_a0_r60_duration": "Twist: recording window",
    "twisted_a0_r60_pml": "Twist: PML thickness",
    "pair_a0_r60_padding_duration": "Pair: padding at window 80",
}
ax.barh(y, np.maximum(values, 1e-16), color=colors)
target_line = ax.axvline(boundary_target, color="#555555", ls=":", label="numerical-control target")
ax.set(xscale="log", yticks=y, yticklabels=[control_labels[row["perturbed"]] for row in control_comparisons],
       xlabel="Maximum absolute change in a complex R or T entry", title="Boundary, time, source, and grid controls")
ax.invert_yaxis()
fig.legend(handles=[target_line, matplotlib.patches.Patch(color="#13856d", label="within target"),
                    matplotlib.patches.Patch(color="#d65d34", label="exceeds target")],
           loc="outside lower center", ncol=3, fontsize=9)
show_and_export(fig, "boundary_time_controls")

# %% [markdown]
# ## 7. Rotating a fin inside a fixed square lattice
#
# For an isolated rotationally covariant element with principal transmissions $t_a,t_b$,
# $J_T(\theta)=R(\theta)\operatorname{diag}(t_a,t_b)R(\theta)^T$. Direct multiplication gives
# $t_{\rm cross}(\theta)=(t_a-t_b)e^{2i\theta}/2$ for incident $C_+$.
# This is the same converted-channel law as notebook 02, including complex transmissions.
#
# A fin inside a fixed square lattice need not obey that equation at arbitrary angles:
# rotating its boundary does not rotate the neighboring lattice sites. We therefore treat
# $R(\theta)J_T(0)R(\theta)^T$ as a **comparison hypothesis**, not as the solver's input or
# an identity to assert. At $90^\circ$, however, the square lattice itself is invariant under
# the rotation. That discrete symmetry supplies a separate implementation control.
#
# We compare $0^\circ,30^\circ,90^\circ$ at the same resolution 60. The phase residual is
# $\arg[t_{\rm cross}(\theta)/(t_{\rm cross}(0)e^{2i\theta})]$. It uses a fixed converted-output
# reference, not an endpoint-overlap Pancharatnam phase for the orthogonal $C_+\to C_-$ states.
# A discrepancy must be compared with the grid and boundary errors before being attributed
# to lattice interactions. Three angles do not map a complete orientation law, and the pair
# or twisted array is not compared here with a validated independent-element interaction model.
# The $30^\circ$ residual is therefore also shown across all three grids. A changing sign or
# a change comparable to the residual itself leaves a physical departure from the ideal law
# unresolved. Agreement at one intermediate resolution is not enough to settle that question.
#
# A separate initialization diagnostic also identified an issue in the original $90^\circ$
# control. Evaluating its axes with floating-point trigonometry leaves a tiny component where
# an exact zero is intended. At a few sharp interface edges this changed the subpixel material
# coefficients enough to break the expected discrete rotation relation. Specifying exact
# cardinal axes removes that initialization mismatch. The saved diagnostic contains no time
# stepping; the separate corrected resolution-40 scattering control below supplies that
# additional comparison. The original resolution-60 result is retained separately. This issue
# does **not** explain the aligned fin's nonmonotone resolution-80 result: its zero-degree
# axes were already exact. No correction to the measured fields is applied on that basis.

# %%
cardinal_summary = []
print("Material initialization under a 90-degree rotation:")
for row in grid_diagnostics["cardinal_material_diagnostics"]["comparisons"]:
    summary = {key: row[key] for key in ("variant", "sampled_entries", "maximum_difference", "entries_above_1e_minus_10")}
    cardinal_summary.append(summary)
    print(f"  {row['variant']}: maximum inverse-permittivity difference {row['maximum_difference']:.6g}; "
          f"{row['entries_above_1e_minus_10']} of {row['sampled_entries']} sampled entries differ above 1e-10")

aligned = records["fin_r60"]
r0, t0 = matrices(aligned)
cross0 = circular_channels(t0)[1]
orientation_rows = []
for angle, tag in [(0., "fin_r60"), (30., "fin_a30_r60"), (90., "fin_a90_r60")]:
    r, t = matrices(records[tag])
    q = rotation(np.deg2rad(angle))
    rp, tp = q @ r0 @ q.T, q @ t0 @ q.T
    predicted = cross0*np.exp(2j*np.deg2rad(angle))
    actual = circular_channels(t)[1]
    observable = min(abs(predicted)**2, abs(actual)**2) >= phase_minimum_power
    phase_residual = float(np.angle(actual/predicted)) if observable else None
    row = dict(angle_deg=angle, tag=tag, converted_power=float(abs(actual)**2),
               predicted_converted_power=float(abs(predicted)**2),
               matrix_covariance_difference=float(max(np.max(abs(r-rp)), np.max(abs(t-tp)))),
               converted_amplitude_difference=float(abs(actual-predicted)),
               orientation_phase_residual_rad=phase_residual)
    orientation_rows.append(row)
    print(f"{angle:4.0f} degrees: converted power {row['converted_power']:.7f}; "
          f"matrix prediction difference {row['matrix_covariance_difference']:.6g}; "
          f"phase residual {phase_residual if phase_residual is not None else 'undefined'}")
gate("square-lattice 90-degree covariance control", orientation_rows[-1]["matrix_covariance_difference"],
     amplitude_target, "symmetry")

exact_reference_r, exact_reference_t = matrices(records["fin_r40"])
exact_r, exact_t = matrices(records["fin_a90_r40_exact"])
q90 = np.array([[0., -1.], [1., 0.]])
exact_difference = float(max(np.max(abs(exact_r-q90 @ exact_reference_r @ q90.T)),
                             np.max(abs(exact_t-q90 @ exact_reference_t @ q90.T))))
exact_cardinal_record = dict(tag="fin_a90_r40_exact", reference_tag="fin_r40", resolution=40,
                             matrix_covariance_difference=exact_difference,
                             source_sha256=records["fin_a90_r40_exact"]["provenance"]["source_sha256"])
gate("corrected exact-cardinal 90-degree covariance at resolution 40", exact_difference,
     amplitude_target, "symmetry")

orientation_grid_rows = []
for resolution in (40, 60, 80):
    t_aligned = matrices(records[f"fin_r{resolution}"])[1]
    t_rotated = matrices(records[f"fin_a30_r{resolution}"])[1]
    predicted = circular_channels(t_aligned)[1] * np.exp(2j*np.deg2rad(30))
    actual = circular_channels(t_rotated)[1]
    observable = min(abs(predicted)**2, abs(actual)**2) >= phase_minimum_power
    orientation_grid_rows.append(dict(resolution=resolution,
                                      phase_residual_rad=float(np.angle(actual/predicted)) if observable else None,
                                      converted_amplitude_difference=float(abs(actual-predicted))))
print("Thirty-degree orientation residual by grid:")
for row in orientation_grid_rows:
    print(f"  resolution {row['resolution']}: {row['phase_residual_rad']} rad")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
angles = [row["angle_deg"] for row in orientation_rows]
axes[0].plot(angles, [row["converted_power"] for row in orientation_rows], "o-", label="stored FDTD")
axes[0].axhline(abs(cross0)**2, color="#555555", ls="--", label="covariant-element prediction")
axes[0].set(xlabel="Fin angle in fixed lattice (degrees)", ylabel="Converted power", title="Three angles at resolution 60")
axes[1].plot(angles, [row["orientation_phase_residual_rad"] for row in orientation_rows], "o-")
axes[1].axhline(0, color="#555555", ls="--")
axes[1].set(xlabel="Fin angle in fixed lattice (degrees)", ylabel="Residual from twice-angle phase (rad)", title="Measured converted-channel phase")
axes[2].plot([row["resolution"] for row in orientation_grid_rows],
             [row["phase_residual_rad"] for row in orientation_grid_rows], "o-", color="#d65d34")
axes[2].axhline(0, color="#555555", ls="--")
axes[2].set(xlabel="Grid points per reference length", ylabel="Thirty-degree phase residual (rad)",
            title="Is the residual stable under refinement?")
for ax in axes[:2]:
    ax.set_xticks([0, 30, 90], labels=["0", "30", "90*"])
fig.supxlabel("* 90° is the original floating-axis control; the exact-axis resolution-40 control is reported separately.",
              fontsize=9)
axes[0].legend(fontsize=8)
show_and_export(fig, "orientation_phase")

# %% [markdown]
# ## 8. What has been established, and what remains open?
#
# The results below distinguish internal analysis checks from numerical acceptance gates.
# Reconstructing stored Jones matrices and verifying channel identities establishes consistency
# of the analysis. It does not establish spatial convergence. The scalar reference, independent
# FMM comparison, multiple grid resolutions, and boundary/time controls supply different kinds
# of numerical evidence, each with its own scope.
#
# This study establishes an executable path from continuous patterned geometry to measured
# zero-order polarization channels. It includes three-dimensional interactions and longitudinal
# fields through Maxwell's equations, but those facts alone do not quantify how much of an
# observed response is due to coupling. That attribution requires a defined comparison model
# and, for the pair or stack, separation or spacer sweeps with adequate convergence.
#
# Before making stronger geometric-phase or device-design claims, resolve failed gates and
# extend the controlled comparisons. In particular, a grid-converged aligned rectangle does
# not automatically certify a rotated rectangle, and successful slab refinement does not
# imply that a patterned cell is converged at the same resolution. Useful follow-ups include
# several orientations and lattice spacings, both incident circular states, held-out geometries,
# and an independent method for the rotated or layered structures. A finite aperture, spatially
# varying phase mask, measured material dispersion, and fabrication disorder remain outside
# this periodic single-wavelength study.
#
# **Reproducibility.** The simulation driver is `fdtd.py`, the dispatch manifest is
# `results/fdtd/campaign.json`, and every run stores its geometry, numerical settings, complex
# monitor fields, source digest, engine version, time, and peak process memory. Earlier pilot
# rows retain their original driver hashes. Subsequent driver edits exposed existing default
# padding/bandwidth settings and added input checks and optional translations; the default
# numerical formulation used in these pilot comparisons was retained. Early pilot hashes were
# taken at process completion and can therefore reflect validation-only edits made during
# execution; they are retained as reported, not represented as immutable launch snapshots.
# Successful original campaign rows are checked against the frozen
# `campaigns/snapshots/fdtd_a006f39.py` source and their manifest's hash. The two timed-out
# attempts remain recorded. Their successful retries and the additional pair control have
# a separate reduced-reference driver, source digest, and manifest. The corrected cardinal-axis
# control also retains its own source digest. `FDTD_REPRODUCING.md` explains these distinctions.
# All input-file digests are stored below.
# Recorded simulation wall times include concurrent contention and any documented admission
# pauses. They are execution history, not standalone solver-speed benchmarks; resource-event
# logs are retained alongside the simulation records.
#
# This notebook has no simulation dispatch code. Rebuilding it updates only its figures,
# embedded analysis, and `results/patterned_devices_checks.json`. Re-running the expensive
# simulations is a separate, explicitly bounded operation on the shared workstation.

# %%
failed_gates = [row for row in gates if not row["passed"]]
print(f"Analysis/provenance identities: {len(checks)} passed.")
print(f"Numerical gates: {len(gates)-len(failed_gates)} passed; {len(failed_gates)} failed or undefined.")
if failed_gates:
    print("Unresolved acceptance gates:")
    for row in failed_gates:
        print(f"  {row['name']}: value={row['value']}, target={row['target']}")
print("\nFinest saved baseline outputs (resolution 80):")
for label, tags in groups.items():
    row = analysis_rows[tags[-1]]
    print(f"  {label}: converted={row['converted_power']:.7f}, "
          f"unconverted={row['unconverted_power']:.7f}, reflected={row['reflected_power']:.7f}")

record = dict(
    model="3D periodic scalar-dielectric devices in vacuum; stored Meep C++ FDTD outputs",
    analysis_runs_fdtd=False,
    conventions=dict(time="exp(-i omega t)", basis="laboratory Ex,Ey",
                     reference_planes="physical device bounding faces", circular="C_sigma=(1,i sigma)/sqrt(2)",
                     matrix_difference_metric="maximum absolute complex entry across R and T"),
    environment=dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__),
    input_file_sha256=input_hashes,
    frozen_campaign_driver_sha256=driver_hash,
    retry_driver_sha256=retry_driver_hash, corrected_driver_sha256=corrected_driver_hash,
    simulation_source_sha256={tag: row["provenance"]["source_sha256"] for tag, row in records.items()},
    simulation_record_paths=record_sources,
    engine_versions=sorted({row["provenance"]["meep_version"] for row in records.values()}),
    campaign_status=manifest["status"], original_attempts=manifest["completed"],
    retry_campaign_status=retry_manifest["status"], retry_attempts=retry_manifest["completed"],
    reduced_reference_validation=reduced_validation["acceptance"], targets=targets,
    scalar_control_scope=slab_control["scope"],
    cardinal_material_diagnostics=cardinal_summary,
    corrected_cardinal_scattering=exact_cardinal_record,
    aligned_fin_fmm_comparisons=fin_comparisons,
    grid_comparisons=mesh_comparisons, numerical_controls=control_comparisons,
    field_maps=field_summaries, field_source_comparisons=field_source_comparisons, figure_files=figure_files,
    orientation_comparisons=orientation_rows, orientation_grid_dependence=orientation_grid_rows,
    measured_outputs=analysis_rows,
    numerical_acceptance_gates=gates,
    all_numerical_acceptance_gates_passed=not failed_gates,
    animation=dict(path="figures/04_field_phase_cycle.gif",
                   interpretation="harmonic phase reconstruction from saved complex fields, not a pulse-transient movie",
                   source_sha256=hashlib.sha256(Path("_build/animate_fdtd_fields.py").read_bytes()).hexdigest(),
                   gif_sha256=hashlib.sha256(Path("figures/04_field_phase_cycle.gif").read_bytes()).hexdigest()),
    checks=checks,
)
destination = Path("results/patterned_devices_checks.json")
destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
print(f"Saved analysis record: {destination}")
