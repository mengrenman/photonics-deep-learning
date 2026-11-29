# %% [markdown]
# # Diffraction convergence: test the measurement before refining the device
#
# Notebook 05 connected a sequence of rotated dielectric fins to polarization-dependent
# diffraction. Its saved fields supported the expected routing direction, but several
# quantitative checks failed. Increasing the grid resolution did not consistently reduce
# the error. This notebook asks a narrower question first:
#
# **Can we move the observation planes and change the repeated-cell description while
# preserving the same measured scattering problem?**
#
# These checks come before a longer resolution study. A consistent measurement can still
# describe an inaccurate discretization; an inconsistent measurement makes that accuracy
# study difficult to interpret. We keep those two questions separate throughout.
#
# The propagation-phase correction developed here is distinct from the polarization
# geometric phase introduced in Notebook 01. A spatial grid changes the numerical speed
# of a vacuum wave, so moving a detector can introduce an artificial phase difference.
# Calibrating that transport lets us compare the same physical scattering amplitudes.
# It does not fit away the phase acquired inside a fin or assume the twice-angle law
# of an ideal rotated wave plate.
#
# The structure remains a lossless, nondispersive dielectric grating in vacuum at one
# wavelength, with periodic transverse boundaries and absorbing layers along propagation.
# We analyze stored simulations only. Executing this notebook never launches FDTD, changes
# an earlier result, or decides that an expensive campaign should begin.
# The production section is a preserved launch observation: the longer refinement study
# is unfinished at that observation, even though its measurement prerequisites passed.

# %%
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
import importlib.util
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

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


def digest(path):
    path = Path(path)
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    input_hashes[str(path)] = value
    return value


def read_record(path):
    path = Path(path)
    data = path.read_bytes()
    input_hashes[str(path)] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def decode(values):
    array = np.asarray(values, dtype=float)
    return array[..., 0] + 1j*array[..., 1]


def encode(values):
    array = np.asarray(values, dtype=complex)
    return np.stack((array.real, array.imag), axis=-1).tolist()


def check(name, error, tolerance=3e-12):
    """Check an analysis identity or an artifact's recorded provenance."""
    error = float(np.max(np.abs(error)))
    passed = bool(np.isfinite(error) and error <= tolerance)
    checks.append(dict(name=name, error=error, tolerance=tolerance, passed=passed))
    assert passed, f"{name}: {error} > {tolerance}"


def gate(name, value, target, category, **details):
    """Record a numerical criterion without asserting that it passes."""
    observable = value is not None and np.isfinite(value)
    row = dict(name=name, value=float(value) if observable else None, target=target,
               passed=bool(observable and value <= target), category=category, **details)
    gates.append(row)
    return row


def show_and_export(fig, stem):
    folder = Path("figures")
    folder.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        destination = folder / f"06_{stem}.{extension}"
        fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        if extension == "svg":
            text = destination.read_text(encoding="utf-8")
            destination.write_text("\n".join(line.rstrip() for line in text.splitlines())+"\n",
                                   encoding="utf-8")
        figure_files.append(str(destination))
    plt.show()


def circular(sigma):
    if sigma not in (-1, 1):
        raise ValueError("The circular-state sign must be -1 or +1")
    return np.array([1., 1j*sigma])/np.sqrt(2)


circular_basis = np.column_stack((circular(1), circular(-1)))


def maximum_complex_difference(left, right):
    """Maximum absolute matrix entry over both ports and all included orders."""
    return float(max(np.max(abs(a-b)) for a, b in zip(left, right)))


def qualified_helicity_phase_difference(left, right, minimum_power):
    differences, qualifying_channels = [], 0
    for a, b in zip(left, right):
        ah = circular_basis.conj().T @ np.asarray(a) @ circular_basis
        bh = circular_basis.conj().T @ np.asarray(b) @ circular_basis
        mask = (abs(ah)**2 >= minimum_power) & (abs(bh)**2 >= minimum_power)
        differences.extend(abs(np.angle(ah[mask]*bh[mask].conj())).tolist())
        qualifying_channels += int(np.sum(mask))
    return (float(max(differences)) if differences else None), qualifying_channels

# %% [markdown]
# ## 1. What the previous calculation left unresolved
#
# The fifteen failed main-campaign comparisons are not fifteen independent physical
# defects. Several use the same fields, and successive-grid comparisons share a middle
# resolution. Grouping them by what they test makes the next experiment clearer:
#
# - **Grid refinement:** changes in complex amplitudes or qualified phases between
#   resolutions 40, 60, and 80, for the forward, reverse, and aligned configurations.
# - **Numerical settings:** changes under a larger monitor gap, a smaller time step,
#   or a transverse translation relative to the grid.
# - **Independent reference:** disagreement between the aligned array's zero-order
#   amplitudes and the primitive-fin Fourier-modal reference.
#
# The original gap change moved more than an observation surface: the old layout also
# coupled the gap to other longitudinal positions. It therefore did not isolate monitor
# placement. The new check records several planes in one fixed simulation layout.
# Earlier failures remain evidence; a better-controlled comparison does not erase them.

# %%
history_path = Path("results/polarization_beam_splitter_checks.json")
history = read_record(history_path)
check("Notebook05 analysis source digest", int(digest("_build/nb05.py") != history["source_sha256"]), 0)
check("Notebook05 stored analysis checks pass", int(not all(row["passed"] for row in history["checks"])), 0)
historical_failures = history["main_campaign_failed_gates"]
historical_groups = Counter(row["category"] for row in historical_failures)
check("historical main-gate grouping", int(dict(historical_groups) !=
      {"grid": 8, "boundary_or_time_step": 3, "aligned_reference": 4}), 0)
targets = history["targets"]
amplitude_target = targets["max_complex_amplitude_error"]
phase_target = targets["phase_error_rad"]
phase_minimum_power = targets["phase_minimum_power"]
control_target = targets["boundary_time_change"]
print("Historical failures by category:", dict(historical_groups))
print("Unchanged numerical targets:", targets)

group_specs = [
    ("grid", "Grid refinement · 8 failures", "#2369b4"),
    ("boundary_or_time_step", "Numerical settings · 3 failures", "#d65d34"),
    ("aligned_reference", "Primitive-fin reference · 4 failures", "#13856d"),
]
fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.0))
for ax, (category, title, color) in zip(axes, group_specs):
    rows = [row for row in historical_failures if row["category"] == category]
    labels = [row["name"].replace("forward_r", "Forward r").replace("reverse_r", "Reverse r")
              .replace("aligned_r", "Aligned r").replace("primitive-fin FMM", "FMM")
              .replace("qualified phase", "phase") for row in rows]
    ratios = np.array([row["value"]/row["target"] for row in rows])
    ax.barh(np.arange(len(rows)), ratios, color=color, height=.65)
    ax.set_yticks(np.arange(len(rows)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(1, color="#333333", linestyle="--", linewidth=1.2)
    ax.set(xlabel="Measured discrepancy / declared target", title=title)
    ax.set_xlim(.8, max(25., 1.25*max(row["value"]/row["target"] for row in historical_failures)))
    ax.set_xticks([1, 2, 5, 10, 20], [1, 2, 5, 10, 20])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(axis="y", visible=False)
fig.supxlabel("Ratios compare different criteria with their own targets; they are not an error budget.", fontsize=9)
show_and_export(fig, "historical_failure_groups")

# %% [markdown]
# ## 2. What a complex diffraction amplitude means
#
# We use fields proportional to $e^{-i\omega t}$, so a wave traveling with wave vector
# $\mathbf{k}$ has spatial dependence $e^{i\mathbf{k}\cdot\mathbf{r}}$. At normal incidence,
# the supercell of periods $(L_x,L_y)=(2.2,0.55)$ permits five propagating vacuum orders:
# $m=-2,-1,0,1,2$, with transverse wave number $G_m=2\pi m/L_x$ and
#
# $$k_{z,m}=\sqrt{k_0^2-G_m^2},\qquad k_0=2\pi/\lambda_0.$$
#
# A transverse Fourier projection uses $e^{-iG_m x}$ and the saved coordinates and
# quadrature weights. The output of this projection is an electric or magnetic field
# amplitude, not automatically a power fraction. In the right-handed transverse basis,
# for outgoing direction $d=+1$ in transmission and $d=-1$ in reflection,
#
# $$\mathbf{p}_m=(q_z,0,-d q_x),\qquad \mathbf{s}_m=(0,d,0),
# \qquad (q_x,q_z)=(G_m/k_0,k_{z,m}/k_0).$$
#
# With the vacuum impedance absorbed into the magnetic field, multiplying the electric
# amplitudes in this unit-vector basis by $\sqrt{q_z}$ makes their squared norm equal to
# normal outgoing power divided by incident power. The saved scattering matrices map
# incident laboratory $x,y$ amplitudes to these flux-normalized $p,s$ amplitudes.
# At zero order, transmission uses $(x,y)$ and reflection uses $(x,-y)$.
#
# Circular input states are $C_\sigma=(1,i\sigma)/\sqrt{2}$. Output helicity uses the
# analogous vectors in each beam's local $p,s$ frame. A phase comparison only includes
# channels whose power exceeds the same threshold in both compared records. An undefined
# phase at a channel zero is omitted, rather than counted as evidence of agreement.
# The absolute complex-amplitude comparison still includes weak propagating channels.

# %% [markdown]
# ## 3. Several observation planes, one unchanged layout
#
# In a homogeneous exterior, moving an observation plane changes a propagating wave's
# phase. It should not change the scattering amplitude referred back to the physical
# device face. This provides a useful consistency test with a known continuum answer.
#
# Let the device faces be $z=\pm h/2$. A front plane lies a distance $g_f$ before the
# entrance face; a back plane lies a distance $g_b$ after the exit face. After subtracting
# the incident zero order at the front, normalize each plane by its matched empty-cell
# reference. The continuum face factors are
#
# $$r_m^{\rm face}=r_m^{\rm plane}\,e^{-i(k_{z,m}+k_0)g_f},$$
# $$t_m^{\rm face}=t_m^{\rm plane}\,
# e^{ik_0h+i(k_0-k_{z,m})g_b}.$$
#
# The two gaps need not be equal. The normal-incidence reference and the diffracted wave
# have different longitudinal wave numbers, so their propagation factors must both be
# included. Comparing raw plane phases without this correction would test a convention,
# not a numerical error.
#
# The experiment places multiple DFT monitors in the same run. Geometry, source position,
# source pulse, cell boundaries, PML interfaces, time step, and material initialization are
# held fixed. Matched empty references use the corresponding plane locations. Actual
# sampled plane coordinates are retained alongside requested positions.
#
# Finite-grid vacuum propagation is dispersive, and interpolation can affect the numerical
# relation between electric and magnetic fields. The factors above use continuum wave
# numbers. Their residual plane dependence is therefore measured, not assumed to vanish.
# This experiment isolates observation-plane dependence much more tightly than changing
# the entire longitudinal layout. It does not remove material discretization error.

# %%
acceptance = read_record("campaigns/convergence_acceptance.json")
prerequisite_plan_path = Path("campaigns/convergence_prerequisites_plan.json")
prerequisite_plan = read_record(prerequisite_plan_path)
check("prerequisite acceptance bound before execution", int(
    digest(prerequisite_plan["acceptance"]["path"]) != prerequisite_plan["acceptance"]["sha256"]), 0)
prerequisite_targets = acceptance["targets"]
for original, declared in ((amplitude_target, prerequisite_targets["complex_amplitude"]),
                           (phase_target, prerequisite_targets["qualified_phase_rad"]),
                           (control_target, prerequisite_targets["plane_and_time_change"]),
                           (phase_minimum_power, prerequisite_targets["phase_minimum_power"])):
    check("original numerical target retained", original-declared, 0)

helper_path = Path("campaigns/snapshots/diffraction_v3/diffraction.py")
helper_digest = digest(helper_path)
spec = importlib.util.spec_from_file_location("notebook06_frozen_diffraction", helper_path)
df = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = df
spec.loader.exec_module(df)


def plane_record(record, window, gap):
    checkpoint = next(row for row in record["checkpoints"] if row["after_sources"] == window)
    return next(row for row in checkpoint["planes"] if row["gap"] == gap)


def scattering(record, window, gap):
    row = plane_record(record, window, gap)
    return tuple(decode(row[port]) for port in ("reflection", "transmission"))


def verify_field_record(path):
    """Read saved fields and reconstruct the original continuum extraction only."""
    record = read_record(path)
    label = Path(path).stem
    check(f"double precision: {label}", int(record["provenance"]["single_precision"]), 0)
    for source, value in record["provenance"]["source_sha256"].items():
        check(f"executed source: {label}/{source}", int(digest(source) != value), 0)
    orders = df.propagating_orders(record["device"]["period"], record["settings"]["wavelength"])
    check(f"open-order enumeration: {label}", int([order._asdict() for order in orders] != record["orders"]), 0)
    check(f"recorded windows: {label}", int([row["after_sources"] for row in record["checkpoints"]]
          != record["recording_windows"]), 0)
    partial_directory = Path(path).parent/record["partial_directory"]
    parts = {}
    for link in record["checkpoint_artifacts"]:
        part_path = partial_directory/link["path"]
        part = read_record(part_path)
        check(f"checkpoint digest: {part_path}", int(input_hashes[str(part_path)] != link["sha256"]), 0)
        for key in ("device", "settings", "layout", "orders", "monitor_gaps"):
            check(f"checkpoint metadata: {label}/{link['path']}/{key}", int(part[key] != record[key]), 0)
        check(f"checkpoint source map: {part_path}", int(part["source_sha256"] != record["provenance"]["source_sha256"]), 0)
        check(f"checkpoint raw-array descriptor: {part_path}", int(part["artifact"] != link["artifact"]), 0)
        key = (part["kind"], part["input"], part["after_sources"])
        check(f"unique measurement checkpoint: {part_path}", int(key in parts), 0)
        parts[key] = part
        artifact = part["artifact"]
        array_path = partial_directory/artifact["path"]
        check(f"raw-array digest: {array_path}", int(digest(array_path) != artifact["sha256"]), 0)
        with np.load(array_path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        check(f"raw-array keys: {array_path}", int(set(arrays) != set(artifact["arrays"])), 0)
        for name, metadata in artifact["arrays"].items():
            values = arrays[name]
            check(f"raw-array metadata: {array_path}/{name}", int(list(values.shape) != metadata["shape"]
                  or str(values.dtype) != metadata["dtype"] or not np.isfinite(values).all()), 0)
        saved_fields = decode(part["fields"])
        for p, metadata in enumerate(part["plane_metadata"]):
            g, side = divmod(p, 2)
            prefix = f"plane{p}"
            check(f"actual plane coordinate: {part_path}/{p}", arrays[prefix+"_z"]-
                  (2*side-1)*(record["device"]["height"]/2+record["monitor_gaps"][g]))
            check(f"plane weight metadata: {part_path}/{p}", np.sum(arrays[prefix+"_w"])-metadata["weight_sum"])
            if prefix+"_fields" not in arrays:
                continue
            values = arrays[prefix+"_fields"]
            if part["kind"] == "reference":
                column = np.array([np.sum(arrays[prefix+"_w"]*values[..., c])/np.sum(arrays[prefix+"_w"])
                                   for c in range(4)])
                reconstructed = np.stack((column, column[[1, 0, 3, 2]]*[-1, 1, -1, 1]), axis=-1)
            else:
                reconstructed = df.fourier_project(values, arrays[prefix+"_x"], arrays[prefix+"_y"],
                                                    arrays[prefix+"_w"], orders)
            check(f"saved Fourier/reference reconstruction: {part_path}/{p}", reconstructed-saved_fields[g, side])
    for checkpoint in record["checkpoints"]:
        window = checkpoint["after_sources"]
        check(f"all declared plane pairs: {label}/{window}", int([row["gap"] for row in checkpoint["planes"]]
              != record["monitor_gaps"]), 0)
        reference = parts[("reference", None, window)]
        columns = [parts[("input", j, window)] for j in range(2)]
        for j, column in enumerate(columns):
            check(f"matching reference/input time steps: {label}/{window}/{j}", column["time_steps"]-reference["time_steps"], 0)
        for g, plane in enumerate(checkpoint["planes"]):
            coefficients = np.stack([decode(column["fields"])[g] for column in columns], axis=-1)
            references = decode(reference["fields"])[g]
            check(f"assembled column identity: {label}/{window}/{g}", coefficients-decode(plane["coefficients"]))
            check(f"assembled reference identity: {label}/{window}/{g}", references-decode(plane["reference_fields"]))
            recovered = df.face_scattering(coefficients[0], coefficients[1], references, orders,
                                            record["device"]["height"], plane["gap"])
            saved = tuple(decode(plane[port]) for port in ("reflection", "transmission"))
            check(f"continuum face extraction: {label}/{window}/{g}", maximum_complex_difference(recovered, saved))
            r, t = saved
            gram = sum(matrix.conj().T@matrix for port in saved for matrix in port)
            check(f"lossless diagnostic identity: {label}/{window}/{g}", np.linalg.norm(gram-np.eye(2), 2)-plane["lossless_matrix_defect"])
            native = np.asarray(plane["device_net_flux"])
            incident = np.asarray(plane["reference_flux"])
            native_r, native_t = 1-native[0]/incident[0], native[1]/incident[1]
            modal_r, modal_t = np.sum(abs(r)**2, axis=(0, 1)), np.sum(abs(t)**2, axis=(0, 1))
            for name, actual in (("reflected_power_per_input", modal_r), ("transmitted_power_per_input", modal_t),
                                 ("flux_reflected_power_per_input", native_r), ("flux_transmitted_power_per_input", native_t)):
                check(f"power identity: {label}/{window}/{g}/{name}", actual-plane[name])
            discrepancy = max(np.max(abs(native_r-modal_r)), np.max(abs(native_t-modal_t)))
            check(f"native/modal diagnostic identity: {label}/{window}/{g}", discrepancy-plane["max_flux_amplitude_difference"])
    return record, parts


prerequisite_directory = Path("results/convergence_prerequisites_v1")
prerequisite_manifest = read_record(prerequisite_directory/"manifest.json")
check("prerequisite campaign completed", int(prerequisite_manifest["status"] != "complete"), 0)
check("prerequisite plan object", int(prerequisite_manifest["plan"] != prerequisite_plan), 0)
check("prerequisite plan digest", int(prerequisite_manifest["plan_sha256"] != input_hashes[str(prerequisite_plan_path)]), 0)
for path, value in prerequisite_plan["source_sha256"].items():
    check(f"frozen prerequisite source: {path}", int(digest(path) != value), 0)
prerequisite_jobs = {job["tag"]: job for job in prerequisite_plan["jobs"]}
prerequisite_records, prerequisite_parts, prerequisite_paths = {}, {}, {}
for attempt in prerequisite_manifest["completed"]:
    tag = attempt["tag"]
    check(f"declared prerequisite attempt: {tag}", int(tag not in prerequisite_jobs), 0)
    if attempt.get("returncode") != 0:
        print("Retained unsuccessful prerequisite attempt:", tag, attempt.get("returncode"))
        continue
    path = prerequisite_directory/f"{tag}.json"
    check(f"prerequisite output digest: {tag}", int(digest(path) != attempt["output_sha256"]), 0)
    check(f"dispatcher source/binding/artifact check: {tag}", int(not attempt["source_binding_artifact_verified"]), 0)
    record, parts = verify_field_record(path)
    arguments = prerequisite_jobs[tag]["arguments"]
    for key, value in record["settings"].items():
        check(f"planned prerequisite setting: {tag}/{key}", value-arguments.get(key, 1. if key == "wavelength" else value), 0)
    check(f"planned geometry: {tag}", int(record["device"]["name"] != arguments["geometry"]), 0)
    check(f"planned monitor list: {tag}", int(record["monitor_gaps"] != arguments["gaps"]), 0)
    check(f"planned recording windows: {tag}", int(record["recording_windows"] != arguments["windows"]), 0)
    check(f"planned fixed layout gap: {tag}", record["layout"]["layout_gap"]-arguments["layout_gap"], 0)
    expected_ranks = prerequisite_jobs[tag]["ranks"]
    check(f"planned MPI process count: {tag}", len(record["mpi_ranks"])-expected_ranks, 0)
    if arguments["geometry"] in ("aligned", "primitive"):
        centers = [0.] if arguments["geometry"] == "primitive" else [-.825, -.275, .275, .825]
        check(f"planned fin count: {tag}", len(record["device"]["blocks"])-len(centers), 0)
        for j, block in enumerate(record["device"]["blocks"]):
            check(f"planned fin size: {tag}/{j}", np.asarray(block["size"])-[.28, .18, .43])
            check(f"planned fin permittivity: {tag}/{j}", block["epsilon"]-6.25)
            check(f"planned fin angle: {tag}/{j}", block["angle_deg"])
            check(f"planned fin center: {tag}/{j}", np.asarray(block["center"])-
                  [centers[j]+arguments.get("shift_x", 0.), arguments.get("shift_y", 0.), 0.])
    prerequisite_records[tag], prerequisite_parts[tag], prerequisite_paths[tag] = record, parts, str(path)
check("all thirteen prerequisite cases have successful records", int(set(prerequisite_records) != set(prerequisite_jobs)), 0)

# %%
layout_example = prerequisite_records["aligned_r40_plus"]
layout_data = layout_example["layout"]
half_cell = layout_data["nominal_cell"][2]/2
fig, ax = plt.subplots(figsize=(11.5, 3.7))
for y, gap in enumerate(layout_example["monitor_gaps"]):
    ax.plot([-half_cell, half_cell], [y, y], color="#777777", linewidth=1)
    ax.plot([-layout_example["device"]["height"]/2-gap, layout_example["device"]["height"]/2+gap],
            [y, y], "o", color="#2369b4", markersize=7)
    ax.text(half_cell+.06, y, f"gap {gap:g}", va="center", fontsize=9)
for left, right in ((-half_cell, layout_data["nominal_pml_inner_z"][0]),
                    (layout_data["nominal_pml_inner_z"][1], half_cell)):
    ax.axvspan(left, right, color="#999999", alpha=.25, label="PML region" if left == -half_cell else None)
ax.axvspan(*layout_data["physical_faces"], color="#13856d", alpha=.22, label="Device bounding slab")
ax.axvline(layout_data["source_z"], color="#d65d34", linewidth=2, label="Fixed source plane")
for face in layout_data["physical_faces"]:
    ax.axvline(face, color="#13856d", linestyle=":")
ax.plot([], [], "o", color="#2369b4", label="Recorded front/back DFT planes")
ax.set(yticks=[], xlabel=r"Physical coordinate $z/\lambda_0$", ylim=(-.5, 2.5),
       title="All three monitor pairs share the same source, cell, PML, and material grid")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, fontsize=9)
show_and_export(fig, "fixed_layout_planes")

raw_plane_rows, raw_time_rows = [], []
for tag, record in prerequisite_records.items():
    for checkpoint in record["checkpoints"]:
        window = checkpoint["after_sources"]
        pairs = [(a, b) for j, a in enumerate(record["monitor_gaps"]) for b in record["monitor_gaps"][j+1:]]
        spread = max((maximum_complex_difference(scattering(record, window, a), scattering(record, window, b))
                      for a, b in pairs), default=None)
        if spread is not None:
            raw_plane_rows.append(dict(tag=tag, window=window, maximum_plane_spread=spread))
            gate(f"Original continuum planes: {tag}/window{window:g}", spread,
                 prerequisite_targets["plane_and_time_change"], "original_plane_consistency", tag=tag, window=window)
    for a, b in zip(record["recording_windows"][:-1], record["recording_windows"][1:]):
        change = max(maximum_complex_difference(scattering(record, a, gap), scattering(record, b, gap))
                     for gap in record["monitor_gaps"])
        raw_time_rows.append(dict(tag=tag, left_window=a, right_window=b, maximum_change=change))
        gate(f"Recording window: {tag}/{a:g} to {b:g}", change,
             prerequisite_targets["plane_and_time_change"], "recording_time", tag=tag)

plane_table = ["| Original continuum extraction | Window | Maximum plane spread | Target | Pass |",
               "|---|---:|---:|---:|:---:|"]
for row in raw_plane_rows:
    value = row["maximum_plane_spread"]
    plane_table.append(f"| {row['tag']} | {row['window']:g} | {value:.6g} | {control_target:g} | {'yes' if value <= control_target else 'no'} |")
display(Markdown("\n".join(plane_table)))

# %% [markdown]
# The original continuum extraction is retained above, including any failed plane
# comparisons. A possible numerical-exterior correction is a different analysis of the
# same stored fields. It must be derived from the discretized vacuum equations and checked
# independently; fitting it to make these device comparisons pass would not establish a
# valid measurement. The comparison figure will keep the original and validated corrected
# amplitudes side by side, with the same declared plane-consistency target.

# %% [markdown]
# ### Why continuum propagation can leave a finite-grid phase residual
#
# A centered spatial difference acting on a plane wave replaces $ik_j$ by
# $2i\sin(k_j\Delta x/2)/\Delta x$. The staggered time difference makes the analogous
# replacement for $\omega$. Combining the vacuum curl equations therefore gives, in
# units where $c=1$ and for equal spacing in all directions,
#
# $$\left[\frac{\sin(\omega\Delta t/2)}{\Delta t}\right]^2
# =\sum_{j=x,y,z}\left[\frac{\sin(k_j\Delta x/2)}{\Delta x}\right]^2.$$
#
# This is the fundamental-branch Yee dispersion relation. The difference symbols and
# dispersion derivation are documented in the
# [PIConGPU FDTD reference](https://picongpu.readthedocs.io/en/0.6.0/models/AOFDTD.html).
# For a fixed physical frequency and transverse order, it defines a numerical longitudinal
# wave number $\kappa_m$ which differs from the continuum $k_{z,m}$. The helper rejects
# evanescent, grazing, and aliased discrete branches instead of assigning them a
# propagating phase. Meep also identifies numerical dispersion as a finite-resolution
# effect; see its [numerical-dispersion FAQ](https://meep.readthedocs.io/en/latest/FAQ/#how-does-meep-deal-with-numerical-dispersion).
#
# Write $\Delta_m=\kappa_m-k_{z,m}$ and $\Delta_0=\kappa_0-k_0$ for the diffracted and
# normal-incidence reference waves. Replacing only the exterior continuum propagation
# gives the following multipliers on the already saved matrices:
#
# $$R_m^{\rm corrected}=e^{-i(\Delta_m+\Delta_0)g_f}R_m^{\rm original},$$
# $$T_m^{\rm corrected}=e^{i(\Delta_0-\Delta_m)g_b}T_m^{\rm original}.$$
#
# These are phase factors common to both polarization rows and both incident columns of
# each order. Consequently they preserve every order's power, helicity fractions, and
# total power-balance diagnostics. They retain the common $e^{ik_0h}$ empty-reference
# convention, so vacuum transmission still reports the original physical vacuum phase.
# They do **not** correct the material interfaces, interior propagation, field interpolation,
# numerical impedance, finite recording window, or absorbing boundaries.
#
# An independent oblique-vacuum experiment must check the predicted phase advance for
# both signs of the nonzero orders. Device agreement alone is insufficient to approve
# the correction. The corrected result is stored separately and bound to its helper
# source; the original extraction and failed prerequisite decision remain unchanged.

# %%
def plane_spreads(records, transform):
    rows = []
    for tag, record in records.items():
        gaps = record["monitor_gaps"]
        if len(gaps) < 2:
            continue
        for checkpoint in record["checkpoints"]:
            window = checkpoint["after_sources"]
            pairs = [(a, b) for j, a in enumerate(gaps) for b in gaps[j+1:]]
            spread = max(maximum_complex_difference(transform(record, window, a), transform(record, window, b))
                         for a, b in pairs)
            rows.append(dict(tag=tag, window=window, maximum_plane_spread=spread))
    return rows


def plot_plane_transport(original_rows, corrected_rows):
    """Show two separately validated analyses of the same stored fields."""
    original = {(row["tag"], row["window"]): row for row in original_rows}
    corrected = {(row["tag"], row["window"]): row for row in corrected_rows}
    check("before/after plane comparison covers the same cases", int(set(original) != set(corrected)), 0)
    tags = list(dict.fromkeys(row["tag"] for row in original_rows))
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, .43*len(tags))))
    for j, (rows, color, marker, label) in enumerate((
            (original_rows, "#d65d34", "o", "Original continuum exterior phase"),
            (corrected_rows, "#2369b4", "s", "Analytic Yee exterior phase"))):
        values = [max(row["maximum_plane_spread"] for row in rows if row["tag"] == tag) for tag in tags]
        ax.plot(values, np.arange(len(tags))+(j-.5)*.18, marker, color=color, label=label)
    labels = [tag.replace("_r", " · r").replace("_plus", " · + shift").replace("_minus", " · − shift") for tag in tags]
    ax.set_yticks(np.arange(len(tags)), labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(control_target, color="#333333", linestyle="--", label="Unchanged plane target")
    ax.set(xlabel="Maximum complex R/T spread over planes and recording windows",
           title="Same fields and layout · separate exterior-phase analyses")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=1, fontsize=9)
    show_and_export(fig, "exterior_phase_before_after")

# %% [markdown]
# ## 4. The same aligned array in a primitive cell and a supercell
#
# Four identical aligned fins spaced by $p=0.55$ can be described by a cell of width $p$
# containing one fin or by a cell of width $4p$ containing four. At normal incidence these
# describe the same infinite periodic material. At wavelength one, the primitive cell
# has only a propagating zero order. When expressed in the supercell's order labels,
# exact primitive periodicity therefore forbids all propagating $m\ne0$ channels.
#
# The useful comparison has two parts: compare the complex zero-order reflection and
# transmission matrices, and measure any forbidden-order power in the supercell. A
# maximum-entry difference tests amplitude and phase together. The largest eigenvalue of
# the sum $\sum_{m\ne0} S_m^\dagger S_m$ bounds forbidden-order power over all normalized
# coherent inputs; checking only horizontal illumination would miss other combinations.
#
# This statement concerns the continuous structure. To test its discretization fairly,
# the two descriptions must also match the intended registration. We compare actual
# material boundaries, native field coordinates relative to the repeated geometry,
# grid spacing and staggering, sampled inverse-permittivity entries, longitudinal layout,
# pulse, recording windows, and face references. Merely choosing the same integer
# resolution or inspecting the nominal number of cell intervals is not sufficient.
#
# A global translation has the known Fourier phase $e^{-iG_m\Delta x}$; remove that phase
# before comparing translated nonzero-order amplitudes. At zero order it is unity.
# Previous tiny translations restored sampled pitch symmetry at one grid but did not
# remove the aligned-array discrepancy from the independent FMM reference. Better
# symmetry and better physical accuracy are different observations.
#
# A primitive/supercell match checks a particular representation change. It does not
# validate the rotated four-fin ramp, which genuinely has a larger primitive period,
# and it does not establish convergence of the aligned geometry to continuum Maxwell
# theory. The independent primitive-fin FMM comparison remains necessary.

# %%
native_review = read_record("results/convergence_registration_shifted/review.json")
check("declared native registration review digest", int(digest(prerequisite_plan["native_registration"]["path"])
      != prerequisite_plan["native_registration"]["sha256"]), 0)
check("native review source", int(digest("campaigns/convergence_registration_review.py") != native_review["source_sha256"]), 0)
for path, value in native_review["input_sha256"].items():
    check(f"native registration input: {path}", int(digest(path) != value), 0)
check("native review integrity checks", int(not all(row["passed"] for row in native_review["checks"])), 0)
native_groups = {}
for row in native_review["comparisons"]:
    key = (row["family"], row["resolution"], row["primitive_key"])
    native_groups.setdefault(key, []).append(row)
native_summary = []
for (family, resolution, primitive_key), rows in native_groups.items():
    coordinate_difference = max(component["maximum_nearest_coordinate_distance"] for row in rows for component in row["rows"])
    values = [row["maximum_material_difference"] for row in rows if row["maximum_material_difference"] is not None]
    material_difference = max(values) if values else None
    summary = dict(family=family, resolution=resolution, primitive_key=primitive_key,
        compared_fins=len(rows), all_native_coordinates_matched=all(row["coordinate_match"] for row in rows),
        maximum_coordinate_difference=coordinate_difference, maximum_material_difference=material_difference,
        all_native_pairs_passed=all(row["native_pair_passed"] for row in rows))
    native_summary.append(summary)
    if family != "unshifted":
        check(f"all four fins sampled: {family}/r{resolution}", len(rows)-4, 0)
        gate(f"Native coordinates: {family}/r{resolution}", coordinate_difference,
             prerequisite_targets["native_coordinate_difference"], "native_registration")
        gate(f"Native material: {family}/r{resolution}", material_difference,
             prerequisite_targets["native_material_difference"], "native_registration")
native_table = ["| Registration family | Grid | Primitive case | All coordinates matched | Maximum native tensor difference |",
                "|---|---:|---|:---:|---:|"]
for row in native_summary:
    material = "not comparable" if row["maximum_material_difference"] is None else f"{row['maximum_material_difference']:.6g}"
    native_table.append(f"| {row['family']} | {row['resolution']} | {row['primitive_key']} | "
                        f"{'yes' if row['all_native_coordinates_matched'] else 'no'} | {material} |")
display(Markdown("\n".join(native_table)))

# %% [markdown]
# The centered primitive cell matches the r40 supercell's sampled native coordinates and
# material. At r60, matching coordinates requires a half-cell offset. That offset alone
# still leaves a sampled material discrepancy near corners. The planned field comparisons
# therefore use both signs of a common tiny translation, with the appropriate primitive
# offset; neither sign is selected by closeness to the FMM result.
#
# The original shifted comparison receipt reported two unmatched boundary rows because
# its tile-selection analysis did not unwrap the last fin across the periodic boundary.
# The separate review corrects that coordinate analysis, retains the original receipt and
# raw samples, and compares only points owned by the native grid. A missing coordinate
# match is marked **not comparable**, never represented as zero material error. These
# are zero-step tests on saved native planes, not a statement about every voxel.

# %%
primitive_rows = []
for resolution in (40, 60):
    for sign in ("minus", "plus"):
        super_tag, primitive_tag = f"aligned_r{resolution}_{sign}", f"primitive_r{resolution}_{sign}"
        supercell, primitive = prerequisite_records[super_tag], prerequisite_records[primitive_tag]
        check(f"primitive/supercell scalar settings: r{resolution}/{sign}", int(supercell["settings"] != primitive["settings"]), 0)
        for key in ("layout_gap", "source_z", "physical_faces", "nominal_pml_inner_z"):
            check(f"primitive/supercell longitudinal layout: r{resolution}/{sign}/{key}",
                  np.asarray(supercell["layout"][key])-primitive["layout"][key])
        super_orders = [(order["mx"], order["my"]) for order in supercell["orders"]]
        primitive_orders = [(order["mx"], order["my"]) for order in primitive["orders"]]
        check(f"primitive has only zero open order: r{resolution}/{sign}", int(primitive_orders != [(0, 0)]), 0)
        zero = super_orders.index((0, 0))
        forbidden = [i for i, order in enumerate(super_orders) if order != (0, 0)]
        for window in supercell["recording_windows"]:
            for gap in supercell["monitor_gaps"]:
                sr, pr = scattering(supercell, window, gap), scattering(primitive, window, gap)
                difference = maximum_complex_difference(tuple(port[zero] for port in sr), tuple(port[0] for port in pr))
                gram = sum(matrix.conj().T@matrix for port in sr for matrix in port[forbidden])
                leakage = float(np.linalg.norm(gram, 2))
                row = dict(resolution=resolution, translation_sign=sign, window=window, gap=gap,
                           supercell=super_tag, primitive=primitive_tag, zero_order_complex_difference=difference,
                           forbidden_order_power_operator_norm=leakage)
                primitive_rows.append(row)
                gate(f"Primitive/supercell: r{resolution}/{sign}/window{window:g}/gap{gap:g}", difference,
                     prerequisite_targets["primitive_supercell_amplitude"], "primitive_equivalence")
                gate(f"Forbidden orders: r{resolution}/{sign}/window{window:g}/gap{gap:g}", leakage,
                     prerequisite_targets["forbidden_order_power"], "primitive_forbidden_orders")

single, multiple = prerequisite_records["aligned_r40_single_plus"], prerequisite_records["aligned_r40_plus"]
for key in ("device", "settings", "layout"):
    check(f"monitor-list fixed {key}", int(single[key] != multiple[key]), 0)
for j in range(2):
    check(f"monitor-list actual native grid input{j}",
          int(single["execution"][j]["native_grid"] != multiple["execution"][j]["native_grid"]), 0)
monitor_list_rows = []
for window in single["recording_windows"]:
    difference = maximum_complex_difference(scattering(single, window, .8), scattering(multiple, window, .8))
    monitor_list_rows.append(dict(window=window, common_gap=.8, maximum_complex_difference=difference))
    gate(f"Adding monitors with fixed layout: window{window:g}", difference,
         prerequisite_targets["monitor_list_invariance"], "monitor_list_invariance")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for j, (sign, color) in enumerate((("minus", "#2369b4"), ("plus", "#d65d34"))):
    for ax, key in zip(axes, ("zero_order_complex_difference", "forbidden_order_power_operator_norm")):
        maxima = [max(row[key] for row in primitive_rows if row["resolution"] == resolution
                      and row["translation_sign"] == sign) for resolution in (40, 60)]
        ax.semilogy([40, 60], maxima, "o-" if j == 0 else "s--", color=color,
                    markerfacecolor=color if j == 0 else "none", label=f"Tiny-translation sign: {sign}")
        ax.set_xticks([40, 60], [40, 60])
        ax.set_xlabel(r"Grid points per $\lambda_0$")
axes[0].axhline(prerequisite_targets["primitive_supercell_amplitude"], color="#333333", linestyle="--")
axes[1].axhline(prerequisite_targets["forbidden_order_power"], color="#333333", linestyle="--")
axes[0].set(title="Matched descriptions of the aligned array", ylabel="Max zero-order complex R/T difference")
axes[1].set(title="Forbidden supercell diffraction", ylabel="Nonzero-order power operator norm")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9)
fig.suptitle("Worst recorded plane and window · both translation signs retained")
show_and_export(fig, "primitive_supercell_comparison")

# %% [markdown]
# ## 5. The prerequisite decision is narrower than an accuracy claim
#
# The saved prerequisite plan supplies its criteria before the expensive continuation.
# Here each reported outcome belongs to one of three distinct categories:
#
# | Category | What it establishes | What it does not establish |
# |---|---|---|
# | Artifact and analysis checks | Stored sources, settings, fields, and derived quantities are consistent | The fields approximate the continuum accurately |
# | Prerequisite comparisons | The tested plane and repeated-cell changes meet their declared criteria | Every device amplitude has converged |
# | Refinement and independent-reference comparisons | Stability over the specified resolutions and agreement with a separate method | A rigorous error bound outside those tested families |
#
# A prerequisite failure must be displayed with the same definition and threshold used
# when the experiment was planned. Passing a later comparison cannot silently relabel an
# earlier failure. If the planned continuation was not admitted or did not complete, the
# notebook must say so rather than constructing a resolution curve from missing data.

# %% [markdown]
# ### A reflected slab tests the longitudinal convention independently
#
# The homogeneous calibration slab has permittivity 2.25 and thickness 0.2. Its exact
# transverse invariance permits a one-dimensional calculation using the same FDTD engine.
# At the matched r40 layout this reduction is compared with the actual three-dimensional
# slab fields. A finer r80 one-dimensional result then tests the analytic Fresnel amplitudes.
# This is a reduction check and an analytic reference, not another three-dimensional solver.
#
# Reflection matters here: a vacuum identity alone has no reflected wave with which to
# check the round-trip face phase. A transmitted vacuum wave normalized to the same-output
# empty reference can agree even when that reflected phase convention remains inaccurate
# at finite grid spacing. We therefore retain the slab's plane dependence and analytic
# errors separately.

# %%
slab_receipt = read_record("results/convergence_slab_reference/receipt.json")
check("homogeneous reduction completed", int(slab_receipt["status"] != "complete"), 0)
check("homogeneous reduction source", int(digest("campaigns/convergence_slab_reference.py") != slab_receipt["source_sha256"]), 0)
check("homogeneous reduction frozen driver", int(digest(prerequisite_plan["driver"]) != slab_receipt["convergence_driver_sha256"]), 0)
check("homogeneous reduction binds actual 3D slab", int(digest(prerequisite_paths["slab_r40"])
      != slab_receipt["three_d_input_sha256"]), 0)
slab_rows, slab_reduction_rows = [], []
for record in slab_receipt["cases"]:
    resolution = record["settings"]["resolution"]
    path = Path("results/convergence_slab_reference")/f"r{resolution}.json"
    check(f"slab receipt matches individual r{resolution}", int(read_record(path) != record), 0)
    check(f"slab calibration height r{resolution}", record["device"]["height"]-.2)
    check(f"slab calibration permittivity r{resolution}", record["device"]["blocks"][0]["epsilon"]-2.25)
    for link in record["checkpoint_artifacts"]:
        part_path = path.parent/record["partial_directory"]/link["path"]
        part = read_record(part_path)
        check(f"slab checkpoint digest: {part_path}", int(input_hashes[str(part_path)] != link["sha256"]), 0)
        if link["artifact"]:
            raw_path = part_path.parent/link["artifact"]["path"]
            check(f"slab raw-array digest: {raw_path}", int(digest(raw_path) != link["artifact"]["sha256"]), 0)
    exact = decode(record["exact_reflection"]), decode(record["exact_transmission"])
    zero = record["zero_order_index"]
    for checkpoint in record["checkpoints"]:
        window = checkpoint["after_sources"]
        for plane in checkpoint["planes"]:
            gap = plane["gap"]
            actual = tuple(decode(plane[port])[zero] for port in ("reflection", "transmission"))
            error = maximum_complex_difference(actual, exact)
            check(f"slab analytic error identity r{resolution}/{window}/{gap}",
                  error-plane["fresnel_comparison"]["max_complex_amplitude_error"])
            slab_rows.append(dict(resolution=resolution, window=window, gap=gap,
                amplitude_error=error, phase_error_rad=plane["fresnel_comparison"]["max_phase_error_rad"]))
            if resolution == 40:
                full = scattering(prerequisite_records["slab_r40"], window, gap)
                reduced = tuple(decode(plane[port]) for port in ("reflection", "transmission"))
                difference = maximum_complex_difference(full, reduced)
                slab_reduction_rows.append(dict(window=window, gap=gap, maximum_complex_difference=difference))
                gate(f"Actual 1D/3D slab r40/window{window:g}/gap{gap:g}", difference,
                     prerequisite_targets["slab_1d_3d_equivalence"], "slab_reduction")
            gate(f"Original continuum slab r{resolution}/window{window:g}/gap{gap:g}: analytic amplitude",
                 error, amplitude_target, "original_slab_reference")
            gate(f"Original continuum slab r{resolution}/window{window:g}/gap{gap:g}: analytic phase",
                 plane["fresnel_comparison"]["max_phase_error_rad"], phase_target, "original_slab_reference")
print("Largest measured 1D/3D slab matrix difference:", max(row["maximum_complex_difference"] for row in slab_reduction_rows))

# %%
reference = read_record("results/diffraction_reference/reference.json")
reference_extension = read_record("results/diffraction_reference/extension.json")
for owner in (reference, reference_extension):
    for path, value in owner["source_hashes"].items():
        check(f"grating reference source: {path}", int(digest(path) != value), 0)
reference_id = reference["selected_reference_id"]
reference_row = next(row for row in reference["cases"] if row["id"] == reference_id)
for key, value in dict(period_x=2.2, period_y=.55, width_x=.7, width_y=.55,
                       depth=.2, eps_in=2.25, eps_out=1., eps_cover=1., eps_substrate=1.,
                       wavelength=1., incidence_kx=0., incidence_ky=0., ridge_center_x=0.).items():
    check(f"grating FMM geometry: {key}", reference_row["geometry"][key]-value)
reference_orders = prerequisite_records["grating_r40"]["orders"]
reference_qz = np.array([order["kz"]/order["k0"] for order in reference_orders])
reference_rt = []
for port, direction in (("reflection", -1), ("transmission", 1)):
    matrix = decode(reference_row[port]).copy()
    matrix[:, 0, :] /= np.sqrt(reference_qz)[:, None]
    matrix[:, 1, :] *= direction*np.sqrt(reference_qz)[:, None]
    check(f"independent FMM flux conversion: {port}",
          np.array([item.conj().T@item for item in matrix])-decode(reference_row["power_grams"][port]))
    reference_rt.append(matrix)


def grating_reference_comparisons(transform, records=None):
    rows = []
    records = prerequisite_records if records is None else records
    for tag in ("grating_r40", "grating_r60"):
        record = records[tag]
        check(f"grating matches FMM material: {tag}", record["device"]["blocks"][0]["epsilon"]-2.25)
        check(f"grating matches FMM dimensions: {tag}", np.asarray(record["device"]["blocks"][0]["size"])-[.7, .55, .2])
        for checkpoint in record["checkpoints"]:
            window = checkpoint["after_sources"]
            for gap in record["monitor_gaps"]:
                actual = transform(record, window, gap)
                amplitude = maximum_complex_difference(actual, reference_rt)
                phase, count = qualified_helicity_phase_difference(actual, reference_rt, phase_minimum_power)
                rows.append(dict(tag=tag, resolution=record["settings"]["resolution"], window=window,
                                 gap=gap, amplitude_error=amplitude, phase_error_rad=phase,
                                 qualified_phase_channels=count))
    return rows


original_grating_rows = grating_reference_comparisons(scattering)
for row in original_grating_rows:
    label = f"{row['tag']}/window{row['window']:g}/gap{row['gap']:g}"
    gate(f"Original grating FMM amplitude: {label}", row["amplitude_error"], amplitude_target, "original_grating_reference")
    gate(f"Original grating FMM phase: {label}", row["phase_error_rad"], phase_target, "original_grating_reference")

vacuum = prerequisite_records["vacuum_r40"]
vacuum_orders = [(order["mx"], order["my"]) for order in vacuum["orders"]]
vacuum_zero = vacuum_orders.index((0, 0))
expected_r = np.zeros((len(vacuum_orders), 2, 2), complex)
expected_t = expected_r.copy()
expected_t[vacuum_zero] = np.exp(2j*np.pi*vacuum["device"]["height"]/vacuum["settings"]["wavelength"])*np.eye(2)
for window in vacuum["recording_windows"]:
    for gap in vacuum["monitor_gaps"]:
        error = maximum_complex_difference(scattering(vacuum, window, gap), (expected_r, expected_t))
        gate(f"Vacuum identity: window{window:g}/gap{gap:g}", error,
             prerequisite_targets["vacuum_identity"], "vacuum_identity")

initial_validation_attempt = read_record("results/convergence_prerequisites_v1/validation.json")
check("retained initial validator source", int(digest("campaigns/snapshots/convergence_validator_initial_path_failure.py")
      != initial_validation_attempt["source_sha256"]), 0)
original_validation = read_record("results/convergence_prerequisites_v1/validation_numeric.json")
check("original numerical validator source", int(digest("campaigns/validate_convergence_prerequisites.py")
      != original_validation["source_sha256"]), 0)
for path, value in original_validation["input_sha256"].items():
    check(f"original validation input: {path}", int(digest(path) != value), 0)
check("original validation completed its analysis", int(original_validation["status"] != "complete"), 0)
check("original validation integrity checks", int(not all(row["passed"] for row in original_validation["checks"])), 0)
print("Original complete validator gate summary:", original_validation["gate_summary"])
print("Original approval for a long campaign:", original_validation["approved_for_long_campaign"])

# %% [markdown]
# The first validator invocation stopped before reading data because its command-line
# path was resolved twice. That failed attempt and its source are retained. The separate
# completed numerical validation is the evidence for the original prerequisite decision.
# Its gate inventory includes the one-dimensional reference planes as well as the thirteen
# field cases; a count from a smaller plotted subset is not the same inventory.

# %% [markdown]
# ### Independent nonzero-order vacuum propagation
#
# The calibration source is a periodic current sheet with profile
# $\cos(2\pi m x/L_x)$, exciting both $+m$ and $-m$ at once. Separate electric-current
# directions provide the two input columns. These are vacuum propagation tests, not
# normal-incidence scattering runs or a claim that the source launches unit power.
#
# Each nonzero channel is anchored at its lowest actual observation coordinate. Its
# remaining plane amplitudes are predicted using the analytic $\kappa_m$ and the saved
# time step. Ratios remove the unknown source strength. Both signs, both inputs, and
# all three groups of planes are checked: front only, back only, and all planes together.
# Passing the two separate sides does not silently qualify the all-plane comparison.
# The last recording window and the preceding window change supply the declared
# admission criteria; earlier transient results remain visible.
#
# The reported undesired-order coefficient norm is an electric/magnetic field ratio,
# not a power fraction. A fixed-wave-number forward/backward fit is only a diagnostic:
# its residual can include interpolation, finite-time contamination, and imperfect
# absorption. No fitted wave number is substituted into the phase correction.

# %%
yee_path = Path("yee_exterior.py")
yee_hash = digest(yee_path)
check("declared exterior helper digest", int(yee_hash != "ab84687b925cb4321c13f46dd54d539bcdb4a069e86dc06d2ed97b0cc848e7ba"), 0)
yee_spec = importlib.util.spec_from_file_location("notebook06_yee_exterior", yee_path)
yee = importlib.util.module_from_spec(yee_spec)
sys.modules[yee_spec.name] = yee
yee_spec.loader.exec_module(yee)
vacuum_plan_path = Path("campaigns/convergence_vacuum_plan.json")
vacuum_plan = read_record(vacuum_plan_path)
vacuum_acceptance = read_record("campaigns/convergence_vacuum_acceptance.json")
check("independent vacuum acceptance digest", int(digest(vacuum_plan["acceptance"]["path"]) != vacuum_plan["acceptance"]["sha256"]), 0)
vacuum_directory = Path("results/convergence_vacuum_v1")
vacuum_manifest = read_record(vacuum_directory/"manifest.json")
check("independent vacuum campaign completed", int(vacuum_manifest["status"] != "complete"), 0)
check("independent vacuum execution plan", int(vacuum_manifest["plan"] != vacuum_plan), 0)
check("independent vacuum plan digest", int(vacuum_manifest["plan_sha256"] != input_hashes[str(vacuum_plan_path)]), 0)
for path, value in vacuum_plan["source_sha256"].items():
    check(f"frozen vacuum source: {path}", int(digest(path) != value), 0)
vacuum_jobs = {job["tag"]: job for job in vacuum_plan["jobs"]}
vacuum_order_records, vacuum_transfer_rows, vacuum_temporal_rows = {}, [], []
for attempt in vacuum_manifest["completed"]:
    tag = attempt["tag"]
    check(f"planned vacuum attempt: {tag}", int(tag not in vacuum_jobs), 0)
    if attempt.get("returncode") != 0:
        print("Retained unsuccessful vacuum attempt:", tag, attempt.get("returncode"))
        continue
    path = vacuum_directory/f"{tag}.json"
    record = read_record(path)
    check(f"independent vacuum output digest: {tag}", int(input_hashes[str(path)] != attempt["output_sha256"]), 0)
    check(f"vacuum source profile: {tag}", int(record["source_profile"] != "cos(2*pi*m*x/Lx)"), 0)
    for source, value in record["provenance"]["source_sha256"].items():
        check(f"independent vacuum executed source: {tag}/{source}", int(digest(source) != value), 0)
    arguments = vacuum_jobs[tag]["arguments"]
    for key, value in record["settings"].items():
        check(f"independent vacuum setting: {tag}/{key}", value-arguments.get(key, 1. if key == "wavelength" else value), 0)
    check(f"independent vacuum source order: {tag}", record["source_order"]-arguments["order"], 0)
    check(f"independent vacuum windows: {tag}", int(record["recording_windows"] != vacuum_acceptance["required_windows"]), 0)
    for link in record["checkpoint_artifacts"]:
        part_path = path.parent/record["partial_directory"]/link["path"]
        part = read_record(part_path)
        check(f"vacuum checkpoint digest: {part_path}", int(input_hashes[str(part_path)] != link["sha256"]), 0)
        artifact = link["artifact"]
        check(f"vacuum array descriptor: {part_path}", int(part["artifact"] != artifact), 0)
        array_path = part_path.parent/artifact["path"]
        check(f"vacuum raw-array digest: {array_path}", int(digest(array_path) != artifact["sha256"]), 0)
        with np.load(array_path, allow_pickle=False) as archive:
            for key, metadata in artifact["arrays"].items():
                values = archive[key]
                check(f"vacuum raw-array metadata: {array_path}/{key}", int(not np.isfinite(values).all()
                      or list(values.shape) != metadata["shape"] or str(values.dtype) != metadata["dtype"]), 0)
    for checkpoint in record["checkpoints"]:
        window = checkpoint["after_sources"]
        coefficients = decode(checkpoint["coefficients"])
        z = np.asarray(checkpoint["actual_z"]).reshape(-1)
        fields = coefficients.reshape(len(z), len(record["orders"]), 4, 2)
        groups = {"all_planes": np.arange(len(z)), "front_planes": np.flatnonzero(z < 0),
                  "back_planes": np.flatnonzero(z > 0)}
        for prediction in checkpoint["analysis"]["transfer_predictions"]:
            column, order = prediction["input"], prediction["order"]
            order_index = next(i for i, item in enumerate(record["orders"]) if item["mx"] == order["mx"] and item["my"] == order["my"])
            dt = checkpoint["time_records"][column]["dt"]
            kappa = float(yee.vacuum_kz(order["k0"], order["kx"], order["ky"], 1/record["settings"]["resolution"], dt))
            for group, indices in groups.items():
                indices = indices[np.argsort(z[indices])]
                observed = fields[indices, order_index, :, column]
                anchor = observed[0]
                predicted = anchor[None, :]*np.exp(1j*kappa*(z[indices]-z[indices[0]]))[:, None]
                error = float(np.max(np.linalg.norm(observed-predicted, axis=1))/np.linalg.norm(anchor))
                saved = prediction["groups"][group]
                check(f"vacuum analytic wave number: {tag}/{window}/{column}/{order['mx']}/{group}",
                      kappa-saved["predicted_discrete_kz"])
                check(f"vacuum transfer reconstruction: {tag}/{window}/{column}/{order['mx']}/{group}",
                      error-saved["max_discrete_relative_vector_error"])
                vacuum_transfer_rows.append(dict(tag=tag, resolution=record["settings"]["resolution"],
                    window=window, input=column, order=order["mx"], group=group,
                    discrete_error=error, continuum_error=saved["max_continuum_relative_vector_error"]))
                gate(f"Independent vacuum transfer: {tag}/{window:g}/input{column}/m{order['mx']:+d}/{group}",
                     error, vacuum_acceptance["relative_complex_transfer"], "vacuum_transfer",
                     admission_window=window == max(record["recording_windows"]))
        for row in checkpoint["analysis"]["undesired_orders"]:
            gate(f"Vacuum undesired-order norm: {tag}/{window:g}/input{row['input']}",
                 row["max_undesired_coefficient_norm_ratio"], vacuum_acceptance["undesired_coefficient_norm_ratio"],
                 "vacuum_undesired_order", admission_window=window == max(record["recording_windows"]))
    for row in record["temporal_changes"]:
        vacuum_temporal_rows.append(dict(tag=tag, **row))
        gate(f"Independent vacuum window: {tag}/{row['earlier_window']:g} to {row['later_window']:g}",
             row["max_relative_channel_change"], vacuum_acceptance["relative_complex_window_change"],
             "vacuum_recording_time", admission_window=row["later_window"] == max(record["recording_windows"]))
    vacuum_order_records[tag] = record
check("all four independent vacuum cases present", int(set(vacuum_order_records) != set(vacuum_jobs)), 0)


def corrected_scattering(record, window, gap):
    checkpoint = next(row for row in record["checkpoints"] if row["after_sources"] == window)
    time_steps = [row["dt"] for row in checkpoint["time_records"]]
    check("correction uses the same actual time step for both columns", time_steps[0]-time_steps[1], 0)
    original = scattering(record, window, gap)
    corrected = yee.correct_face_amplitudes(*original, record["orders"], record["settings"]["resolution"], time_steps[0], gap)
    for left, right in zip(original, corrected):
        check("exterior phase preserves every matrix-entry power", abs(left)**2-abs(right)**2)
    return corrected


corrected_plane_rows = plane_spreads(prerequisite_records, corrected_scattering)
plot_plane_transport(raw_plane_rows, corrected_plane_rows)
corrected_grating_rows = grating_reference_comparisons(corrected_scattering)
for row in corrected_plane_rows:
    gate(f"Yee exterior planes: {row['tag']}/window{row['window']:g}", row["maximum_plane_spread"],
         control_target, "yee_plane_consistency")
for row in corrected_grating_rows:
    label = f"{row['tag']}/window{row['window']:g}/gap{row['gap']:g}"
    gate(f"Yee exterior grating FMM amplitude: {label}", row["amplitude_error"], amplitude_target, "yee_grating_reference")
    gate(f"Yee exterior grating FMM phase: {label}", row["phase_error_rad"], phase_target, "yee_grating_reference")

fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True, sharey=True)
for ax, tag in zip(axes.flat, vacuum_jobs):
    selected = [row for row in vacuum_transfer_rows if row["tag"] == tag]
    windows = sorted({row["window"] for row in selected})
    for group, label, marker in (("all_planes", "All planes · Yee", "o"),
                                 ("front_planes", "Front planes · Yee", "s"),
                                 ("back_planes", "Back planes · Yee", "^")):
        values = [max(row["discrete_error"] for row in selected if row["group"] == group and row["window"] == window)
                  for window in windows]
        ax.semilogy(windows, values, marker+"-", label=label)
    continuum = [max(row["continuum_error"] for row in selected if row["group"] == "all_planes" and row["window"] == window)
                 for window in windows]
    ax.semilogy(windows, continuum, "x:", color="#888888", label="All planes · continuum")
    ax.axhline(vacuum_acceptance["relative_complex_transfer"], color="#333333", linestyle="--", label="Declared transfer target")
    ax.set_xticks(windows, [f"{window:g}" for window in windows])
    record = vacuum_order_records[tag]
    ax.set_title(f"r{record['settings']['resolution']} · source orders ±{record['source_order']}")
for ax in axes[-1]:
    ax.set_xlabel(r"Recording time after the pulse ($\lambda_0/c$)")
for ax in axes[:, 0]:
    ax.set_ylabel("Max relative complex field-transfer error")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=9)
fig.suptitle("Independent vacuum calibration · worst of both input directions and both order signs")
show_and_export(fig, "independent_vacuum_transport")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for resolution, color in ((40, "#2369b4"), (60, "#d65d34")):
    for rows, style, method in ((original_grating_rows, "o--", "continuum"), (corrected_grating_rows, "s-", "Yee exterior")):
        selected = sorted((row for row in rows if row["resolution"] == resolution and row["window"] == 80), key=lambda row: row["gap"])
        for ax, key in zip(axes, ("amplitude_error", "phase_error_rad")):
            ax.semilogy([row["gap"] for row in selected], [row[key] for row in selected], style,
                        color=color, markerfacecolor="none" if method == "continuum" else color,
                        label=f"r{resolution} · {method}")
for ax, target in zip(axes, (amplitude_target, phase_target)):
    ax.axhline(target, color="#333333", linestyle="--")
    ax.set(xlabel=r"Monitor distance from physical face ($\lambda_0$)", xticks=[.6, .8, 1.])
axes[0].set(title="All propagating orders", ylabel="Max flux-normalized complex amplitude error")
axes[1].set(title=f"Qualified helicity channels · power ≥ {phase_minimum_power:g}", ylabel="Max phase error (rad)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9)
fig.suptitle("Lamellar grating against independent FMM · fixed layout · window 80")
show_and_export(fig, "grating_phase_transport_reference")

# The final approval receipt and production-ladder evidence are bound below once their
# explicit sources and paths are finalized. Derived candidate curves do not imply approval.

# %%
first_calibrated_validation = read_record("results/convergence_prerequisites_v2/validation_vacuum_v1.json")
check("first calibrated validator source", int(digest("campaigns/validate_convergence_calibrated.py")
      != first_calibrated_validation["source_sha256"]), 0)
check("first calibrated validator helper", int(yee_hash != first_calibrated_validation["helper_source_sha256"]), 0)
for path, value in first_calibrated_validation["input_sha256"].items():
    check(f"first calibrated validation input: {path}", int(digest(path) != value), 0)
check("first calibrated validator integrity", int(not all(row["passed"] for row in first_calibrated_validation["checks"])), 0)
print("First calibrated admission decision:", first_calibrated_validation["approved_for_long_campaign"])
print("First calibrated gate inventory:", first_calibrated_validation["gate_summary"])

# %% [markdown]
# ### Diagnose a failed vacuum check before admitting the long campaign
#
# Making the original device-plane criteria pass is insufficient if the independent
# vacuum calibration fails. Its source and absorbing boundaries also need controlled
# checks. The next two recorded cases isolate a narrower source pulse at the original
# PML thickness, then double the PML thickness while retaining the narrower pulse.
# Both keep the failed original calibration available for comparison.
#
# A narrower pulse changes spectral contamination and its duration; a longer post-source
# window tests the remaining transient. A thicker PML changes a different numerical
# parameter. These tests can discriminate explanations, but neither automatically fixes
# a failed transfer criterion. The backward-wave fit is not a substitute for that criterion.
# Meep's PML attenuation setting is itself a separate parameter, and making it arbitrarily
# strong can increase numerical reflection; see the official
# [PML API](https://meep.readthedocs.io/en/master/Python_User_Interface/#pml).
# The comparison below reports measured behavior without attributing it to an untested
# internal mechanism.

# %%
boundary_plan_path = Path("campaigns/convergence_vacuum_boundary_plan.json")
boundary_plan = read_record(boundary_plan_path)
boundary_directory = Path("results/convergence_vacuum_boundary_v1")
boundary_manifest = read_record(boundary_directory/"manifest.json")
check("vacuum boundary diagnostics completed", int(boundary_manifest["status"] != "complete"), 0)
check("vacuum boundary plan object", int(boundary_manifest["plan"] != boundary_plan), 0)
check("vacuum boundary plan digest", int(boundary_manifest["plan_sha256"] != input_hashes[str(boundary_plan_path)]), 0)
check("boundary diagnostics retain vacuum criteria", int(digest(boundary_plan["acceptance"]["path"])
      != boundary_plan["acceptance"]["sha256"]), 0)
for path, value in boundary_plan["source_sha256"].items():
    check(f"boundary diagnostic source: {path}", int(digest(path) != value), 0)
boundary_jobs = {job["tag"]: job for job in boundary_plan["jobs"]}
boundary_vacuum_records, boundary_vacuum_rows = {}, []
for attempt in boundary_manifest["completed"]:
    tag = attempt["tag"]
    check(f"planned boundary diagnostic: {tag}", int(tag not in boundary_jobs), 0)
    if attempt.get("returncode") != 0:
        print("Retained unsuccessful boundary diagnostic:", tag, attempt.get("returncode"))
        continue
    path = boundary_directory/f"{tag}.json"
    record = read_record(path)
    check(f"boundary diagnostic output digest: {tag}", int(input_hashes[str(path)] != attempt["output_sha256"]), 0)
    arguments = boundary_jobs[tag]["arguments"]
    for key, value in record["settings"].items():
        check(f"boundary diagnostic planned setting: {tag}/{key}", value-arguments.get(key, 1. if key == "wavelength" else value), 0)
    check(f"boundary diagnostic windows: {tag}", int(record["recording_windows"] != arguments["windows"]), 0)
    for source, value in record["provenance"]["source_sha256"].items():
        check(f"boundary diagnostic executed source: {tag}/{source}", int(digest(source) != value), 0)
    for link in record["checkpoint_artifacts"]:
        part_path = path.parent/record["partial_directory"]/link["path"]
        part = read_record(part_path)
        check(f"boundary diagnostic checkpoint: {part_path}", int(input_hashes[str(part_path)] != link["sha256"]), 0)
        check(f"boundary diagnostic array descriptor: {part_path}", int(part["artifact"] != link["artifact"]), 0)
        array_path = part_path.parent/link["artifact"]["path"]
        check(f"boundary diagnostic array digest: {array_path}", int(digest(array_path) != link["artifact"]["sha256"]), 0)
    for checkpoint in record["checkpoints"]:
        window = checkpoint["after_sources"]
        z = np.asarray(checkpoint["actual_z"]).reshape(-1)
        fields = decode(checkpoint["coefficients"]).reshape(len(z), len(record["orders"]), 4, 2)
        for prediction in checkpoint["analysis"]["transfer_predictions"]:
            column, order = prediction["input"], prediction["order"]
            order_index = next(i for i, item in enumerate(record["orders"]) if item["mx"] == order["mx"] and item["my"] == order["my"])
            dt = checkpoint["time_records"][column]["dt"]
            kappa = float(yee.vacuum_kz(order["k0"], order["kx"], order["ky"], 1/record["settings"]["resolution"], dt))
            for group, indices in (("all_planes", np.arange(len(z))), ("front_planes", np.flatnonzero(z < 0)),
                                   ("back_planes", np.flatnonzero(z > 0))):
                indices = indices[np.argsort(z[indices])]
                observed = fields[indices, order_index, :, column]
                predicted = observed[0][None, :]*np.exp(1j*kappa*(z[indices]-z[indices[0]]))[:, None]
                error = float(np.max(np.linalg.norm(observed-predicted, axis=1))/np.linalg.norm(observed[0]))
                check(f"boundary diagnostic transfer reconstruction: {tag}/{window}/{column}/{order['mx']}/{group}",
                      error-prediction["groups"][group]["max_discrete_relative_vector_error"])
                boundary_vacuum_rows.append(dict(tag=tag, window=window, input=column, order=order["mx"],
                    group=group, discrete_error=error, resolution=record["settings"]["resolution"]))
    boundary_vacuum_records[tag] = record
check("both planned boundary diagnostics present", int(set(boundary_vacuum_records) != set(boundary_jobs)), 0)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
case_specs = [("vacuum_r40_m2", vacuum_transfer_rows, "Bandwidth 0.2 · PML 1", "o-"),
              ("vacuum_r40_m2_narrow_pml1", boundary_vacuum_rows, "Bandwidth 0.05 · PML 1", "s-"),
              ("vacuum_r40_m2_narrow_pml2", boundary_vacuum_rows, "Bandwidth 0.05 · PML 2", "^--")]
for ax, group, title in zip(axes, ("all_planes", "front_planes", "back_planes"),
                            ("All planes", "Front planes only", "Back planes only")):
    for tag, rows, label, style in case_specs:
        selected = [row for row in rows if row["tag"] == tag and row["group"] == group]
        windows = sorted({row["window"] for row in selected})
        maxima = [max(row["discrete_error"] for row in selected if row["window"] == window) for window in windows]
        ax.semilogy(windows, maxima, style, label=label)
    ax.axhline(vacuum_acceptance["relative_complex_transfer"], color="#333333", linestyle=":", label="Unchanged target")
    ax.set(xlabel=r"Time after pulse ($\lambda_0/c$)", title=title, xticks=[40, 80, 160, 320])
axes[0].set_ylabel("Max relative complex vacuum-transfer error")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9)
fig.suptitle("Separate grazing-order diagnostics · r40 · both ±2 orders and both inputs")
show_and_export(fig, "vacuum_boundary_diagnostics")

# %% [markdown]
# ### Thickness and attenuation are separate absorbing-layer controls
#
# The narrower pulse removes the large late-time change, but the transfer error remains
# above its target. We can ask whether the saved vacuum field contains a small backward
# wave. On each side separately, fit its four tangential components to
#
# $$\mathbf f(z)=\mathbf a_+e^{i\kappa(z-z_*)}
#                  +\mathbf a_-e^{-i\kappa(z-z_*)}.$$
#
# Here $\kappa$ is prescribed by the Yee dispersion relation; it is not a fitted wave
# number. The electric and magnetic backward/forward ratios have opposite signs, as a
# counterpropagating electromagnetic wave requires. Small fit residuals and this sign
# relation support a reflected-wave interpretation. A two-wave fit is a diagnostic:
# it cannot make the failed single-forward-wave transfer criterion pass.
#
# Meep exposes both PML thickness $L$ and the parameter $R_{\rm asymptotic}$. Its
# [upstream PML implementation](https://github.com/NanoComp/meep/blob/master/src/structure.cpp)
# scales the conductivity profile so that its integral is proportional to
# $-\log R_{\rm asymptotic}/4$. Increasing thickness at fixed $R_{\rm asymptotic}$
# therefore keeps this integrated attenuation fixed. A continuum stretching estimate
# for an end-wall round trip at $q_z=k_z/k_0$ is
#
# $$|a_-/a_+|_{\rm estimate}\approx R_{\rm asymptotic}^{q_z/2}.$$
#
# This is an approximate interpretation, not a discrete reflection bound or an admission
# criterion. The saved strength controls test it: they change $R_{\rm asymptotic}$ while
# retaining the narrow pulse and PML thickness. Making attenuation ever stronger is not
# automatically beneficial because discrete PML reflection can increase; the
# [official API documentation](https://meep.readthedocs.io/en/master/Python_User_Interface/#pml)
# warns about this tradeoff. The upstream source was inspected independently; we do not
# claim a rebuilt binary/source identity.

# %%
pml_review_path = Path("results/convergence_vacuum_strength_v1/review.json")
pml_review = read_record(pml_review_path)
check("PML diagnostic source", int(digest("campaigns/convergence_pml_review.py") != pml_review["source_sha256"]), 0)
for path, value in pml_review["input_sha256"].items():
    check(f"PML diagnostic input: {path}", int(digest(path) != value), 0)
check("PML diagnostic saved readbacks", int(not pml_review["all_readback_checks_passed"]), 0)
pml_rows = []
for case in pml_review["cases"]:
    path = Path(case["path"])
    record = read_record(path)
    for source, value in record["provenance"]["source_sha256"].items():
        check(f"PML control executed source: {path.stem}/{source}", int(digest(source) != value), 0)
    for link in record["checkpoint_artifacts"]:
        part_path = path.parent/record["partial_directory"]/link["path"]
        part = read_record(part_path)
        check(f"PML control checkpoint: {part_path}", int(input_hashes[str(part_path)] != link["sha256"]), 0)
        check(f"PML control artifact descriptor: {part_path}", int(part["artifact"] != link["artifact"]), 0)
        array_path = part_path.parent/link["artifact"]["path"]
        check(f"PML control arrays: {array_path}", int(digest(array_path) != link["artifact"]["sha256"]), 0)
    checkpoint = record["checkpoints"][-1]
    check(f"PML control final recording window: {path.stem}", checkpoint["after_sources"]-case["final_window"], 0)
    fields, positions = decode(checkpoint["coefficients"]), np.asarray(checkpoint["actual_z"])
    ratios, residuals, sign_residuals = [], [], []
    for fit in case["prescribed_k_fits"]:
        side = {"front_planes": 0, "back_planes": 1}[fit["group"]]
        j = fit["input"]
        oi = next(i for i, order in enumerate(record["orders"]) if order["mx"] == fit["mx"] and order["my"] == 0)
        order = record["orders"][oi]
        kappa = float(yee.vacuum_kz(order["k0"], order["kx"], order["ky"],
                                  1/record["settings"]["resolution"], checkpoint["time_records"][j]["dt"]))
        check(f"PML fit analytic wave number: {path.stem}/{j}/{fit['mx']}/{side}", kappa-fit["prescribed_kappa"])
        sorting = np.argsort(positions[:, side])
        z = positions[sorting, side]
        observed = fields[sorting, side, oi, :, j]
        basis = np.column_stack((np.exp(1j*kappa*(z-z[0])), np.exp(-1j*kappa*(z-z[0]))))
        coefficients = np.linalg.lstsq(basis, observed, rcond=None)[0]
        residual = float(np.linalg.norm(observed-basis@coefficients)/np.linalg.norm(observed))
        ratio = float(np.linalg.norm(coefficients[1])/np.linalg.norm(coefficients[0]))
        ei, hi = (0, 3) if j == 0 else (1, 2)
        component_ratios = coefficients[1, [ei, hi]]/coefficients[0, [ei, hi]]
        label = f"{path.stem}/{j}/{fit['mx']}/{side}"
        check(f"PML backward-wave ratio: {label}", ratio-fit["backward_to_forward_norm"])
        check(f"PML two-wave fit residual: {label}", residual-fit["relative_fit_residual"])
        check(f"PML electric ratio: {label}", component_ratios[0]-decode(fit["electric_backward_ratio"]))
        check(f"PML magnetic ratio: {label}", component_ratios[1]-decode(fit["magnetic_backward_ratio"]))
        check(f"PML opposite-sign diagnostic: {label}", abs(component_ratios.sum())-fit["opposite_sign_ratio_residual"])
        ratios.append(ratio)
        residuals.append(residual)
        sign_residuals.append(float(abs(component_ratios.sum())))
    strength = record["settings"].get("pml_reflection", 1e-15)
    estimate = strength**(case["qz"]/2)
    check(f"PML continuum estimate: {path.stem}", estimate-case["continuum_round_trip_amplitude_estimate"])
    transfer = max(group["max_discrete_relative_vector_error"]
                   for item in checkpoint["analysis"]["transfer_predictions"] for group in item["groups"].values())
    check(f"PML transfer maximum readback: {path.stem}", transfer-case["maximum_single_wave_transfer_error"])
    pml_rows.append(dict(tag=path.stem, thickness=record["settings"]["pml"], strength=strength,
        final_window=checkpoint["after_sources"], maximum_transfer_error=transfer,
        maximum_backward_forward_ratio=max(ratios), minimum_backward_forward_ratio=min(ratios),
        maximum_fit_residual=max(residuals), maximum_opposite_sign_ratio_residual=max(sign_residuals),
        approximate_continuum_ratio=estimate))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
x = np.arange(len(pml_rows))
labels = [f"PML {row['thickness']:g}\n$R_{{\\rm asym}}=10^{{{int(round(np.log10(row['strength'])))}}}$" for row in pml_rows]
axes[0].semilogy(x, [row["maximum_transfer_error"] for row in pml_rows], "o", markersize=7)
axes[0].axhline(vacuum_acceptance["relative_complex_transfer"], color="#333333", linestyle=":", label="Unchanged transfer target")
axes[0].set(ylabel="Max relative complex transfer error", title="Single-wave measurement criterion")
axes[0].legend(loc="lower left", fontsize=9)
axes[1].semilogy(x, [row["maximum_backward_forward_ratio"] for row in pml_rows], "o", markersize=7,
                 label="Measured two-wave fit: max $\\|a_-\\|/\\|a_+\\|$")
axes[1].semilogy(x, [row["approximate_continuum_ratio"] for row in pml_rows], "x", markersize=8,
                 label="Approximate continuum attenuation")
axes[1].set(ylabel="Backward/forward amplitude ratio", title="Diagnostic; no acceptance threshold")
axes[1].legend(loc="lower left", fontsize=8)
for ax in axes:
    ax.set_xticks(x, labels)
    ax.set_xlim(-.35, len(x)-.65)
fig.suptitle("Separate PML-strength controls · r40 · ±2 orders · bandwidth 0.05 · window 320")
show_and_export(fig, "pml_strength_diagnostics")
display(Markdown("| PML thickness | $R_{\\rm asym}$ | Transfer error | Max backward/forward ratio | Max fit residual |\n"
    "|---:|---:|---:|---:|---:|\n" + "\n".join(
    f"| {row['thickness']:g} | {row['strength']:.0e} | {row['maximum_transfer_error']:.6g} | "
    f"{row['maximum_backward_forward_ratio']:.6g} | {row['maximum_fit_residual']:.3g} |" for row in pml_rows)))

# %% [markdown]
# The strength pilots support the reflected-wave diagnosis, but a successful pilot is
# not full calibration. The declared tests still need both order families, both signs,
# both input directions, all required plane groups, and temporal stability. Revised
# source and boundary settings also need their own device preflight before any longer
# campaign is admitted. Earlier failed receipts and fields remain unchanged.

# %% [markdown]
# ### Repeat the prerequisites at the intended production settings
#
# Changing the source pulse and absorbing layers changes the numerical experiment. The
# previous fields therefore cannot certify the revised production setup. The next
# preflight repeats the vacuum, slab, grating, paired-monitor, and matched-cell checks
# with bandwidth 0.05, PML thickness 2, and $R_{\rm asymptotic}=10^{-30}$. Device recording
# windows are 80 and 160; the independent vacuum calibration also retains window 320.
# The original numerical targets remain unchanged.
#
# Native coordinate and material matching is repeated with this exact layout before the
# fields are run. We bind each field execution's actual grid metadata to that zero-step
# evidence. Method consistency, allocation invariance, and device accuracy are separate
# decisions: passing one does not silently approve the others.

# %%
def load_production_preflight(plan_path="campaigns/convergence_production_preflight_plan_64.json",
                              directory="results/convergence_production_preflight_v2"):
    """Bind the revised thirteen-case experiment without merging its older fields."""
    directory, plan_path = Path(directory), Path(plan_path)
    plan = read_record(plan_path)
    manifest = read_record(directory/"manifest.json")
    criteria = read_record(plan["acceptance"]["path"])
    check("production preflight acceptance digest", int(input_hashes[plan["acceptance"]["path"]]
          != plan["acceptance"]["sha256"]), 0)
    check("production preflight completed", int(manifest["status"] != "complete"), 0)
    check("production preflight exact plan", int(manifest["plan"] != plan), 0)
    check("production preflight plan digest", int(manifest["plan_sha256"] != input_hashes[str(plan_path)]), 0)
    check("production preflight targets are unchanged", int(criteria["targets"] != prerequisite_targets), 0)
    for path, value in plan["source_sha256"].items():
        check(f"production preflight frozen source: {path}", int(digest(path) != value), 0)
    native_path = plan["native_registration"]["path"]
    native = read_record(native_path)
    check("production native receipt digest", int(input_hashes[native_path] != plan["native_registration"]["sha256"]), 0)
    check("production native sampler source", int(digest(criteria["native_sampler_source"]) != native["source_sha256"]), 0)
    check("production native driver source", int(native["driver_sha256"] != plan["source_sha256"][plan["driver"]]), 0)
    check("production native inventory", int(native["status"] != "complete" or len(native["cases"]) != 8
          or len(native["comparisons"]) != 16 or not native["sources_unchanged"]), 0)
    for tag, case in native["cases"].items():
        check(f"production native zero-step scope: {tag}", case["native_grid"]["time_steps"], 0)
        check(f"production native sampler identity: {tag}", int(case["source_sha256"] != native["source_sha256"]), 0)
        for source, value in case["dependency_sha256"].items():
            check(f"production native dependency: {tag}/{source}", int(digest(source) != value), 0)
        artifact = Path(native_path).parent/case["artifact"]["path"]
        check(f"production native raw artifact: {tag}", int(digest(artifact) != case["artifact"]["sha256"]), 0)
        with np.load(artifact, allow_pickle=False) as arrays:
            for name in arrays.files:
                check(f"production native finite array: {tag}/{name}", int(not np.isfinite(arrays[name]).all()), 0)
    native_rows = []
    for row in native["comparisons"]:
        coordinate = max(item["maximum_coordinate_difference"] for item in row["rows"])
        material = max(max(item["maximum_inverse_epsilon_difference_by_column"]) for item in row["rows"])
        check(f"production native comparison readback: {row['resolution']}/{row['family']}/{row['fin_index']}",
              material-row["maximum_material_difference"])
        native_rows.append(dict(resolution=row["resolution"], family=row["family"], fin=row["fin_index"],
                                maximum_coordinate_difference=coordinate, maximum_material_difference=material))
    jobs = {job["tag"]: job for job in plan["jobs"]}
    check("production preflight repeats all original physical cases", int(set(jobs) != set(prerequisite_records)), 0)
    check("production preflight completed inventory", int([row["tag"] for row in manifest["completed"]]
          != [job["tag"] for job in plan["jobs"]]), 0)
    records, partials = {}, {}
    for attempt in manifest["completed"]:
        tag, job = attempt["tag"], jobs[attempt["tag"]]
        check(f"successful production preflight process: {tag}", attempt["returncode"], 0)
        path = directory/f"{tag}.json"
        check(f"production preflight output: {tag}", int(digest(path) != attempt["output_sha256"]), 0)
        record, parts = verify_field_record(path)
        arguments = job["arguments"]
        expected_settings = {name: arguments[name] for name in
            ("resolution", "wavelength", "pml", "pml_reflection", "padding", "courant", "frequency_width")}
        check(f"production preflight settings: {tag}", int(record["settings"] != expected_settings), 0)
        check(f"production preflight physical geometry: {tag}", int(record["device"] != prerequisite_records[tag]["device"]), 0)
        check(f"production preflight recording windows: {tag}", int(record["recording_windows"] != arguments["windows"]
              or record["recording_windows"] != criteria["required_windows"]), 0)
        check(f"production preflight monitor gaps: {tag}", int(record["monitor_gaps"] != arguments["gaps"]), 0)
        check(f"production preflight fixed layout gap: {tag}", record["layout"]["layout_gap"]-arguments["layout_gap"], 0)
        check(f"production preflight input-column count: {tag}", len(record["execution"])-2, 0)
        expected_sources = {str(Path(path).resolve()): value for path, value in plan["source_sha256"].items()}
        check(f"production preflight exact numerical source map: {tag}", int(record["provenance"]["source_sha256"] != expected_sources), 0)
        if arguments["geometry"] in ("aligned", "primitive"):
            # A negative tiny translation at r60 still has a positive primitive
            # center after its half-cell registration offset; use the declared tag.
            family = tag.rsplit("_", 1)[-1]
            kind = "super" if arguments["geometry"] == "aligned" else "primitive"
            evidence = native["cases"][f"r{arguments['resolution']}_{family}_{kind}"]
            check(f"production native physical geometry binding: {tag}", int(record["device"] != evidence["device"]), 0)
            check(f"production native settings binding: {tag}", int(record["settings"] != evidence["settings"]), 0)
            check(f"production native layout binding: {tag}", int(record["layout"] != evidence["layout"]), 0)
            for j, execution in enumerate(record["execution"]):
                for key, value in execution["native_grid"].items():
                    check(f"actual production native grid: {tag}/{j}/{key}", int(value != evidence["native_grid"][key]), 0)
        records[tag], partials[tag] = record, parts
    return plan, manifest, criteria, native, native_rows, records, partials


def load_admission_receipt(path, source_path, *, method_only=False):
    """Keep the recorded decision population separate from notebook diagnostics."""
    record = read_record(path)
    check(f"admission validator source: {path}", int(digest(source_path) != record["source_sha256"]), 0)
    for dependency, value in record["input_sha256"].items():
        check(f"admission input: {path}/{dependency}", int(digest(dependency) != value), 0)
    for name, key in (("checks", "check_summary"), ("numerical_gates", "gate_summary")):
        rows = record[name]
        total, passed = len(rows), sum(bool(row["passed"]) for row in rows)
        counts = {"total": total, "passed": passed, "failed": total-passed}
        check(f"admission {name} inventory: {path}", int(any(value != counts[name]
              for name, value in record[key].items())), 0)
        for row in rows:
            observed = row["value"]
            expected = observed is not None and np.isfinite(observed) and observed <= row["target"]
            check(f"admission criterion readback: {path}/{row['name']}", int(bool(row["passed"]) != bool(expected)), 0)
    evidence_passed = (all(row["passed"] for row in record["checks"]+record["numerical_gates"])
                       and record["error"] is None)
    if method_only:
        check("method-only decision matches its evidence", int(record["method_prerequisites_passed"] != evidence_passed), 0)
        check("method-only decision does not admit production", int(record["approved_for_long_campaign"]), 0)
    else:
        check(f"production admission follows all recorded evidence: {path}",
              int(record["approved_for_long_campaign"] != evidence_passed), 0)
        check(f"production admission does not certify continuum accuracy: {path}",
              int(record["device_continuum_convergence_verified"]), 0)
    return record


def summarize_production_preflight(records):
    """Reconstruct the new settings' diagnostics without borrowing old field values."""
    original = plane_spreads(records, scattering)
    corrected = plane_spreads(records, corrected_scattering)
    temporal, equivalent, monitor_list = [], [], []
    for tag, record in records.items():
        for early, late in zip(record["recording_windows"], record["recording_windows"][1:]):
            difference = max(maximum_complex_difference(corrected_scattering(record, early, gap),
                                                       corrected_scattering(record, late, gap))
                             for gap in record["monitor_gaps"])
            temporal.append(dict(tag=tag, earlier_window=early, later_window=late, maximum_change=difference))
    for resolution in (40, 60):
        for sign in ("minus", "plus"):
            supercell, primitive = records[f"aligned_r{resolution}_{sign}"], records[f"primitive_r{resolution}_{sign}"]
            zero = next(i for i, order in enumerate(supercell["orders"]) if (order["mx"], order["my"]) == (0, 0))
            forbidden = [i for i, order in enumerate(supercell["orders"]) if (order["mx"], order["my"]) != (0, 0)]
            check(f"production primitive has only the zero open order: {resolution}/{sign}",
                  int([(order["mx"], order["my"]) for order in primitive["orders"]] != [(0, 0)]), 0)
            for window in supercell["recording_windows"]:
                for gap in supercell["monitor_gaps"]:
                    large, small = corrected_scattering(supercell, window, gap), corrected_scattering(primitive, window, gap)
                    difference = maximum_complex_difference(tuple(port[zero] for port in large), tuple(port[0] for port in small))
                    gram = sum(matrix.conj().T@matrix for port in large for matrix in port[forbidden])
                    equivalent.append(dict(resolution=resolution, translation_sign=sign, window=window, gap=gap,
                        zero_order_complex_difference=difference, forbidden_order_power_operator_norm=float(np.linalg.norm(gram, 2))))
    single, multiple = records["aligned_r40_single_plus"], records["aligned_r40_plus"]
    for window in single["recording_windows"]:
        difference = maximum_complex_difference(corrected_scattering(single, window, .8), corrected_scattering(multiple, window, .8))
        monitor_list.append(dict(window=window, common_gap=.8, maximum_complex_difference=difference))
    return dict(original_planes=original, corrected_planes=corrected, temporal=temporal,
                primitive_equivalence=equivalent, monitor_list=monitor_list,
                grating_reference=grating_reference_comparisons(corrected_scattering, records))


def plot_production_preflight(summary):
    tags = list(dict.fromkeys(row["tag"] for row in summary["original_planes"]))
    labels = [tag.replace("_r", " · r").replace("_plus", " · + shift").replace("_minus", " · − shift") for tag in tags]
    fig, axes = plt.subplots(1, 2, figsize=(12.7, max(5., .42*len(tags))), sharey=True)
    for offset, key, color, marker, label in (
            (-.10, "original_planes", "#d65d34", "o", "Original continuum exterior phase"),
            (.10, "corrected_planes", "#2369b4", "s", "Independently calibrated Yee phase")):
        maxima = [max(row["maximum_plane_spread"] for row in summary[key] if row["tag"] == tag) for tag in tags]
        axes[0].semilogx(np.maximum(maxima, 1e-16), np.arange(len(tags))+offset, marker, color=color, label=label)
    changes = [max(row["maximum_change"] for row in summary["temporal"] if row["tag"] == tag) for tag in tags]
    axes[1].semilogx(np.maximum(changes, 1e-16), np.arange(len(tags)), "s", color="#2369b4")
    for ax in axes:
        ax.axvline(control_target, color="#333333", linestyle="--")
        ax.set_yticks(np.arange(len(tags)), labels, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Maximum complex R/T change", title="Move monitors within the fixed layout")
    axes[1].set(xlabel="Maximum complex R/T change", title="Extend recording from 80 to 160 · all gaps")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9,
               title="Dashed: unchanged 2 × 10⁻⁴ target. Values below 10⁻¹⁶ appear at the plotting floor.",
               title_fontsize=9)
    fig.suptitle("Production preflight · PML 2 · attenuation 10⁻³⁰ · bandwidth 0.05")
    show_and_export(fig, "production_preflight_controls")

# %%
method_validation = load_admission_receipt("results/convergence_prerequisites_v2/validation_method_v2.json",
                                          "campaigns/validate_convergence_method.py", method_only=True)
method_cases = method_validation["diagnostics"]["independent_vacuum_calibration"]
check("revised vacuum calibration covers both grids and both source orders", int(
    {(case["resolution"], case["source_order"]) for case in method_cases} != {(40, 1), (40, 2), (60, 1), (60, 2)}), 0)
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
method_rows = []
for i, case in enumerate(method_cases):
    raw = read_record(Path("results/convergence_vacuum_v2")/(case["tag"]+".json"))
    final_window = max(raw["recording_windows"])
    groups = {}
    for group in ("all_planes", "front_planes", "back_planes"):
        error = max(row["relative_complex_error"] for row in case["transfer_measurements"]
                    if row["window"] == final_window and row["group"] == group)
        stored = max(row["groups"][group]["max_discrete_relative_vector_error"]
                     for row in raw["checkpoints"][-1]["analysis"]["transfer_predictions"])
        check(f"final revised vacuum transfer readback: {case['tag']}/{group}", error-stored)
        groups[group] = error
    temporal = max(row["value"] for row in method_validation["numerical_gates"]
                   if row["name"].startswith("vacuum final window/"+case["tag"]+"/"))
    method_rows.append(dict(tag=case["tag"], resolution=case["resolution"], source_order=case["source_order"],
                            final_window=final_window, transfer_groups=groups, final_window_change=temporal))
for group, marker, label in (("all_planes", "o", "All planes"), ("front_planes", "s", "Front only"),
                             ("back_planes", "^", "Back only")):
    axes[0].semilogy(range(len(method_rows)), [row["transfer_groups"][group] for row in method_rows], marker, label=label)
axes[1].semilogy(range(len(method_rows)), [row["final_window_change"] for row in method_rows], "o", color="#2369b4")
labels = [f"r{row['resolution']} · ±{row['source_order']}" for row in method_rows]
for ax in axes:
    ax.axhline(vacuum_acceptance["relative_complex_transfer"], color="#333333", linestyle="--")
    ax.set_xticks(range(len(labels)), labels)
axes[0].set(ylabel="Max relative complex transfer error", title="Final window 320 · both inputs and order signs")
axes[0].legend(fontsize=9)
axes[1].set(ylabel="Max relative complex field change", title="Window 160 → 320 · both inputs and order signs")
fig.suptitle("Full revised vacuum calibration · PML 2 · attenuation 10⁻³⁰ · bandwidth 0.05")
show_and_export(fig, "revised_vacuum_calibration")
print("Measurement-method criteria:", method_validation["gate_summary"])
print("Measurement method passed:", method_validation["method_prerequisites_passed"])
print("Production admission from this method-only receipt:", method_validation["approved_for_long_campaign"])

# %% [markdown]
# The full revised vacuum calibration passes its declared tests, and the unchanged
# historical device fields pass their measurement criteria after the analytic exterior
# phase correction. That establishes the method at the tested grids and channels. The
# method-only receipt deliberately keeps production admission false: the separate
# thirteen-case preflight below verifies the new production source and boundary
# settings. Its 64-rank execution uses the authorized workstation capacity;
# those field runs are not isolated MPI scaling measurements.

# %% [markdown]
# ## 6. Follow the amplitude, phase, and optical observables through refinement
#
# A resolution ladder should answer more than whether a curve looks smooth. We compare
# the largest complex matrix-entry change over both ports and every open order, and
# separately compare qualified circular-input/output-helicity phases. A phase pass cannot
# rescue an amplitude failure in a weak order excluded by the phase threshold.
#
# For the aligned control, we also compare against the primitive-fin FMM reference and
# retain its measured truncation-family variations. Those variations are evidence about
# the reference calculation, not certified error bars. A successful homogeneous slab
# calibration tests a simpler longitudinal problem and cannot supply a patterned-fin
# error budget.
#
# The optical observables are the intended first-order power, its selected-helicity
# fraction, undeflected power, reflected power, and total power balance. Plotting them
# against resolution shows which conclusions remain stable even when a stringent matrix
# gate fails. The magnitude of a lossless power defect is reported separately from
# amplitude convergence and native-flux versus modal-power agreement.
#
# Historical points keep their original source, settings, and measurement definition.
# New and old points are joined into one refinement family only when those definitions
# match. Otherwise separate curves or symbols make the changed experiment visible.
#
# The production recipe separates the route toward a finer grid from its terminal
# acceptance criteria. For each forward and reverse ramp, both changes 100 → 120 and
# 120 → 160 must pass. For each aligned primitive-cell registration, both changes
# 160 → 200 and 200 → 240 must pass, together with the final cross-registration check.
# Earlier failures remain visible. One favorable final pair is insufficient.
#
# At selected resolutions we compare the primitive cell with an aligned four-fin
# supercell. The primitive cell has only the zero propagating order; the supercell has
# five. We compare their zero-order matrices and independently measure the supercell's
# forbidden-order power. For a coherent incident polarization, the largest possible
# forbidden power is the largest eigenvalue of
#
# $$\sum_{m\ne0}\left(R_m^\dagger R_m+T_m^\dagger T_m\right).$$
#
# This quantity tests every input polarization, including superpositions of the two
# simulated linear inputs. A native material match supports the equivalence of the
# discrete geometries; the field comparison checks the resulting scattering.
#
# A uniform device displacement $\Delta\mathbf r$ adds the known Fourier phase
# $e^{-i\mathbf G_m\cdot\Delta\mathbf r}$ under the unchanged normal-incidence source.
# We remove that phase with $e^{+i\mathbf G_m\cdot\Delta\mathbf r}$ on both ports before
# comparing registrations. This operation uses the declared physical translation and
# fits no phase to the computed device response.
#
# All required cases must also finish with passing plane and recording-window checks.
# A small difference between two inaccurate or unsettled measurements cannot satisfy
# the terminal acceptance rule. Even after these checks pass, an independent aligned-fin
# accuracy comparison remains separate: a converged FMM truncation study alone does not
# establish agreement between FMM and FDTD.

# %% [markdown]
# ## 7. What the longer calculations cost
#
# Computational cost is measured from the stored execution records. We distinguish
# solver elapsed time, outer-dispatcher wall time, and any recorded scheduling delays.
# Times collected under different process counts or shared-host contention are labeled
# accordingly; they are not interchangeable benchmarks. Sum-of-rank peak RSS is an upper
# bound on simultaneously resident memory, not a direct measurement of it.
#
# The allocation benchmark deliberately uses a shorter broadband pulse and recording
# windows than the production study: bandwidth 0.5 with windows 10 and 20, versus
# bandwidth 0.05 with production windows 80 and 160. All four benchmark allocations use
# the same resolution-80 geometry, PML thickness 2, attenuation setting $10^{-30}$,
# capture settings, and time windows. This bounds the cost of comparing MPI throughput
# and partition invariance. Its fields are not spatial-convergence or steady-state
# device evidence and are never inserted into the production resolution ladder.
#
# At fixed physical duration and a three-dimensional uniform grid, the approximate number
# of cells grows as resolution cubed and the number of time steps as resolution. That
# gives a useful planning estimate of work proportional to resolution to the fourth
# power, before communication, material overhead, or changing recording duration. Actual
# measured timings remain the source of reported runtime and resource conclusions.
#
# The measured preflight costs make a several-day campaign, possibly a week or longer,
# plausible. This is a planning concern, not a completion forecast. In particular, the
# observed r40-to-r60 runtime cliff already disagrees with a single fourth-power cost
# model. Cache or memory effects are hypotheses; hardware counters were not profiled.
# The receipt below preserves the exact timing observation and its assumptions.
#
# The planned production ceiling is 48 hours per case. This is a technical timeout,
# not an expected case duration or a guarantee that the full campaign will finish.
# Memory limits and all scientific stop criteria remain unchanged. One short r80 timing
# at each MPI allocation can choose an initial allocation, but cannot establish a
# universally optimal process count or predict the complete finer-grid campaign.
#
# The plots will retain every completed planned resolution, including failed criteria.
# They will distinguish incomplete or unsuccessful attempts from physical zero values.
# Neither available hardware nor a desired smooth curve justifies weakening a numerical
# target after inspecting the results.

# %%
resource_planning = read_record("results/convergence_resource_planning.json")
planning_snapshot = resource_planning["observed_manifest"]
check("resource planning preserves exact observed manifest bytes", int(hashlib.sha256(
      planning_snapshot["snapshot_utf8"].encode("utf-8")).hexdigest() != planning_snapshot["sha256"]), 0)
planning_manifest = json.loads(planning_snapshot["snapshot_utf8"])
planning_attempts = {row["tag"]: row for row in planning_manifest["completed"]}
planning_jobs = {row["tag"]: row for row in planning_manifest["plan"]["jobs"]}
planning_directory = Path(planning_snapshot["path"]).parent
check("resource planning fixed preflight recipe", int(digest("campaigns/convergence_production_preflight_plan_64.json")
      != planning_manifest["plan_sha256"]), 0)
planning_rows = []
for tag, attempt in resource_planning["completed_inputs"].items():
    check(f"resource planning observed attempt: {tag}", int(attempt != planning_attempts[tag]), 0)
    check(f"resource planning successful measured case: {tag}", attempt["returncode"], 0)
    check(f"resource planning measured output digest: {tag}", int(digest(planning_directory/(tag+".json"))
          != attempt["output_sha256"]), 0)
    job = planning_jobs[tag]
    check(f"resource planning actual allocation: {tag}", len(attempt["cpus"])-job["ranks"], 0)
    check(f"resource planning finite positive wall time: {tag}",
          int(not np.isfinite(attempt["wall_seconds"]) or attempt["wall_seconds"] <= 0), 0)
    planning_rows.append(dict(tag=tag, resolution=job["arguments"]["resolution"], ranks=job["ranks"],
                              wall_seconds=attempt["wall_seconds"]))
planning_times = {row["tag"]: row["wall_seconds"] for row in planning_rows}
planning_scenarios = dict(
    supercell_r160_from_r40=planning_times["grating_r40"]*(160/40)**4,
    supercell_r160_from_r60=planning_times["grating_r60"]*(160/60)**4,
    primitive_r240_from_supercell_r60=planning_times["grating_r60"]*(240/60)**4/4)
check("resource planning scenario inventory", int(set(planning_scenarios)
      != set(resource_planning["hypothetical_64_rank_seconds"])), 0)
for name, value in planning_scenarios.items():
    check(f"resource planning fourth-power arithmetic: {name}",
          value-resource_planning["hypothetical_64_rank_seconds"][name], 1e-8)
check("resource planning per-case timeout", resource_planning["planned_case_timeout_seconds"]-48*3600, 0)
timing_table = ["| Measured preflight case | Grid | MPI ranks | Dispatcher wall time (min) |",
                "|---|---:|---:|---:|"]
for row in planning_rows:
    timing_table.append(f"| {row['tag']} | {row['resolution']} | {row['ranks']} | {row['wall_seconds']/60:.3f} |")
display(Markdown("\n".join(timing_table)))
scenario_labels = {
    "supercell_r160_from_r40": "Supercell r160, using the r40 grating cost",
    "supercell_r160_from_r60": "Supercell r160, using the r60 grating cost",
    "primitive_r240_from_supercell_r60": "Primitive r240, using one-quarter of the r60 grating area"}
scenario_table = ["| Hypothetical fixed-64-rank scaling scenario | Computed hours |",
                  "|---|---:|"]
for name, value in resource_planning["hypothetical_64_rank_seconds"].items():
    scenario_table.append(f"| {scenario_labels[name]} | {value/3600:.2f} |")
display(Markdown("\n".join(scenario_table)))
display(Markdown("**These scenarios are not ETAs or upper/lower runtime bounds.** They neglect initialization, "
    "capture, communication, changing memory behavior, and geometry-dependent work. The measured costs already "
    "disagree with one common fourth-power coefficient. The 48-hour ceiling preserves time for measurement; "
    "it does not relax memory admission or scientific checks."))

# %%
def load_scaling_evidence(plan_path, manifest_path, review_path,
                          reviewer_path="campaigns/review_convergence_scaling.py"):
    """Read an explicit benchmark only after its scientific comparison exists."""
    plan, manifest, review = read_record(plan_path), read_record(manifest_path), read_record(review_path)
    check("scaling campaign completed", int(manifest["status"] != "complete"), 0)
    check("scaling execution plan", int(manifest["plan"] != plan), 0)
    check("scaling plan digest", int(manifest["plan_sha256"] != input_hashes[str(Path(plan_path))]), 0)
    check("scaling reviewer binds manifest", int(review["manifest_sha256"] != input_hashes[str(Path(manifest_path))]), 0)
    check("scaling reviewer source", int(digest(reviewer_path) != review["reviewer_sha256"]), 0)
    check("scaling declared thresholds", int(review["acceptance"] != plan["scaling_acceptance"]), 0)
    check("scaling allocation inventory", int([job["ranks"] for job in plan["jobs"]] != [16, 32, 64, 128]), 0)
    check("scaling attempt inventory", int([row["tag"] for row in manifest["completed"]] !=
          [job["tag"] for job in plan["jobs"]]), 0)
    for path, value in review["input_sha256"].items():
        check(f"scaling review input: {path}", int(digest(path) != value), 0)
    scaling_spec = importlib.util.spec_from_file_location("notebook06_scaling_review", reviewer_path)
    scaling = importlib.util.module_from_spec(scaling_spec)
    sys.modules[scaling_spec.name] = scaling
    scaling_spec.loader.exec_module(scaling)
    directory = Path(manifest_path).parent
    records, summaries = [], []
    for job, attempt in zip(plan["jobs"], manifest["completed"]):
        check(f"completed scaling process: {job['tag']}", attempt["returncode"], 0)
        path = directory/f"{job['tag']}.json"
        check(f"scaling output digest: {job['tag']}", int(digest(path) != attempt["output_sha256"]), 0)
        record, parts = verify_field_record(path)
        scaling.verify_job_record(record, job, plan, Path.cwd())
        expected_affinity = [[cpu] for cpu in plan["cpus"][:job["ranks"]]]
        check(f"actual scaling affinity: {job['tag']}", int([row["cpu_affinity"] for row in record["mpi_ranks"]] != expected_affinity), 0)
        records.append(record)
        comparison = next(row for row in review["comparisons"] if row["tag"] == job["tag"])
        actual = dict(**scaling.compare_records(records[0], record),
                      **scaling.compare_artifacts(directory, records[0], record))
        for key, value in actual.items():
            check(f"scaling comparison reconstruction: {job['tag']}/{key}", value-comparison[key])
        for metric, target in plan["scaling_acceptance"].items():
            gate(f"Scaling partition r{job['ranks']}: {metric}", actual[metric], target, "scaling_partition")
        check(f"scaling wall-time identity: {job['tag']}", comparison["wall_seconds"]-attempt["wall_seconds"], 0)
        summaries.append(dict(tag=job["tag"], ranks=job["ranks"],
            wall_seconds=attempt["wall_seconds"], driver_elapsed_seconds=record["elapsed_seconds"],
            sampled_service_memory_bytes=attempt["sampled_peak_service_memory_bytes"],
            sum_rank_peak_rss_upper_bound_bytes=record["sum_rank_peak_rss_upper_bound_bytes"],
            partition_passed=comparison["partition_passed"], actual_affinity=expected_affinity))
    admitted = all(row["partition_passed"] for row in summaries)
    check("scaling approval reconstruction", int(admitted != review["approved_for_production_allocation"]), 0)
    if admitted:
        fastest = min(summaries, key=lambda row: row["wall_seconds"])["ranks"]
        check("scaling recommendation is the measured fastest passing case", fastest-review["recommended_ranks"], 0)
    else:
        check("failed scaling comparison has no allocation recommendation", int(review["recommended_ranks"] is not None), 0)
    return plan, manifest, review, summaries


def plot_scaling_evidence(summaries):
    ranks = np.array([row["ranks"] for row in summaries])
    wall = np.array([row["wall_seconds"] for row in summaries])
    engine = np.array([row["driver_elapsed_seconds"] for row in summaries])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    axes[0].plot(ranks, wall, "o-", label="Dispatcher wall time")
    axes[0].plot(ranks, engine, "s--", label="Driver elapsed time")
    axes[0].set(ylabel="Measured time (s)", title="Short throughput benchmark · identical inputs")
    axes[0].legend(fontsize=8)
    axes[1].plot(ranks, wall[0]/wall, "o-", label="Measured speedup")
    axes[1].plot(ranks, ranks/ranks[0], ":", color="#888888", label="Ideal proportional speedup")
    axes[1].set(ylabel="Speedup relative to 16 ranks", title="One sample per allocation")
    axes[1].legend(fontsize=8)
    axes[2].plot(ranks, [row["sampled_service_memory_bytes"]/1024**3 for row in summaries], "o-",
                 label="Sampled service memory")
    axes[2].plot(ranks, [row["sum_rank_peak_rss_upper_bound_bytes"]/1024**3 for row in summaries], "s--",
                 label="Sum of rank RSS peaks (upper bound)")
    axes[2].set(ylabel="Memory (GiB)", title="Two different memory measurements")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ranks, ranks)
        ax.set_xlabel("MPI ranks")
    fig.supxlabel("Bandwidth 0.5 · windows 10/20 · partition comparison, not device convergence; finer-grid scaling may differ.", fontsize=9)
    show_and_export(fig, "mpi_scaling")

# %% [markdown]
# ## 8. Read the production campaign as a dated observation
#
# A running calculation is not a completed measurement. The analysis keeps complete
# reference/input checkpoint triples, so useful fields survive an interrupted later
# step. Such values remain provisional until the case has a final output, a successful
# process record, and its measurement review. Missing values stay unavailable; they
# are never plotted at zero. A completed case whose plane or time checks fail remains
# visible with a separate failure marker.
#
# Each analysis artifact preserves the exact JSON text of the plan and manifest it read.
# This matters when the live manifest subsequently grows. The reader below verifies that
# saved observation and its unchanged field artifacts, rather than rewriting history to
# match the latest filesystem state. It reconstructs the scattering, optical powers,
# comparison criteria, and terminal decision from those same recorded inputs. The source
# that generates the analysis is bound by its digest; no simulation is launched.

# %%
production_input_snapshots = {}


def load_production_analysis(path, recipe_path, manifest_path):
    """Replay an observed analysis state without reading later live-manifest changes."""
    path = Path(path)
    report = read_record(path)
    source = Path("campaigns/analyze_convergence_campaign.py")
    check("production analysis source digest", int(digest(source) != report["source_sha256"]), 0)
    specification = importlib.util.spec_from_file_location("notebook06_production_analysis", source)
    analyzer = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = analyzer
    specification.loader.exec_module(analyzer)
    observed_hashes, snapshots = report["input_sha256"], report["input_snapshots"]

    def key_for(filename):
        resolved = Path(filename).resolve()
        return str(resolved.relative_to(Path.cwd())) if resolved.is_relative_to(Path.cwd()) else str(resolved)

    for filename, expected in observed_hashes.items():
        if filename in snapshots:
            saved = snapshots[filename]
            actual = hashlib.sha256(saved["json_text"].encode("utf-8")).hexdigest()
            check(f"production preserved JSON bytes: {filename}", int(actual != expected
                  or saved["sha256"] != expected or saved["original_path"] != filename), 0)
            json.loads(saved["json_text"])
            production_input_snapshots[filename] = saved
        else:
            check(f"production immutable input: {filename}", int(digest(filename) != expected), 0)
    check("production snapshots are declared inputs", int(not set(snapshots) <= set(observed_hashes)), 0)

    class RecordedInputs(analyzer.Inputs):
        """Expose only bytes that belonged to the saved observation."""

        def read(self, filename, expected=None, *, snapshot=False):
            key = self.key(self.path(filename))
            analyzer.require(key in observed_hashes, "Input was not present in this analysis snapshot: "+key)
            actual = observed_hashes[key]
            analyzer.require(expected is None or actual == expected, "Snapshot binding differs: "+key)
            data = snapshots[key]["json_text"] if key in snapshots else self.path(filename).read_text(encoding="utf-8")
            analyzer.require(hashlib.sha256(data.encode("utf-8")).hexdigest() == actual, "Input changed during replay: "+key)
            self.hashes[key] = actual
            return json.loads(data)

        def bind(self, filename, expected):
            key = self.key(self.path(filename))
            analyzer.require(key in observed_hashes and observed_hashes[key] == expected,
                             "Artifact was not bound by this analysis snapshot: "+key)
            analyzer.require(analyzer.sha256(self.path(filename)) == expected, "Artifact changed during replay: "+key)
            self.hashes[key] = expected
            return self.path(filename)

    inputs = RecordedInputs(Path.cwd())
    recipe_key, manifest_key = key_for(recipe_path), key_for(manifest_path)
    check("production plan and manifest have preserved bytes", int(not {recipe_key, manifest_key} <= set(snapshots)), 0)
    plan, manifest = inputs.read(recipe_path), inputs.read(manifest_path)
    check("production observed manifest binds its recipe", int(manifest["plan"] != plan
          or manifest["plan_sha256"] != observed_hashes[recipe_key]), 0)
    check("production analysis schema inventory", int(analyzer.validate_analysis_schema(plan)
          != report["declared_analysis_inventory"]), 0)
    check("production analysis targets", int(plan["analysis"]["targets"] != report["targets"]), 0)
    check("production observed manifest status", int(manifest["status"] != report["manifest_status"]), 0)
    check("production retains the original fifteen failures", int(report["historical_failed_gates"] != historical_failures), 0)
    diffraction_reader = analyzer.bound_module(plan["analysis"]["diffraction_helper"], inputs, "notebook06_bound_diffraction")
    yee_reader = analyzer.bound_module(plan["analysis"]["yee_helper"], inputs, "notebook06_bound_yee")
    reviewer = analyzer.bound_module(plan["case_review"]["module"], inputs, "notebook06_bound_case_review")
    directory = Path(manifest_path).parent
    public_states = {row["tag"]: row for row in report["jobs"]}
    check("production reported job coverage", int(set(public_states) != {row["tag"] for row in plan["jobs"]}), 0)
    states = {}
    for job in plan["jobs"]:
        tag, public = job["tag"], public_states[job["tag"]]
        check(f"production analysis metadata: {tag}", int(public["analysis"] != job["analysis"]
              or public["planned_windows"] != job["arguments"]["windows"]), 0)
        final_path = directory/(tag+".json")
        final = inputs.read(final_path) if key_for(final_path) in observed_hashes else None
        if final is not None:
            analyzer.verify_metadata(final, job, plan, inputs)
        part_directory = directory/(final["partial_directory"] if final else tag+".parts")
        part_paths = [filename for filename in observed_hashes
                      if Path(filename).suffix == ".json" and Path(filename).parent.resolve() == part_directory.resolve()]
        parts = {}
        for filename in sorted(part_paths):
            part = inputs.read(filename)
            analyzer.verify_partial(Path(filename), part, job, plan, inputs, diffraction_reader)
            identity = (part["kind"], part["input"], part["after_sources"])
            check(f"production partial identity is unique: {tag}/{identity}", int(identity in parts), 0)
            parts[identity] = part
        windows = [window for window in job["arguments"]["windows"]
                   if all((kind, column, window) in parts for kind, column in
                          (("reference", None), ("input", 0), ("input", 1)))]
        check(f"production recorded checkpoint coverage: {tag}", int(windows != public["available_windows"]
              or len(parts) != public["partial_count"]), 0)
        checkpoints = [analyzer.assemble_window(parts, window, diffraction_reader) for window in windows]
        reference = final or next(iter(parts.values()), None)
        record = None if reference is None else {name: reference[name]
            for name in ("device", "settings", "monitor_gaps", "layout", "orders")}
        if record is not None:
            record["checkpoints"] = checkpoints
        if final is not None:
            check(f"production final checkpoint count: {tag}", len(final["checkpoints"])-len(checkpoints), 0)
            for saved, rebuilt in zip(final["checkpoints"], checkpoints):
                check(f"production final recording times: {tag}/{saved['after_sources']}",
                      int(saved["after_sources"] != rebuilt["after_sources"] or saved["time_records"] != rebuilt["time_records"]), 0)
                check(f"production final monitor inventory: {tag}/{saved['after_sources']}",
                      int([row["gap"] for row in saved["planes"]] != [row["gap"] for row in rebuilt["planes"]]), 0)
                for old_plane, new_plane in zip(saved["planes"], rebuilt["planes"]):
                    for name, value in new_plane.items():
                        check(f"production final measurement reconstruction: {tag}/{saved['after_sources']}/{new_plane['gap']}/{name}",
                              np.asarray(old_plane[name])-np.asarray(value))
        review_path = directory/(tag+"_measurement_review.json")
        review = inputs.read(review_path) if key_for(review_path) in observed_hashes else None
        check(f"production retained case review: {tag}", int(review != public["measurement_review"]), 0)
        if review is not None:
            analyzer.require(final is not None, "A case review has no observed final output")
            actual = reviewer.review_record(final, job, plan)
            for name in ("approved_for_continued_campaign", "native_registration", "gates", "analysis_sha256",
                         "maximum_plane_change", "final_window_change"):
                check(f"production case review reconstruction: {tag}/{name}", int(actual[name] != review[name]), 0)
        attempts = [row for row in manifest["completed"] if row["tag"] == tag]
        check(f"production attempt uniqueness: {tag}", int(len(attempts) > 1), 0)
        attempt = attempts[0] if attempts else None
        complete = bool(final is not None and review is not None and attempt is not None
                        and attempt.get("returncode") == 0)
        check(f"production observed completion: {tag}", int(public["finalized"] != complete), 0)
        states[tag] = dict(public, record=record)

    comparisons = [analyzer.comparison_rows(row, states, yee_reader, report["targets"], inputs)
                   for row in plan["analysis"]["comparisons"]]
    check("production comparison reconstruction", int(comparisons != report["comparisons"]), 0)
    for control in report["measurement_controls"]:
        state = states[control["tag"]]
        if control["kind"] == "time":
            value = analyzer.temporal_change(state, control["earlier_window"], control["later_window"], yee_reader)
        else:
            matrices = [] if state["record"] is None or control["window"] not in state["available_windows"] else [
                analyzer.selected_scattering(state, yee_reader, window=control["window"], gap=gap)
                for gap in state["record"]["monitor_gaps"]]
            value = None if len(matrices) < 2 else max(float(np.max(abs(a-b)))
                for i, left in enumerate(matrices) for right in matrices[i+1:] for a, b in zip(left, right))
        check(f"production measurement change reconstruction: {control['tag']}/{control['kind']}/{control.get('window')}",
              int(value != control["value"]), 0)
        rebuilt = analyzer.criterion(control["name"], value, control["target"], finalized=state["finalized"])
        check(f"production measurement state reconstruction: {control['tag']}/{control['kind']}/{control.get('window')}",
              int(any(rebuilt[name] != control[name] for name in ("value", "status", "passed"))), 0)
    for observable in report["observables"]:
        state = states[observable["tag"]]
        matrices = analyzer.selected_scattering(state, yee_reader)
        actual = analyzer.power_observables(matrices, state["record"]["orders"], state["analysis"]["desired_order_sign"])
        check(f"production coherent optical-power reconstruction: {observable['tag']}", int(actual != observable["inputs"]), 0)
        check(f"production forbidden-power reconstruction: {observable['tag']}",
              analyzer.forbidden_power(matrices, state["record"]["orders"])-observable["forbidden_order_power"])
    diagnostic = analyzer.historical_reference_diagnostics(plan["analysis"]["historical_aligned_reference"],
                  states, yee_reader, report["targets"], inputs)
    check("production historical FMM diagnostic reconstruction", int(diagnostic != report["historical_aligned_reference"]), 0)
    terminal = analyzer.terminal_assessment(states, comparisons, report["measurement_controls"])
    for saved, rebuilt in (("terminal_gate_summary", "gate_summary"), ("terminal_required_cases", "required_cases"),
                           ("terminal_refinement_checks_passed", "terminal_refinement_checks_passed")):
        check(f"production terminal decision reconstruction: {saved}", int(report[saved] != terminal[rebuilt]), 0)
    available, workflow_complete = analyzer.workflow_completion(manifest, states)
    check("production workflow completion reconstruction", int(report["planned_measurements_available"] != available
          or report["campaign_complete"] != workflow_complete), 0)
    check("production independent-reference accuracy remains unresolved", int(report["final_accuracy_requirements_passed"]
          or bool(report["reference_accuracy_reviews"])), 0)
    rows = [criterion for row in comparisons for criterion in row["gates"]]+report["measurement_controls"]
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("passed", "failed", "provisional", "unfinished")}
    check("production criterion-state counts", int(counts != report["gate_summary"]), 0)
    for figure in report["figures"]:
        destination = path.parent/figure["path"]
        check(f"production figure artifact: {figure['path']}", int(digest(destination) != figure["sha256"]), 0)
    return report, plan, manifest, states


def display_production_figures(report, analysis_path, stems):
    """Embed verified scientific exports, retaining their standalone file paths."""
    directory = Path(analysis_path).parent
    inventory = {Path(row["path"]).name: row for row in report["figures"]}
    for stem in stems:
        filename = stem+".png"
        check(f"production requested figure exists: {filename}", int(filename not in inventory), 0)
        path = directory/filename
        display(Image(filename=str(path)))
        figure_files.append(str(path))


def display_production_snapshot(report, analysis_path):
    """Show actual launch-stage values without embedding empty refinement charts."""
    counts = Counter(row["state"] for row in report["jobs"])
    display(Markdown(f"**Observed at {report['created_utc']}** · stored dispatcher state: "
        f"`{report['manifest_status']}`. This is a dated observation, not a live progress display."))
    state_labels = dict(complete="Complete, measurement review passed",
        complete_failed_measurement="Complete, measurement review failed",
        partial="Partial checkpoints; provisional", failed_attempt="Failed attempt; evidence retained",
        awaiting="Awaiting a recorded measurement")
    lines = ["| Case state | Number of planned cases |", "|---|---:|"]
    for name in state_labels:
        if counts[name]:
            lines.append(f"| {state_labels[name]} | {counts[name]} |")
    display(Markdown("\n".join(lines)))
    lines = ["| Required terminal criterion state | Count |", "|---|---:|"]
    for name, value in report["terminal_gate_summary"].items():
        lines.append(f"| {name.capitalize()} | {value} |")
    display(Markdown("\n".join(lines)))
    if report["observables"]:
        lines = ["| Available case | Input | Measurement status | Desired-order power | Opposite-helicity desired power | Undeflected power | Reflected power |",
                 "|---|:---:|---|---:|---:|---:|---:|"]
        for row in report["observables"]:
            status = "measurement failed" if row["measurement_status"] == "failed" else "finalized" if row["finalized"] else "provisional"
            for state in row["inputs"]:
                values = ["—" if state[name] is None else f"{100*state[name]:.5f}%" for name in
                          ("desired_order_power", "desired_opposite_helicity_power", "zero_order_transmitted_power", "reflected_power")]
                lines.append(f"| {row['tag']} | C{'+' if state['sigma'] == 1 else '−'} | {status} | "+" | ".join(values)+" |")
        display(Markdown("\n".join(lines)))
        display(Markdown("These powers use the selected saved window and gap. A provisional or failed-measurement row "
            "is an observation retained for diagnosis, not an accepted device prediction."))
    else:
        display(Markdown("No complete selected-window reference/input triple was available at this snapshot. "
            "The notebook therefore reports no new production optical-power values."))
    available_controls = [row for row in report["measurement_controls"] if row["value"] is not None]
    if available_controls:
        lines = ["| Available case | Measurement check | Largest complex change | Criterion state |",
                 "|---|---|---:|---|"]
        for row in available_controls:
            label = (f"Planes, window {row['window']:g}" if row["kind"] == "planes" else
                     f"Window {row['earlier_window']:g} → {row['later_window']:g}, all gaps")
            lines.append(f"| {row['tag']} | {label} | {row['value']:.6g} | {row['status']} |")
        display(Markdown("\n".join(lines)))
    if report["terminal_refinement_checks_passed"]:
        message = "The required refinement and measurement checks pass in this observation. Independent aligned-fin reference accuracy remains unresolved."
    else:
        message = "The required terminal refinement evidence is not complete and passing in this observation. No new continuum-accuracy claim follows."
    display(Markdown(message+" The original fifteen failures remain part of the earlier evidence."))
    display(Markdown(f"The [complete stored production analysis]({Path(analysis_path).as_posix()}) retains every planned "
        "comparison and links its standalone figures. Empty or mostly pending production plots are not embedded in this launch notebook."))


def write_notebook_analysis(*, production_admission, production_continuum_validation, preflight_diagnostics,
                            scaling_review=None, scaling_summaries=None,
                            production_report=None, production_report_path=None):
    """Save distinct historical, admission, and device-accuracy decision populations."""
    def decision(record):
        return {name: record[name] for name in ("status", "error", "check_summary", "gate_summary",
            "method_prerequisites_passed", "approved_for_long_campaign", "device_continuum_convergence_verified")
            if name in record}

    failure_counts = Counter(row["category"] for row in gates if not row["passed"])
    production = None if production_report is None else {name: production_report[name] for name in (
        "created_utc", "manifest_status", "campaign_complete", "planned_measurements_available",
        "declared_analysis_inventory", "targets", "jobs", "comparisons", "observables", "measurement_controls",
        "gate_summary", "terminal_gate_summary", "terminal_required_cases", "terminal_refinement_checks_passed",
        "final_accuracy_requirements_passed", "unresolved_final_accuracy", "historical_aligned_reference", "limitations")}
    if production is not None:
        production.update(analysis_artifact=str(production_report_path),
                          analysis_artifact_sha256=input_hashes[str(Path(production_report_path))])
    summary = dict(
        title="Diffraction convergence: measurement prerequisites and a dated production observation",
        created_utc=datetime.now(timezone.utc).isoformat(),
        analysis_runs_fdtd=False,
        source_sha256=hashlib.sha256(Path("_build/nb06.py").read_bytes()).hexdigest(),
        environment=dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__),
        conventions=dict(time="exp(-i omega t)", input_basis="laboratory x,y at normal incidence",
            output_basis="flux-normalized outgoing right-handed p,s", helicity_order=[1, -1],
            face_phase="Original continuum extraction retained; separately validated analytic exterior Yee phase",
            translation_removal="exp(+i G dot declared uniform displacement), both ports, no fitted device phase",
            amplitude_metric="Maximum absolute complex entry over every open channel and both ports",
            phase_metric="Maximum circular-input/output-helicity phase change with both powers at least 0.001"),
        input_file_sha256=input_hashes,
        preserved_analysis_input_snapshots=production_input_snapshots,
        historical_main_campaign_failed_gates=historical_failures,
        historical_main_failure_groups=dict(Counter(row["category"] for row in historical_failures)),
        original_continuum_plane_diagnostics=raw_plane_rows,
        original_native_registration=native_summary,
        original_primitive_supercell_comparisons=primitive_rows,
        original_monitor_list_comparisons=monitor_list_rows,
        original_slab_reduction=slab_reduction_rows,
        original_slab_reference=slab_rows,
        original_grating_reference=original_grating_rows,
        independent_initial_vacuum_transfer=vacuum_transfer_rows,
        independent_initial_vacuum_time=vacuum_temporal_rows,
        pulse_and_pml_thickness_diagnostics=boundary_vacuum_rows,
        pml_strength_diagnostics=pml_rows,
        revised_vacuum_method_diagnostics=method_rows,
        prerequisite_decisions=dict(original_continuum=decision(original_validation),
            first_calibrated_attempt=decision(first_calibrated_validation),
            revised_method_only=decision(method_validation),
            production_original_continuum=decision(production_continuum_validation),
            production_settings=decision(production_admission)),
        production_preflight_diagnostics=preflight_diagnostics,
        resource_planning=resource_planning,
        scaling=None if scaling_review is None else dict(
            source_scope="Short broadband throughput/partition benchmark; not a production refinement point",
            approved_for_production_allocation=scaling_review["approved_for_production_allocation"],
            recommended_ranks=scaling_review["recommended_ranks"], measured_cases=scaling_summaries),
        production=production,
        checks=checks, all_analysis_checks_passed=all(row["passed"] for row in checks),
        pedagogical_numerical_criteria=gates,
        pedagogical_failed_criteria_by_category=dict(failure_counts),
        criterion_scope="Historical and intermediate diagnostic failures remain failed. These counts are not the production admission decision or terminal device-accuracy decision.",
        figure_files=figure_files)
    destination = Path("results/diffraction_convergence_checks.json")
    destination.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Analysis and artifact checks: {len(checks)} passed.")
    print("Historical/diagnostic failures by category:", dict(failure_counts))
    print("Production-setting admission:", production_admission["approved_for_long_campaign"])
    if production_report is not None:
        print("Production observation UTC:", production_report["created_utc"])
        print("Production criterion states:", production_report["gate_summary"])
        print("Required terminal criterion states:", production_report["terminal_gate_summary"])
        print("Final independent-reference accuracy established:", production_report["final_accuracy_requirements_passed"])
    print("Saved analysis record:", destination)
    return summary

# %% [markdown]
# ## 9. Recorded admission, allocation, and launch state
#
# The following cells connect the completed calibration to the actual production
# observation. The exact production-setting preflight has its own original continuum
# receipt and calibrated receipt. Keeping both makes the effect of the validated phase
# convention visible without replacing the original failed tests.

# %%
(production_preflight_plan, production_preflight_manifest, production_acceptance,
 production_native, production_native_rows, production_preflight_records,
 production_preflight_parts) = load_production_preflight()
production_continuum_validation = load_admission_receipt(
    "results/convergence_production_preflight_v2/continuum_validation.json",
    "campaigns/validate_convergence_preflight_v2.py")
production_admission = load_admission_receipt(
    "results/convergence_production_preflight_v2/validation.json",
    "campaigns/validate_convergence_production.py")
preflight_diagnostics = summarize_production_preflight(production_preflight_records)
plot_production_preflight(preflight_diagnostics)
decision_table = ["| Decision population | Numerical criteria passed / total | Admits the long campaign |",
                  "|---|---:|:---:|"]
for label, receipt in (("Revised measurement method only", method_validation),
                       ("Production settings, original continuum extraction", production_continuum_validation),
                       ("Production settings, independently calibrated extraction", production_admission)):
    counts = receipt["gate_summary"]
    decision_table.append(f"| {label} | {counts['passed']} / {counts['total']} | "
                          f"{'yes' if receipt['approved_for_long_campaign'] else 'no'} |")
display(Markdown("\n".join(decision_table)))
preflight_metrics = [
    ("Corrected plane spread, every case and window", max(row["maximum_plane_spread"] for row in preflight_diagnostics["corrected_planes"]), control_target),
    ("Recording-window change, every case and gap", max(row["maximum_change"] for row in preflight_diagnostics["temporal"]), control_target),
    ("Matched primitive/supercell zero-order change", max(row["zero_order_complex_difference"] for row in preflight_diagnostics["primitive_equivalence"]), prerequisite_targets["primitive_supercell_amplitude"]),
    ("Forbidden-order power, every coherent input", max(row["forbidden_order_power_operator_norm"] for row in preflight_diagnostics["primitive_equivalence"]), prerequisite_targets["forbidden_order_power"]),
    ("Add monitors without changing the layout", max(row["maximum_complex_difference"] for row in preflight_diagnostics["monitor_list"]), prerequisite_targets["monitor_list_invariance"]),
    ("Lamellar FMM amplitude, both tested grids", max(row["amplitude_error"] for row in preflight_diagnostics["grating_reference"]), amplitude_target),
    ("Lamellar FMM qualified phase, both tested grids", max(row["phase_error_rad"] for row in preflight_diagnostics["grating_reference"]), phase_target),
]
preflight_table = ["| Production preflight comparison | Worst stored value | Target |", "|---|---:|---:|"]
for label, value, target in preflight_metrics:
    preflight_table.append(f"| {label} | {value:.6g} | {target:g} |")
display(Markdown("\n".join(preflight_table)))

# %% [markdown]
# These comparisons establish the tested measurement and repeated-cell prerequisites.
# The lamellar and homogeneous controls remain distinct from the high-index patterned
# fins. Admission permits the planned refinement study; it does not supply that study's
# answer or erase any earlier failed comparison.

# %%
scaling_plan, scaling_manifest, scaling_review, scaling_summaries = load_scaling_evidence(
    "campaigns/convergence_scaling_plan_v1.json",
    "results/convergence_campaign_v1/benchmark/manifest.json",
    "results/convergence_campaign_v1/allocation_review.json")
plot_scaling_evidence(scaling_summaries)
display(Markdown(f"The bound allocation review recommends **{scaling_review['recommended_ranks']} MPI ranks** "
    "from the measured short benchmark, conditional on its partition checks. This is the initial production "
    "allocation, not a guarantee of the fastest execution at every later grid."))

# %%
production_analysis_path = Path("results/convergence_campaign_v1/analysis_launch_snapshot/analysis.json")
production_report, production_plan, observed_production_manifest, production_states = load_production_analysis(
    production_analysis_path,
    "results/convergence_campaign_v1/production_plan.json",
    "results/convergence_campaign_v1/production/manifest.json")
check("production recipe retains the planned technical timeout", int(any(job["timeout_seconds"]
      != resource_planning["planned_case_timeout_seconds"] for job in production_plan["jobs"])), 0)
display_production_snapshot(production_report, production_analysis_path)

# %% [markdown]
# ## 10. What has been established, and what remains
#
# The calculation now has an explicit route from numerical fields to comparable complex
# amplitudes: fixed source and boundary geometry, actual native registration, an independently
# tested exterior propagation convention, matched primitive/supercell controls, and
# separately checked MPI partitions. Each step addresses a specific measurement ambiguity.
#
# The production question remains physical: how stable are all open-channel amplitudes,
# qualified polarization phases, and routing powers over several finer resolutions and
# control settings? The dated record above gives only the evidence actually available.
# A useful optical trend can coexist with failed strict matrix criteria; both belong in
# the report. No fitted phase, assumed Richardson order, or relaxed target is used to
# turn an unresolved comparison into a pass.
#
# This notebook's verified reexecution scope is the recorded worktree. Source and artifact
# checks include absolute run provenance; copying the files to a different checkout does
# not by itself establish equivalent replay. The embedded notebook remains readable
# independently. See [the reproduction guide](CONVERGENCE_REPRODUCING.md) for the exact
# environment, stage paths, and preserved failures.

# %%
notebook_analysis = write_notebook_analysis(
    production_admission=production_admission, production_continuum_validation=production_continuum_validation,
    preflight_diagnostics=preflight_diagnostics,
    scaling_review=scaling_review, scaling_summaries=scaling_summaries,
    production_report=production_report, production_report_path=production_analysis_path)
