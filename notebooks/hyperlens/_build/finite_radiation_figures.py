"""Plot genuine finite-device radiation and power receipts without a solver job.

Example pilot (explicitly unvalidated, separate output names)::

  taskset -c 120-121 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    PYTHONPATH="$PWD/src" \
    /home/mengren/anaconda3/envs/photonics-dl/bin/python \
    notebooks/hyperlens/_build/finite_radiation_figures.py \
    notebooks/hyperlens/results/fem3d_device_h1_circular_p6_attempt1 \
    --pilot --tag device_h1_p6

Final output requires --acceptance with complete_device_acceptance=true,
all_passed=true, accepted_case_stems, and matching numerical evidence hashes.
That external receipt supplies acceptance; this plotting program does not certify
Maxwell accuracy. Native angular maps are unsmoothed. Angular cuts are evaluated
from saved enclosing-surface fields using the validated radiation transform.
Cap-flux points remain diagnostic unless that receipt additionally records
face_power_refinement_passed=true for independent same-surface face-power checks.
After acceptance, --dense-map directly samples 48x96 directions from the saved
surface fields and caches them with hashes. It refines the display only; the
primary radiation and collection receipts are unchanged. Pilots use native maps.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from radiation import far_field, radiation_density, solid_angle_quadrature
from finite_acceptance import verify_final_receipt

PAPER, INK = "#fbfaf7", "#253444"
BLUE, ORANGE, GREEN, GRAY = "#286b9c", "#c7653c", "#248578", "#aab9c0"
COLORS = (BLUE, ORANGE, GREEN, "#8b63a8")
STYLES = ("-", "--", "-.", ":")
SOURCE_KEYS = ("rho", "frequency", "source_sigma", "source_zsigma",
               "source_extent", "source_zextent")
PHYSICAL_KEYS = ("a", "b", "periods", "damping_scale", "empty")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact(stem, suffix):
    return Path(str(stem) + suffix)


def resolve_stem(value):
    path = Path(value)
    if path.suffix in (".json", ".npz"):
        path = path.with_suffix("")
    if not path.is_absolute() and not artifact(path, ".json").exists():
        path = ROOT / path
    return path.resolve()


def family(case):
    spec = case["metadata"]["spec"]
    delta = float(spec.get("delta", 0.0))
    return (0 if delta == 0 else int(spec.get("N", 2)), delta)


def family_label(key):
    number, delta = key
    return "circular" if delta == 0 else f"N={number}, δ={delta:g}"


def case_label(case):
    return f"h={case['metadata']['spec']['height']:g} · {family_label(family(case))}"


def load_cases(prefixes, *, pilot, acceptance=None):
    if not prefixes:
        raise ValueError("At least one saved case is required")
    if pilot and acceptance is not None:
        raise ValueError("Choose pilot output or an acceptance receipt, not both")
    accepted = None
    if not pilot:
        if acceptance is None:
            raise ValueError("Final figures require --acceptance; use --pilot for unvalidated data")
        receipt = verify_final_receipt(acceptance,[resolve_stem(value) for value in prefixes],radiation=True)
        accepted = {resolve_stem(value) for value in receipt.get("accepted_case_stems", [])}
        if not accepted:
            raise ValueError("Acceptance receipt must list accepted_case_stems")
    cases, inputs, keys = [], {}, set()
    for prefix in prefixes:
        stem = resolve_stem(prefix)
        if accepted is not None and stem not in accepted:
            raise ValueError(f"Case is not listed in the acceptance receipt: {stem}")
        case_json, case_npz = artifact(stem, ".json"), artifact(stem, ".npz")
        radiation_stem = stem.with_name(stem.name + "_radiation")
        rad_json, rad_npz = artifact(radiation_stem, ".json"), artifact(radiation_stem, ".npz")
        metadata, measurement = json.loads(case_json.read_text()), json.loads(rad_json.read_text())
        if metadata.get("status") == "mesh_only_no_solve":
            raise ValueError("A mesh-only artifact contains no radiation solution")
        for path in (case_json, case_npz):
            key = str(path.relative_to(ROOT))
            if measurement["source_sha256"].get(key) != digest(path):
                raise ValueError(f"Radiation receipt does not bind the current input: {key}")
        if measurement["source_sha256"].get("radiation.py") != digest(ROOT / "radiation.py"):
            raise ValueError("Remeasure this case with the current radiation helper before adding cuts")
        if measurement["collection_axis"] != "+x" or not np.isclose(
                measurement["collection_cone_half_angle"], np.pi / 3, atol=1e-13, rtol=0):
            raise ValueError("This figure contract uses the +x, 60-degree cone")
        if "polarization-summed" not in measurement.get("collection_definition", ""):
            raise ValueError("The collection receipt must identify polarization-summed power")
        with np.load(case_npz, allow_pickle=False) as stored:
            surface = [stored[name].copy() for name in
                       ("surface_points", "surface_normals", "surface_weights", "surface_E", "surface_H")]
        with np.load(rad_npz, allow_pickle=False) as stored:
            data = {name: stored[name].copy() for name in stored.files}
        work = float(metadata["source_work"])
        if not np.isfinite(work) or work <= 0:
            raise ValueError("Source-work normalization requires positive finite source work")
        for amplitude, weights, expected in (
                (data["amplitude"], data["solid_angle_weights"], measurement["radiated_power"]),
                (data["cone_amplitude"], data["cone_weights"], measurement["collected_power"])):
            reconstructed = float(np.sum(radiation_density(amplitude) * weights))
            if not np.isfinite(reconstructed) or not np.isclose(reconstructed, expected, rtol=1e-10, atol=0):
                raise ValueError("Radiation arrays and their power receipt disagree")
        if not np.isclose(measurement["collected_power"] / work, measurement["collection_efficiency"], rtol=1e-10):
            raise ValueError("Collection efficiency does not use the recorded source work")
        case = dict(stem=stem, metadata=metadata, measurement=measurement, data=data, surface=surface)
        key = (*family(case), float(metadata["spec"]["height"]))
        if key in keys:
            raise ValueError("Supply one numerical case per height and deformation family")
        keys.add(key)
        cases.append(case)
        inputs.update({str(path.relative_to(ROOT)): digest(path) for path in (case_json, case_npz, rad_json, rad_npz)})
    first = cases[0]["metadata"]
    for case in cases[1:]:
        other = case["metadata"]
        for key in SOURCE_KEYS + PHYSICAL_KEYS:
            if other["spec"][key] != first["spec"][key]:
                raise ValueError(f"Comparison changes its fixed source or device contract: {key}")
        if other["material_provenance"] != first["material_provenance"]:
            raise ValueError("Material provenance differs across cases")
        if other["source_sha256"].get("materials.py") != first["source_sha256"].get("materials.py"):
            raise ValueError("Constituent implementation differs across cases")
        if other.get("power_unit") != first.get("power_unit"):
            raise ValueError("Power units differ across cases")
    cases.sort(key=lambda case: (family(case), case["metadata"]["spec"]["height"]))
    if acceptance is not None:
        path = Path(acceptance).resolve()
        inputs[str(path)] = digest(path)
    return cases, inputs


def native_map(data, divisor):
    """Periodic native longitude cells; no interpolation or smoothing."""
    directions = data["directions"]
    longitude = (np.arctan2(directions[:, 1], directions[:, 0]) + np.pi) % (2 * np.pi) - np.pi
    mu = directions[:, 2]
    latitudes = np.unique(np.round(mu, 13))
    columns, angles = [], None
    for value in latitudes:
        indices = np.flatnonzero(np.isclose(mu, value, atol=1e-12, rtol=0))
        indices = indices[np.argsort(longitude[indices])]
        row_angles = longitude[indices]
        if angles is None:
            angles = row_angles
        elif not np.allclose(row_angles, angles, atol=1e-12, rtol=0):
            raise ValueError("Native angular map is not a common longitude grid")
        columns.append(radiation_density(data["amplitude"][indices]) / divisor)
    if len(angles) < 4 or not np.isclose(angles[0], -np.pi, atol=1e-12):
        raise ValueError("Expected the saved periodic Gauss/longitude radiation grid")
    values = np.asarray(columns)
    # Duplicate the seam value; each copy covers one half of the periodic cell.
    centers = np.r_[angles, np.pi]
    longitude_edges = np.r_[-np.pi, (centers[:-1] + centers[1:]) / 2, np.pi]
    mu_edges = np.r_[-1, (latitudes[:-1] + latitudes[1:]) / 2, 1]
    return longitude_edges, np.arcsin(mu_edges), np.c_[values, values[:, 0]]


def calculate_cuts(cases, scale):
    angle = np.linspace(-np.pi, np.pi, 361)
    directions = {
        "xy": np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle))),
        "xz": np.column_stack((np.cos(angle), np.zeros_like(angle), np.sin(angle))),
    }
    basis = {
        "xy": np.column_stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle))),
        "xz": np.tile([0.0, 1.0, 0.0], (len(angle), 1)),
    }
    for case in cases:
        divisor = case["metadata"]["source_work"] if scale == "source-work" else 1.0
        case["divisor"] = divisor
        case["cuts"] = {}
        for plane, observation in directions.items():
            amplitude = far_field(*case["surface"], observation, k=2*np.pi*case["metadata"]["spec"]["frequency"])
            case["cuts"][plane] = dict(angle=angle, amplitude=amplitude,
                density=radiation_density(amplitude)/divisor,
                polarized_amplitude=np.sum(amplitude*basis[plane], axis=1)/np.sqrt(divisor))


def prepare_dense_maps(cases, inputs):
    """Cache direct map-only resampling; never replace a power measurement."""
    cache = ROOT / "results" / "finite_radiation_display_cache"
    cache.mkdir(exist_ok=True)
    for case in cases:
        manifest = dict(schema="hyperlens-radiation-display-cache-v1", order=48, angles=96,
            use="direct map-only sampling; not a new radiation-power or collection receipt",
            case_stem=str(case["stem"].relative_to(ROOT)),
            source_sha256={str(path.relative_to(ROOT)): digest(path) for path in
                (artifact(case["stem"], ".json"), artifact(case["stem"], ".npz"), ROOT/"radiation.py", Path(__file__))})
        identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        data_path, receipt_path = cache/(identity+".npz"), cache/(identity+".json")
        if data_path.exists() or receipt_path.exists():
            if not (data_path.exists() and receipt_path.exists()):
                raise ValueError("Incomplete display cache: preserve and inspect it before retrying")
            saved = json.loads(receipt_path.read_text())
            if saved["input_manifest"] != manifest or saved["data_sha256"] != digest(data_path):
                raise ValueError("Display cache provenance does not match its data")
            with np.load(data_path, allow_pickle=False) as stored:
                case["display_map"] = {key: stored[key].copy() for key in stored.files}
        else:
            directions, weights = solid_angle_quadrature(48, 96)
            amplitude = far_field(*case["surface"], directions,
                k=2*np.pi*case["metadata"]["spec"]["frequency"])
            case["display_map"] = dict(directions=directions, solid_angle_weights=weights, amplitude=amplitude)
            np.savez_compressed(data_path, **case["display_map"])
            receipt_path.write_text(json.dumps(dict(input_manifest=manifest, data_sha256=digest(data_path)), indent=2)+"\n")
        case["display_map_receipt"] = str(receipt_path.relative_to(ROOT))
        inputs.update({str(path.relative_to(ROOT)): digest(path) for path in (data_path, receipt_path)})


def finish(fig, output, title, caption, pilot, exported):
    fig.suptitle(("UNVALIDATED PILOT\n" if pilot else "") + title,
                 fontsize=14, fontweight="bold", color=INK)
    fig.supxlabel(caption, fontsize=8.5, color=INK)
    for extension in ("png", "svg"):
        path = artifact(output, "." + extension)
        fig.savefig(path, dpi=190)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        exported.append(path)
    plt.close(fig)


def style_for(case, families, heights):
    return dict(color=COLORS[families.index(family(case)) % len(COLORS)],
                linestyle=STYLES[heights.index(case["metadata"]["spec"]["height"]) % len(STYLES)], linewidth=1.8)


def map_figure(cases, prefix, pilot, scale, exported):
    heights = sorted({case["metadata"]["spec"]["height"] for case in cases})
    families = sorted({family(case) for case in cases})
    maps = [native_map(case.get("display_map", case["data"]), case["divisor"]) for case in cases]
    maximum = max(float(values.max()) for _, _, values in maps)
    if maximum <= 0:
        raise ValueError("No positive radiation is available for a logarithmic map")
    width = max(6.7, 3.8*len(heights))
    fig, axes = plt.subplots(len(families), len(heights), figsize=(width, 2.65*len(families)+1.7),
        subplot_kw={"projection": "mollweide"}, squeeze=False, layout="constrained")
    populated = set()
    for case, (longitude, latitude, values) in zip(cases, maps):
        row, col = families.index(family(case)), heights.index(case["metadata"]["spec"]["height"])
        populated.add((row, col))
        ax = axes[row, col]
        picture = ax.pcolormesh(longitude, latitude, values, shading="flat", cmap="magma",
                              norm=LogNorm(maximum*1e-4, maximum, clip=True), rasterized=True)
        t = np.linspace(0, 2*np.pi, 361)
        y, z = np.sin(np.pi/3)*np.cos(t), np.sin(np.pi/3)*np.sin(t)
        ax.plot(np.arctan2(y, np.cos(np.pi/3)), np.arcsin(z), "--", color="white", lw=.9, alpha=.85)
        ax.plot([0], [0], "+", color="white", ms=7)
        ax.set_xticks(np.deg2rad([-120, -60, 0, 60, 120]))
        ax.tick_params(labelsize=7.5)
        ax.grid(color="white", alpha=.20, linewidth=.6)
        ax.set_title(case_label(case), fontsize=10.5, pad=7)
    for row, col in np.ndindex(axes.shape):
        if (row, col) not in populated:
            axes[row, col].set_axis_off()
            axes[row, col].text(.5, .5, "Case not supplied", transform=axes[row, col].transAxes, ha="center")
    label = r"$(dP/d\Omega)/(Z_0H_\star^2L_0^2)$" if scale == "absolute" else r"$(dP/d\Omega)/P_{\rm src}$ [sr$^{-1}$]"
    fig.colorbar(picture, ax=list(axes.ravel()), shrink=.78, pad=.025, label=label)
    sampling = ("Direct 48×96 map samples from saved surface fields" if "display_map" in cases[0] else "Native angular samples")
    caption = ("Longitude about z; latitude above xy. Dashed boundary: +x 60° collection cone.\n"
               + sampling + "; no interpolation or smoothing.\n"
               "One common color scale; display floor is 10⁻⁴ of its maximum.")
    finish(fig, prefix.with_name(prefix.name+"_maps"), "Where the finite device radiates", caption, pilot, exported)


def cut_figures(cases, prefix, pilot, scale, exported):
    heights = sorted({case["metadata"]["spec"]["height"] for case in cases})
    families = sorted({family(case) for case in cases})
    maximum = max(float(case["cuts"][plane]["density"].max()) for case in cases for plane in ("xy", "xz"))
    exponent = int(np.floor(np.log10(maximum)))
    factor = 10.0**exponent
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.5), subplot_kw={"projection": "polar"}, layout="constrained")
    handles = []
    for ax, plane, upward in zip(axes, ("xy", "xz"), ("+y", "+z")):
        for case in cases:
            cut = case["cuts"][plane]
            line, = ax.plot(cut["angle"], cut["density"]/factor, label=case_label(case), **style_for(case, families, heights))
            if plane == "xy":
                handles.append(line)
        ax.set_ylim(0, maximum/factor*1.06)
        ax.set_xticks(np.arange(4)*np.pi/2, ["+x", upward, "−x", "−"+upward[1:]])
        ax.set_rlabel_position(225)
        ax.tick_params(labelsize=8.5)
        ax.axvspan(-np.pi/3, np.pi/3, color=GREEN, alpha=.075)
        ax.set_title("Equatorial cut · z = 0" if plane == "xy" else "Meridional cut · y = 0", pad=17, fontsize=11)
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.03, 1.08), fontsize=8.5, frameon=False)
    units = "Z₀H⋆²L₀² per sr" if scale == "absolute" else "per sr, divided by each case's source work"
    finish(fig, prefix.with_name(prefix.name+"_cuts"), "Angular slices on one radiation scale",
           f"Radial scale: 10^{exponent} {units}. Shading marks the cone's intersection with each plane.\n"
           "Polarization-summed power density; a slice is not an integrated collection measurement.", pilot, exported)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.7), sharex="col", layout="constrained")
    amplitude_max = max(float(abs(case["cuts"][plane]["polarized_amplitude"]).max()) for case in cases for plane in ("xy", "xz"))
    for col, plane in enumerate(("xy", "xz")):
        for case in cases:
            cut = case["cuts"][plane]
            amplitude = cut["polarized_amplitude"]
            phase = np.angle(amplitude)
            mask = abs(amplitude) < amplitude_max*1e-3
            mask[1:] |= abs(np.diff(phase)) > np.pi
            style = style_for(case, families, heights)
            axes[0, col].plot(np.rad2deg(cut["angle"]), abs(amplitude), label=case_label(case), **style)
            axes[1, col].plot(np.rad2deg(cut["angle"]), np.ma.masked_where(mask, phase), **style)
        axes[0, col].set_ylim(0, amplitude_max*1.05)
        axes[0, col].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        axes[0, col].set_title(r"xy cut: $F_\phi=\mathbf{F}\cdot(-\sin\phi,\cos\phi,0)$" if plane == "xy" else r"xz cut: $F_y=\mathbf{F}\cdot\hat{\mathbf{y}}$", fontsize=11)
        axes[1, col].set(xlim=(-180, 180), ylim=(-np.pi, np.pi), xlabel="Direction from +x (degrees)")
        axes[1, col].set_yticks([-np.pi, 0, np.pi], ["−π", "0", "π"])
        axes[1, col].set_xticks([-180, -90, 0, 90, 180])
    axes[0, 0].set_ylabel(r"$|F_{\rm component}|$" + (" / √Psrc" if scale == "source-work" else r" / $(H_\star L_0)$"))
    axes[1, 0].set_ylabel("Complex phase (radians)")
    axes[0, 1].legend(fontsize=8, frameon=False)
    finish(fig, prefix.with_name(prefix.name+"_complex_cuts"), "The phase carried by the outgoing field",
           "E/Z₀ ~ exp(ikr)F/r, with exp(−iωt) time dependence and a common source phase; no per-case phase alignment.\n"
           "Phase is wrapped; samples below 10⁻³ of the common component-amplitude maximum and branch-cut connectors are hidden.", pilot, exported)


def power_figure(cases, prefix, pilot, exported, face_power_accepted=False):
    families = sorted({family(case) for case in cases})
    heights = sorted({case["metadata"]["spec"]["height"] for case in cases})
    fig, axes = plt.subplots(1, 3, figsize=(13.1, 5.1), layout="constrained")
    x = np.arange(len(cases))
    absorbed = np.array([case["metadata"]["volume_absorption"]/case["metadata"]["source_work"] for case in cases])
    outgoing = np.array([case["metadata"]["radiation"]/case["metadata"]["source_work"] for case in cases])
    axes[0].bar(x, absorbed, color=GRAY, width=.66, label="Absorbed in material")
    axes[0].bar(x, outgoing, bottom=absorbed, color=BLUE, width=.66, label="Outgoing: closed cylinder")
    axes[0].axhline(1, color=INK, lw=.8, ls="--")
    bar_labels = []
    for case in cases:
        number, delta = family(case)
        geometry = "circular" if delta == 0 else f"N={number}\nδ={delta:g}"
        bar_labels.append(f"h={case['metadata']['spec']['height']:g}\n{geometry}")
    axes[0].set_xticks(x, bar_labels, fontsize=7.5)
    axes[0].set(ylim=(min(0, float(absorbed.min())*1.05), max(1.08, float((absorbed+outgoing).max())*1.05)),
                title="Where source work goes", ylabel="Power / actual source work")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    for index, key in enumerate(families):
        selected = [case for case in cases if family(case) == key]
        xx = [case["metadata"]["spec"]["height"] for case in selected]
        axes[1].plot(xx, [case["measurement"]["collection_efficiency"] for case in selected], "o-", color=COLORS[index % len(COLORS)], lw=1.8, label=family_label(key))
        axes[2].plot(xx, [case["metadata"]["end_face_power"]/case["metadata"]["source_work"] for case in selected],
                     "o-" if face_power_accepted else "o", color=COLORS[index % len(COLORS)], lw=1.8, label=family_label(key))
    axes[1].set(title="Power collected around +x", ylabel=r"$P_{\rm cone}/P_{\rm src}$", xlabel=r"Height $h/L_0$")
    axes[1].set_ylim(bottom=0)
    axes[2].set(title="Net flux through the two caps" if face_power_accepted else "Diagnostic: net cap flux",
                ylabel=r"$P_{\rm caps}/P_{\rm src}$", xlabel=r"Height $h/L_0$")
    if all(case["metadata"]["end_face_power"] >= 0 for case in cases):
        axes[2].set_ylim(bottom=0)
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    for ax in axes[1:]:
        ax.set_xticks(heights)
        ax.legend(fontsize=8.5, frameon=False)
        if len(heights) == 1:
            ax.set_xlim(heights[0]-.25, heights[0]+.25)
    face_note = ("Independent same-surface face-power refinement is accepted for these cases."
                 if face_power_accepted else
                 "Cap-flux trends remain diagnostic until separate same-surface face-power refinement passes; total-power closure is insufficient.")
    finish(fig, prefix.with_name(prefix.name+"_power"), "One fixed source; three different power measurements",
           "Collection: polarization-summed far-field power in the +x 60° cone, not an image or resolution measurement.\n"
           "Cap flux crosses the prescribed finite enclosing cylinder; it is surface-dependent, not an intrinsic angular partition.\n"
           + face_note, pilot, exported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefixes", nargs="+", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--tag", default="finite_device")
    parser.add_argument("--radiation-scale", choices=("absolute", "source-work"), default="absolute")
    parser.add_argument("--dense-map", action="store_true", help="After acceptance, cache direct 48x96 map-only sampling")
    args = parser.parse_args()
    if args.pilot and args.dense_map:
        raise ValueError("Dense maps are reserved for accepted final cases; pilots retain native sampling")
    if not args.tag or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.tag):
        raise ValueError("Use a simple filename tag containing letters, digits, underscores, or hyphens")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": .16, "grid.linewidth": .6, "legend.frameon": False})
    cases, inputs = load_cases(args.prefixes, pilot=args.pilot, acceptance=args.acceptance)
    face_power_accepted = bool(not args.pilot and args.acceptance and
        json.loads(args.acceptance.read_text()).get("face_power_refinement_passed") is True)
    calculate_cuts(cases, args.radiation_scale)
    if args.dense_map:
        prepare_dense_maps(cases, inputs)
    name = "08_" + ("pilot_unvalidated_" if args.pilot else "") + args.tag + "_radiation_" + args.radiation_scale.replace("-", "_")
    prefix = ROOT / "figures" / name
    (ROOT / "figures").mkdir(exist_ok=True)
    exported = []
    map_figure(cases, prefix, args.pilot, args.radiation_scale, exported)
    cut_figures(cases, prefix, args.pilot, args.radiation_scale, exported)
    power_figure(cases, prefix, args.pilot, exported, face_power_accepted)
    plotted = {}
    rows = []
    for index, case in enumerate(cases):
        metadata, measurement = case["metadata"], case["measurement"]
        rows.append(dict(stem=str(case["stem"].relative_to(ROOT)), family=list(family(case)),
            height=metadata["spec"]["height"], input_status=metadata["status"],
            source_work=metadata["source_work"], absorbed_power=metadata["volume_absorption"],
            closed_surface_radiation=metadata["radiation"], far_field_radiation=measurement["radiated_power"],
            collected_power=measurement["collected_power"], collection_efficiency=measurement["collection_efficiency"],
            end_face_net_power=metadata["end_face_power"], energy_residual=metadata["energy_residual"],
            surface_radius=float(np.max(np.hypot(case["surface"][0][:, 0], case["surface"][0][:, 1]))),
            surface_cap_half_height=float(np.max(abs(case["surface"][0][:, 2])))))
        for plane, cut in case["cuts"].items():
            for key, array in cut.items():
                plotted[f"case{index:02}_{plane}_{key}"] = array
    data_path = ROOT / "results" / (name + "_data.npz")
    np.savez_compressed(data_path, **plotted)
    report = dict(schema="hyperlens-finite-radiation-figures-v1", pilot_unvalidated=args.pilot,
        versions={"numpy": np.__version__, "matplotlib": matplotlib.__version__},
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        acceptance_receipt=str(args.acceptance.resolve()) if args.acceptance else None,
        radiation_scale=args.radiation_scale, phase_convention="E/Z0 ~ exp(ikr)F/r; exp(-i omega t); no per-case phase adjustment",
        map_display=("direct 48x96 samples from saved enclosing-surface fields" if args.dense_map else "native Gauss/longitude samples")
            + "; periodic seam duplicated; no interpolation or smoothing; common four-decade logarithmic scale",
        map_only_refinement=args.dense_map,
        display_map_receipts=[case["display_map_receipt"] for case in cases if "display_map_receipt" in case],
        cuts="361 common directions per plane, directly evaluated from saved closed-surface fields; not a new Maxwell solve or a new convergence gate",
        cut_polarization_bases={"xy": "e_phi=(-sin(phi),cos(phi),0)", "xz": "fixed Cartesian e_y"},
        phase_display="wrapped phase; values below 1e-3 of the common projected-amplitude maximum and branch-cut connectors are hidden",
        collection="polarization-summed far-field power within +x 60 degrees; not the NB06 image operator",
        cap_flux="net flux through the saved finite enclosing cylinder; surface-dependent diagnostic, not an intrinsic angular partition",
        face_power_refinement_accepted=face_power_accepted,
        fixed_source={key: cases[0]["metadata"]["spec"][key] for key in SOURCE_KEYS}, cases=rows,
        input_sha256=inputs, source_sha256={str(path.relative_to(ROOT)): digest(path) for path in (Path(__file__), ROOT/"radiation.py",ROOT/"finite_acceptance.py")},
        output_sha256={str(path.relative_to(ROOT)): digest(path) for path in [*exported, data_path]})
    report_path = ROOT / "results" / (name + "_provenance.json")
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"pilot_unvalidated": args.pilot, "cases": len(cases), "figures": len(exported)//2,
                      "provenance": str(report_path.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
