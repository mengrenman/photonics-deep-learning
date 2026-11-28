"""Inspect FDTD grid registration without advancing any electromagnetic fields.

The material checks initialize small Meep structures only. Scattering quantities
are read from preserved simulations; this script does not rerun those devices.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import time

import meep as mp
import numpy as np


BASE = Path(__file__).resolve().parents[1]
SNAPSHOT = BASE / "campaigns/snapshots/fdtd_a006f39.py"
module_spec = importlib.util.spec_from_file_location("frozen_fdtd", SNAPSHOT)
driver = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(driver)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_record(relative_path, inventory):
    path = BASE / relative_path
    raw = path.read_bytes()
    inventory.append(dict(path=relative_path, sha256=digest(raw)))
    return json.loads(raw)


def decode(value):
    a = np.asarray(value)
    return a[..., 0] + 1j * a[..., 1]


def vec_list(value):
    return [value.x(), value.y(), value.z()]


def initialize(resolution, angle=0, *, exact_cardinal_axes=False):
    spec = driver.device("fin", angle)
    length = np.ceil((spec["height"] + 2 * (0.4 + 0.4 + 0.6)) * resolution) / resolution
    objects = driver.geometry(spec)
    if exact_cardinal_axes:
        if angle != 90:
            raise ValueError("The exact-cardinal diagnostic is defined only for 90 degrees.")
        objects[0].e1 = mp.Vector3(0, 1, 0)
        objects[0].e2 = mp.Vector3(-1, 0, 0)
    sim = mp.Simulation(cell_size=mp.Vector3(0.55, 0.55, length), dimensions=3,
                        resolution=resolution, Courant=0.5,
                        boundary_layers=[mp.PML(0.6, direction=mp.Z)],
                        k_point=mp.Vector3(), geometry=objects, eps_averaging=True)
    sim.init_sim()
    return sim, float(length)


def grid_diagnostics(resolution):
    sim, length = initialize(resolution)
    gv = sim.fields.gv
    planes = []
    for z in (-0.615, 0.615):
        metadata = sim.get_array_metadata(center=mp.Vector3(z=z), size=mp.Vector3(0.55, 0.55))
        axis_rows = []
        for axis, coordinates in enumerate((metadata.x, metadata.y)):
            weights = metadata.w.sum(axis=1 - axis) / 0.55
            leaks = [float(abs(np.sum(weights * np.exp(2j * np.pi * order * coordinates / 0.55)) / 0.55))
                     for order in range(1, round(0.55 * resolution))]
            axis_rows.append(dict(axis=("x", "y")[axis], coordinates=coordinates.tolist(),
                                  integration_weights=weights.tolist(),
                                  nonzero_fourier_order_leakage=leaks,
                                  maximum_nonzero_order_leakage=max(leaks)))
        planes.append(dict(requested_z=z, reported_z=metadata.z.tolist(),
                           array_shape=list(metadata.w.shape), integrated_area=float(np.sum(metadata.w)),
                           axes=axis_rows))
    lines = []
    for axis, component, direction, width in (
            (0, mp.Ey, mp.Y, 0.28), (1, mp.Ex, mp.X, 0.18), (2, mp.Ex, mp.X, 0.43)):
        coordinate_direction = (mp.X, mp.Y, mp.Z)[axis]
        origin = gv.get_origin().in_direction(coordinate_direction)
        offset = gv.yee_shift(component).in_direction(coordinate_direction)
        points = origin + offset + np.arange(round((0.55, 0.55, length)[axis] * resolution)) / resolution
        values = []
        for point in points:
            position = [0.0, 0.0, 0.0]
            position[axis] = float(point)
            values.append(float((1 / sim.fields.get_inveps(component, direction, mp.vec(*position))).real))
        values = np.asarray(values)
        edge_indices = np.flatnonzero((values > 1.00001) & (values < 6.24999))
        measured_width = float(np.sum(values - 1) / (6.25 - 1) / resolution)
        lines.append(dict(axis=("x", "y", "z")[axis], electric_component=mp.component_name(component),
                          intended_width=width, integrated_contrast_width=measured_width,
                          absolute_width_error=abs(measured_width - width),
                          coordinates=points.tolist(), tangential_epsilon=values.tolist(),
                          partial_voxels=[dict(coordinate=float(points[i]), epsilon=float(values[i]))
                                          for i in edge_indices]))
    result = dict(resolution=resolution, nominal_cell=[0.55, 0.55, length],
                  grid_origin=vec_list(gv.get_origin()), grid_center=vec_list(gv.center()),
                  yee_shifts={mp.component_name(c): vec_list(gv.yee_shift(c)) for c in (mp.Ex, mp.Ey, mp.Ez)},
                  monitor_metadata=planes, central_material_lines=lines, time_steps=int(sim.fields.t))
    sim.reset_meep()
    return result


def cardinal_material_diagnostics():
    resolution = 60
    rows = [(mp.Ex, mp.Ey, 1), (mp.Ey, mp.Ex, -1), (mp.Ez, mp.Ez, 1)]
    directions = [(mp.X, mp.Y, 1), (mp.Y, mp.X, -1), (mp.Z, mp.Z, 1)]
    points = []
    for row in range(3):
        for x in np.arange(-12, 13) / resolution + (0.5 / resolution if row == 0 else 0):
            for y in np.arange(-10, 11) / resolution + (0.5 / resolution if row == 1 else 0):
                for z in np.array([-13, -12, 0, 12, 13]) / resolution + (0.5 / resolution if row == 2 else 0):
                    points.append((row, float(x), float(y), float(z)))
    arrays = {}
    for variant, angle, exact in (("zero", 0, False), ("floating_90", 90, False), ("exact_90", 90, True)):
        sim, _ = initialize(resolution, angle, exact_cardinal_axes=exact)
        values = []
        for row, x, y, z in points:
            component, rotated_component, sign = rows[row]
            if angle == 0:
                values.append([sim.fields.get_inveps(component, direction, mp.vec(x, y, z)).real
                               for direction, _, _ in directions])
            else:
                values.append([sim.fields.get_inveps(rotated_component, direction, mp.vec(-y, x, z)).real * sign * s
                               for _, direction, s in directions])
        arrays[variant] = np.asarray(values)
        if sim.fields.t != 0:
            raise RuntimeError("This diagnostic must perform no field time stepping.")
        sim.reset_meep()
    comparisons = []
    for variant in ("floating_90", "exact_90"):
        difference = np.abs(arrays[variant] - arrays["zero"])
        indices = np.argwhere(difference > 1e-10)
        discrepancies = []
        for point_index, direction in indices:
            row, x, y, z = points[point_index]
            discrepancies.append(dict(component=mp.component_name(rows[row][0]),
                                      direction=("x", "y", "z")[direction], position=[x, y, z],
                                      zero_angle_inverse_epsilon=float(arrays["zero"][point_index, direction]),
                                      transformed_inverse_epsilon=float(arrays[variant][point_index, direction]),
                                      absolute_difference=float(difference[point_index, direction])))
        comparisons.append(dict(variant=variant, sampled_entries=int(difference.size),
                                maximum_difference=float(difference.max()),
                                rms_difference=float(np.sqrt(np.mean(difference**2))),
                                entries_above_1e_minus_10=len(discrepancies), discrepancies=discrepancies))
    return dict(resolution=resolution, time_steps=0,
                sampled_positions="Native Yee positions for each E row; x indices -12..12, y indices -10..10, z indices -13,-12,0,12,13, with the component's half-grid offset.",
                comparison="Inverse-permittivity rows transformed by the exact 90-degree rotation of position and tensor indices.",
                comparisons=comparisons,
                limitation="This isolates a material-initialization effect. No corrected-axis scattering simulation was run here.")


def scattering_diagnostics(inventory):
    records = {n: read_record(f"results/fdtd/fin_r{n}.json", inventory) for n in (40, 60, 80)}
    ninety = read_record("results/fdtd/fin_a90_r60.json", inventory)
    fmm = read_record("results/patterned_fmm_reference.json", inventory)
    reference = next(row for row in fmm["cases"] if row["Mx"] == row["My"] == 13)
    result = []
    previous = None
    for resolution, row in records.items():
        wavelength = row["settings"]["wavelength"]
        k0 = 2 * np.pi / wavelength
        courant = row["settings"]["courant"]
        vacuum_k = 2 * resolution * np.arcsin(np.sin(np.pi * courant / (resolution * wavelength)) / courant)
        column = row["columns"][0]
        fields = decode(column["reference_fields"])
        distance = column["monitor_z"][1] - column["monitor_z"][0]
        vacuum_ratio = fields[1, 0] / fields[0, 0]
        item = dict(resolution=resolution, settings=row["settings"], device=row["device"],
                    source_provenance=row["provenance"],
                    empty_front_to_back_phase_residual=float(np.angle(vacuum_ratio * np.exp(-1j * k0 * distance))),
                    predicted_yee_vacuum_phase_residual=float((vacuum_k - k0) * distance),
                    reflection_error_vs_fmm13=float(np.max(np.abs(decode(row["reflection"]) - decode(reference["zero_order_reflection"])))),
                    transmission_error_vs_fmm13=float(np.max(np.abs(decode(row["transmission"]) - decode(reference["zero_order_transmission"])))),
                    converted_power=row["converted_power"], flux_matrix_defect=row["flux_matrix_defect"],
                    flux_vs_amplitude_error=row["flux_vs_amplitude_error"])
        if previous is not None:
            item["from_previous_resolution"] = dict(
                reflection_max_entry_change=float(np.max(np.abs(decode(row["reflection"]) - decode(previous["reflection"])))),
                transmission_max_entry_change=float(np.max(np.abs(decode(row["transmission"]) - decode(previous["transmission"])))),
                reflection_diagonal_phase_changes=np.angle(np.diag(decode(row["reflection"])) / np.diag(decode(previous["reflection"]))).tolist(),
                transmission_diagonal_phase_changes=np.angle(np.diag(decode(row["transmission"])) / np.diag(decode(previous["transmission"]))).tolist(),
                converted_phase_change=float(np.angle(decode(row["cross_amplitude"]) / decode(previous["cross_amplitude"]))))
        result.append(item)
        previous = row
    rotation = np.array([[0, -1], [1, 0]])
    zero = records[60]
    covariance = {key + "_maximum_entry_error": float(np.max(np.abs(decode(ninety[key]) - rotation @ decode(zero[key]) @ rotation.T)))
                  for key in ("reflection", "transmission")}
    covariance["empty_reference_fields_maximum_difference"] = max(
        float(np.max(np.abs(decode(a["reference_fields"]) - decode(b["reference_fields"]))))
        for a, b in zip(zero["columns"], ninety["columns"]))
    return dict(refinement_rows=result, ninety_degree_covariance=covariance,
                fmm_reference=dict(Mx=13, My=13,
                                   limitation="A finite Fourier truncation is an independent numerical reference, not an exact continuum solution."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "results/fdtd_grid_diagnostics.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Preserve the previous diagnostic: {args.output}")
    script_hash = digest(Path(__file__).read_bytes())
    snapshot_hash = digest(SNAPSHOT.read_bytes())
    if mp.is_single_precision():
        raise RuntimeError("Double-precision Meep is required.")
    mp.verbosity(0)
    start = time.perf_counter()
    inventory = []
    stored = scattering_diagnostics(inventory)
    grids = [grid_diagnostics(resolution) for resolution in (40, 60, 80)]
    cardinal = cardinal_material_diagnostics()
    record = dict(
        scope="Readback of stored scattering plus init-only Meep metadata/material diagnostics; zero new FDTD time steps.",
        input_files=inventory, grid_diagnostics=grids, cardinal_material_diagnostics=cardinal,
        stored_scattering=stored,
        conclusions=[
            "The recorded r60-to-r80 excursion is predominantly common phase; the two diagonal retardance phases change much less relative to one another.",
            "Empty-reference phase dispersion decreases with resolution. No anomalous reference phase jump was found.",
            "Monitor coordinates, integrated area, discrete periodic Fourier averaging, and central tangential-permittivity width integrals are consistent.",
            "Nominal 90-degree floating-point geometry axes create isolated interface-edge inverse-permittivity mismatches; exact cardinal axes are an init-only control for this effect.",
            "Changing interface registration is a plausible source of nonmonotonic discretization error, but these diagnostics do not prove the cause of the r80 phase excursion.",
            "No normalization correction is supported by these checks. A resolved physical deviation from the two-angle phase law has not been established by the current refinement evidence.",
        ],
        provenance=dict(script_sha256=script_hash, frozen_driver_path=str(SNAPSHOT.relative_to(BASE)),
                        frozen_driver_sha256=snapshot_hash, meep=mp.__version__,
                        single_precision=mp.is_single_precision(), python=platform.python_version(),
                        numpy=np.__version__, cpu_affinity=sorted(os.sched_getaffinity(0)),
                        elapsed_seconds=time.perf_counter() - start,
                        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(output=str(args.output), elapsed_seconds=record["provenance"]["elapsed_seconds"],
                          cardinal_comparisons=[{key: row[key] for key in ("variant", "maximum_difference", "entries_above_1e_minus_10")}
                                                for row in cardinal["comparisons"]],
                          scattering_covariance=stored["ninety_degree_covariance"])), flush=True)


if __name__ == "__main__":
    main()
