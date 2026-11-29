"""Initialize aligned supercells and sample native inverse-permittivity rows.

No electromagnetic field time steps or full-volume exports are performed.
Integer Yee coordinates avoid interpolation in the principal material check.
Each child is pinned by the caller to CPU 63 and has a 2 GiB address-space cap.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


BASE = Path(__file__).resolve().parents[1]
SNAPSHOT = BASE / "campaigns/snapshots/diffraction_v3"
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def case(resolution, folder):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    import meep as mp
    import numpy as np
    sys.path.insert(0, str(SNAPSHOT))
    import fdtd_diffraction as frozen
    if sorted(os.sched_getaffinity(0)) != [63] or mp.count_processors() != 1 or mp.is_single_precision():
        raise RuntimeError("Use serial double-precision Meep on CPU 63")
    mp.verbosity(0)
    plan_path = BASE / "campaigns/diffraction_devices_continuation_plan.json"
    plan = json.loads(plan_path.read_text())
    job = next(item for item in plan["jobs"] if item["tag"] == f"aligned_r{resolution}")
    inputs = {str(plan_path.relative_to(BASE)): digest(plan_path)}
    saved_path = BASE / f"results/diffraction_devices_continuation/aligned_r{resolution}.json"
    if saved_path.exists():
        saved = json.loads(saved_path.read_text())
        spec, settings = saved["device"], saved["settings"]
        inputs[str(saved_path.relative_to(BASE))] = digest(saved_path)
        input_kind = "Completed saved result supplies exact device and settings"
    else:
        spec = frozen.device("aligned")
        settings = dict(frozen.DEFAULTS, **{key: value for key, value in job.items() if key in frozen.DEFAULTS})
        input_kind = "Frozen driver and saved continuation plan supply this not-yet-completed case"
    frozen.validate(spec, settings, job["windows"])
    assert spec == frozen.device("aligned")
    assert settings == dict(frozen.DEFAULTS, **{key: value for key, value in job.items() if key in frozen.DEFAULTS})
    length, monitor_z, source_z = frozen.layout(spec, settings)
    frequency = 1 / settings["wavelength"]
    start = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(*spec["period"], length), dimensions=3,
        resolution=resolution, Courant=settings["courant"], k_point=mp.Vector3(),
        geometry=frozen.geometry(spec), eps_averaging=True,
        boundary_layers=[mp.PML(settings["pml"], direction=mp.Z)],
        sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency * settings["frequency_width"]),
                           component=mp.Ex, center=mp.Vector3(z=source_z), size=mp.Vector3(*spec["period"]))])
    sim.init_sim()
    initialized_seconds = time.perf_counter() - start
    gv = sim.fields.gv
    components, directions = (mp.Ex, mp.Ey, mp.Ez), (mp.X, mp.Y, mp.Z)
    vec = lambda value: np.array([value.x(), value.y(), value.z()])
    origin_integer = vec(gv.round_vec(gv.get_origin())).astype(int)
    np.testing.assert_allclose(vec(gv.get_origin()), origin_integer / (2 * resolution), rtol=0, atol=1e-15)
    nx, ny = [round(value * resolution) for value in spec["period"]]
    pitch_cells = round(0.55 * resolution)
    assert nx == 4 * pitch_cells
    arrays, rows = {}, []
    max_mapping_error = 0.0
    for row_index, component in enumerate(components):
        label = mp.component_name(component)
        integer_shift = vec(gv.iyee_shift(component)).astype(int)
        np.testing.assert_array_equal(integer_shift, np.eye(3, dtype=int)[row_index])
        np.testing.assert_allclose(vec(gv.yee_shift(component)), integer_shift / (2 * resolution), rtol=0, atol=1e-15)
        base_integer = origin_integer + integer_shift
        ix = base_integer[0] + 2 * np.arange(nx)
        iy = base_integer[1] + 2 * np.arange(ny)
        center_index = round(-base_integer[2] / 2)
        z_indices = {center_index}
        for face in (-spec["height"] / 2, spec["height"] / 2):
            nearest = round((face - base_integer[2] / (2 * resolution)) * resolution)
            z_indices.update((nearest - 1, nearest, nearest + 1))
        iz = base_integer[2] + 2 * np.array(sorted(z_indices), dtype=int)
        first = mp.ivec(int(ix[0]), int(iy[0]), int(iz[0]))
        translated = mp.ivec(int(ix[0] + 2 * pitch_cells), int(iy[0]), int(iz[0]))
        physical_first = vec(gv.loc(component, gv.index(component, first)))
        physical_next = vec(gv.loc(component, gv.index(component, translated)))
        np.testing.assert_array_equal(vec(gv.iloc(component, gv.index(component, first))), vec(first))
        mapping_error = float(np.max(abs(physical_first - vec(first) / (2 * resolution))))
        translation_error = float(np.max(abs(physical_next - physical_first - [0.55, 0., 0.])))
        max_mapping_error = max(max_mapping_error, mapping_error, translation_error)
        assert mapping_error < 1e-14 and translation_error < 1e-14
        values = np.empty((nx, ny, len(iz), 3), complex)
        owned = np.empty((nx, ny, len(iz)), bool)
        for i, x in enumerate(ix):
            for j, y in enumerate(iy):
                for k, z in enumerate(iz):
                    position = mp.ivec(int(x), int(y), int(z))
                    owned[i, j, k] = gv.owns(position)
                    values[i, j, k] = [sim.structure.get_chi1inv(component, direction, position)
                                      for direction in directions]
        # Only a few checks use floating physical points; the full comparison above
        # uses integer-native access, independently of interpolation and Fourier DFT.
        point_errors = []
        for i, j, k in ((0, 0, 0), (pitch_cells // 2, ny // 2, len(iz) // 2),
                        (pitch_cells - 1, ny - 1, len(iz) - 1)):
            point = mp.vec(float(ix[i] / (2 * resolution)), float(iy[j] / (2 * resolution)), float(iz[k] / (2 * resolution)))
            interpolated = np.array([sim.structure.get_chi1inv(component, direction, point) for direction in directions])
            point_errors.append(float(np.max(abs(interpolated - values[i, j, k]))))
        assert max(point_errors) < 1e-12
        difference = abs(np.roll(values, -pitch_cells, axis=0) - values)
        # Native structure queries outside an owned Yee volume can return zero.
        # Those are not physical material samples and must not enter the test.
        compared = owned & np.roll(owned, -pitch_cells, axis=0)
        assert np.any(compared)
        summaries = []
        discrepancies = []
        for column, direction in enumerate(directions):
            unmasked_delta = difference[..., column]
            delta = np.where(compared, unmasked_delta, 0.0)
            worst = np.unravel_index(int(np.argmax(delta)), delta.shape)
            i, j, k = [int(value) for value in worst]
            shifted_i = (i + pitch_cells) % nx
            summaries.append(dict(direction=("x", "y", "z")[column],
                                  max_absolute_difference=float(delta.max()),
                                  rms_difference=float(np.sqrt(np.mean(delta[compared]**2))),
                                  entries_above_1e_minus_12=int(np.count_nonzero(delta > 1e-12)),
                                  exactly_unequal_entries=int(np.count_nonzero(delta)),
                                  unmasked_max_difference=float(unmasked_delta.max()),
                                  maximum_imaginary_part=float(abs(values[..., column].imag).max())))
            if delta.max() > 1e-12:
                discrepancies.append(dict(direction=("x", "y", "z")[column],
                    integer_position=[int(ix[i]), int(iy[j]), int(iz[k])],
                    physical_position=[float(ix[i] / (2 * resolution)), float(iy[j] / (2 * resolution)), float(iz[k] / (2 * resolution))],
                    translated_integer_position=[int(ix[shifted_i]), int(iy[j]), int(iz[k])],
                    original_inverse_epsilon=frozen.encode(values[i, j, k, column]),
                    translated_inverse_epsilon=frozen.encode(values[shifted_i, j, k, column]),
                    absolute_difference=float(delta[worst])))
        arrays[label + "_inverse_epsilon"] = values
        arrays[label + "_owned"] = owned
        arrays[label + "_compared"] = compared
        for axis, coordinates in zip(("ix", "iy", "iz"), (ix, iy, iz)):
            arrays[label + "_" + axis] = coordinates
        rows.append(dict(electric_row=label, sample_shape=list(values.shape),
            integer_yee_shift=integer_shift.tolist(), physical_yee_shift=vec(gv.yee_shift(component)).tolist(),
            physical_z_planes=(iz / (2 * resolution)).tolist(),
            ownership=dict(total_points=int(owned.size), owned_points=int(owned.sum()),
                           compared_pairs=int(compared.sum()), excluded_pairs=int(compared.size - compared.sum()),
                           first_point_owned=bool(owned[0, 0, 0]),
                           criterion="gv.owns is true at both native integer points in each periodic pair"),
            mapping=dict(integer_first=vec(first).tolist(), physical_first_from_grid_volume=physical_first.tolist(),
                         integer_period_shift=2 * pitch_cells, physical_period_shift_from_grid_volume=(physical_next - physical_first).tolist(),
                         max_coordinate_mapping_error=mapping_error, max_translation_mapping_error=translation_error,
                         integer_vs_physical_point_api_errors=point_errors),
            tensor_columns=summaries, worst_discrepancies=discrepancies))
    assert sim.fields.t == 0 and sim.meep_time() == 0
    row_max = max(item["max_absolute_difference"] for row in rows for item in row["tensor_columns"])
    diagonal_max = max(row["tensor_columns"][i]["max_absolute_difference"] for i, row in enumerate(rows))
    off_diagonal_max = max(item["max_absolute_difference"] for i, row in enumerate(rows)
                           for j, item in enumerate(row["tensor_columns"]) if i != j)
    arrays_path = folder / f"r{resolution}.npz"
    with arrays_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    record = dict(resolution=resolution, device=spec, settings=settings, input_kind=input_kind,
        input_sha256=inputs, nominal_cell=[*spec["period"], length], source_z=source_z, planned_monitor_z=monitor_z,
        grid_origin_integer=origin_integer.tolist(), grid_origin_physical=vec(gv.get_origin()).tolist(),
        pitch=0.55, pitch_cells=pitch_cells, physical_coordinate_formula="integer_coordinate/(2*resolution)",
        sampled_tensor="All nine native electric inverse-permittivity entries: Ex/Ey/Ez rows and x/y/z columns; each row at its own Yee locations.",
        sampled_planes="Full xy period without duplicated endpoints; nearest central z plane and three native planes around each slab face, separately for each E row.",
        periodic_comparison="Cyclic shift by exactly one pitch along x, at fixed integer y/z and unchanged row staggering; only pairs owned by gv.owns at both points are compared.",
        rows=rows, max_absolute_difference=row_max, diagonal_max_difference=diagonal_max,
        off_diagonal_max_difference=off_diagonal_max, max_coordinate_mapping_error=max_mapping_error,
        time_steps=int(sim.fields.t), simulation_time=sim.meep_time(), initialized_seconds=initialized_seconds,
        elapsed_seconds=time.perf_counter() - start, artifact=dict(path=arrays_path.name, sha256=digest(arrays_path)),
        source_sha256=SOURCE_HASH, frozen_driver_sha256=frozen.SOURCE_HASH, diffraction_sha256=frozen.DIFFRACTION_HASH,
        environment=dict(meep=mp.__version__, single_precision=mp.is_single_precision(), numpy=np.__version__,
                         python=sys.version, executable=sys.executable, cpu_affinity=sorted(os.sched_getaffinity(0)),
                         address_space_limit_bytes=2 * 1024**3,
                         peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        api_sources={str(path): digest(path) for path in (
            Path(mp.__file__), Path(mp.__file__).parent / "simulation.py",
            Path(sys.prefix) / "include/meep.hpp", Path(sys.prefix) / "include/meep/vec.hpp")})
    sim.reset_meep()
    write_json(folder / f"r{resolution}.json", record)
    print(json.dumps(dict(resolution=resolution, max_absolute_difference=row_max,
                          time_steps=0, elapsed_seconds=record["elapsed_seconds"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=(40, 60, 80))
    parser.add_argument("--output-dir", type=Path, default=BASE / "results/diffraction_material_periodicity")
    args = parser.parse_args()
    if args.case:
        case(args.case, args.output_dir)
        return
    if sorted(os.sched_getaffinity(0)) != [63]:
        raise RuntimeError("Run this bounded probe on CPU 63")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    record = dict(started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=SOURCE_HASH,
                  command=sys.argv, cases=[], executions=[], status="running", cpu_affinity=[63],
                  scope="Serial initialization only; no field stepping, Fourier projection, or full-volume export.",
                  limits=["Samples finite xy planes, not every z layer or a collocated tensor image.",
                          "get_chi1inv samples the native inverse-permittivity update tensor, not the scalar average returned by get_epsilon_point/get_array(Dielectric).",
                          "Serial initialization does not test MPI-dependent material/chunk construction.",
                          "Native queries outside gv.owns can return zero; only pairs with both points owned enter the material comparison. Raw unmasked samples and their maximum differences are retained.",
                          "A material mismatch is upstream of time stepping but does not by itself prove the cause or magnitude of observed scattering leakage.",
                          "Agreement on sampled planes cannot exclude an unsampled material or downstream stepping effect."])
    for resolution in (40, 60, 80):
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--case", str(resolution), "--output-dir", str(args.output_dir)]
        started = time.perf_counter()
        row = dict(resolution=resolution, command=command)
        try:
            with (args.output_dir / f"r{resolution}.log").open("x") as stream:
                completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
            row["returncode"] = completed.returncode
            if completed.returncode != 0:
                raise RuntimeError("Initialization/material probe failed; log preserved")
            data = json.loads((args.output_dir / f"r{resolution}.json").read_text())
            record["cases"].append(data)
        except Exception as error:
            row["error"] = repr(error)
        row["wall_seconds"] = time.perf_counter() - started
        record["executions"].append(row)
        print(json.dumps(row), flush=True)
        if row.get("error"):
            break
    record["status"] = "complete" if len(record["cases"]) == 3 else "failed_probe_retained"
    record["source_hash_unchanged"] = SOURCE_HASH == digest(Path(__file__).resolve())
    write_json(args.output_dir / "receipt.json", record)
    if record["status"] != "complete" or not record["source_hash_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
