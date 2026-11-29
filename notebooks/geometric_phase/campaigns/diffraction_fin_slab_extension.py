"""Preserved r240 slab extension and native longitudinal-grid inspection.

The earlier slab source and receipts remain unchanged. Each child uses CPU 63,
a 2 GiB address-space cap, and a 120-second parent timeout. Grid inspection
initializes only; it does not step fields or run a three-dimensional problem.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


BASE = Path(__file__).resolve().parents[1]
CONTROL = BASE / "campaigns/diffraction_fin_slab_control.py"
CONTROL_HASH = "1f2cb03fc3c0d45ff03a9a1643f191145fe5ffb03addddb63dcc8f8e495e0703"
BASELINE = BASE / "results/diffraction_fin_slab_control"
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
GRID_CASES = {
    "grid_padding04": "r80", "grid_padding040625": "r80_padding040625",
    "grid_padding04125": "r80_padding04125",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def r240_case(folder):
    if digest(CONTROL) != CONTROL_HASH:
        raise RuntimeError("The original homogeneous control source changed")
    spec = importlib.util.spec_from_file_location("original_fin_slab_control", CONTROL)
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    # Reuse the unchanged integrator with one explicit additional input.
    control.CASES["r240"] = (240, 0.4)
    records = []
    control.write_json = lambda path, value: records.append((path, value))
    control.case("r240", folder / "r240.json")
    assert len(records) == 1
    path, record = records[0]
    record["extension_provenance"] = dict(source_sha256=SOURCE_HASH,
        original_control_sha256=CONTROL_HASH, original_receipt_sha256=digest(BASELINE / "receipt.json"),
        method="The unchanged original case function is called with the additional input resolution 240 and padding 0.4; no prior source or record is edited.")
    assert digest(CONTROL) == CONTROL_HASH
    write_json(path, record)


def grid_case(tag, folder):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    import meep as mp
    import numpy as np
    sys.path.insert(0, str(BASE / "campaigns/snapshots/diffraction_v3"))
    import fdtd_diffraction as frozen
    if mp.count_processors() != 1 or mp.is_single_precision():
        raise RuntimeError("Use serial double-precision Meep")
    mp.verbosity(0)
    input_path = BASELINE / f"{GRID_CASES[tag]}.json"
    baseline = json.loads(input_path.read_text())
    device, settings = baseline["device"], baseline["settings"]
    resolution = settings["resolution"]
    length, monitor_z, source_z = frozen.layout(device, settings)
    frequency = 1 / settings["wavelength"]
    started = time.perf_counter()
    sim = mp.Simulation(cell_size=mp.Vector3(z=length), dimensions=1,
        resolution=resolution, Courant=settings["courant"], k_point=mp.Vector3(), eps_averaging=True,
        geometry=[mp.Block(size=mp.Vector3(mp.inf, mp.inf, device["height"]), center=mp.Vector3(),
                           material=mp.Medium(epsilon=device["blocks"][0]["epsilon"]))],
        boundary_layers=[mp.PML(settings["pml"], direction=mp.Z)],
        sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency*settings["frequency_width"]),
                           component=mp.Ex, center=mp.Vector3(z=source_z))])
    sim.init_sim()
    gv = sim.fields.gv
    indices, integer_z, physical_z, inverse_epsilon = [], [], [], []
    for index in range(gv.ntot()):
        integer = gv.iloc(mp.Ex, index)
        position = gv.loc(mp.Ex, index)
        if gv.owns(integer) and abs(position.z()) <= 0.3 + 1e-14:
            assert gv.index(mp.Ex, integer) == index
            indices.append(index)
            integer_z.append(integer.z())
            physical_z.append(position.z())
            inverse_epsilon.append(complex(sim.structure.get_chi1inv(mp.Ex, mp.X, integer)))
    assert len(physical_z) > 40
    integer_z, physical_z = np.asarray(integer_z), np.asarray(physical_z)
    inverse_epsilon = np.asarray(inverse_epsilon)
    np.testing.assert_allclose(physical_z, integer_z/(2*resolution), rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.diff(physical_z), 1/resolution, rtol=0, atol=1e-14)
    centered_offset = physical_z*resolution - np.round(physical_z*resolution)
    assert sim.fields.t == 0 and sim.meep_time() == 0
    record = dict(tag=tag, device=device, settings=settings,
        input_sha256={str(input_path.relative_to(BASE)): digest(input_path)},
        nominal_z_length=length, grid_origin_z=gv.get_origin().z(), grid_nz=gv.nz(), grid_ntot=gv.ntot(),
        native_ex_integer_shift_z=gv.iyee_shift(mp.Ex).z(), native_ex_physical_shift_z=gv.yee_shift(mp.Ex).z(),
        sampled_interval=[-0.3, 0.3], native_indices=indices,
        native_ex_integer_z=integer_z.tolist(), native_ex_physical_z=physical_z.tolist(),
        inverse_epsilon_xx=frozen.encode(inverse_epsilon),
        coordinate_mapping_max_error=float(np.max(abs(physical_z-integer_z/(2*resolution)))),
        centered_modulo_one_grid_cell_offsets=centered_offset.tolist(),
        centered_modulo_offset_unique_rounded_12_decimals=np.unique(np.round(centered_offset, 12)).tolist(),
        max_distance_from_integer_grid_multiple=float(np.max(abs(centered_offset))),
        source_z=source_z, planned_monitor_z=monitor_z,
        time_steps=int(sim.fields.t), simulation_time=sim.meep_time(), elapsed_seconds=time.perf_counter()-started,
        source_sha256=SOURCE_HASH, frozen_driver_sha256=frozen.SOURCE_HASH,
        environment=dict(meep=mp.__version__, numpy=np.__version__, python=sys.version,
            executable=sys.executable, single_precision=mp.is_single_precision(),
            cpu_affinity=sorted(os.sched_getaffinity(0)), address_space_limit_bytes=2*1024**3,
            peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        api_source_sha256={str(path): digest(path) for path in (
            Path(mp.__file__), Path(sys.prefix)/"include/meep/vec.hpp")})
    sim.reset_meep()
    write_json(folder / f"{tag}.json", record)


def comparison(records):
    import numpy as np
    slab = records["r240"]
    earlier = json.loads((BASELINE / "r160.json").read_text())
    def scattering(record):
        final = record["checkpoints"][-1]
        values = np.asarray([final["zero_order_reflection"], final["zero_order_transmission"]])
        return values[..., 0] + 1j*values[..., 1]
    final = slab["checkpoints"][-1]
    grid_baseline = records["grid_padding04"]
    grid_comparisons = []
    for tag in GRID_CASES:
        row = records[tag]
        integer_match = row["native_ex_integer_z"] == grid_baseline["native_ex_integer_z"]
        grid_comparisons.append(dict(tag=tag,
            native_integer_coordinate_sets_equal=integer_match,
            max_native_physical_coordinate_difference=(float(np.max(abs(np.asarray(row["native_ex_physical_z"])-grid_baseline["native_ex_physical_z"]))) if integer_match else None),
            max_inverse_epsilon_difference=(float(np.max(abs(np.asarray(row["inverse_epsilon_xx"])-grid_baseline["inverse_epsilon_xx"]))) if integer_match else None),
            centered_modulo_offset_unique_rounded_12_decimals=row["centered_modulo_offset_unique_rounded_12_decimals"]))
    return dict(r240_max_complex_amplitude_error=final["max_complex_amplitude_error"],
        r240_max_phase_error_rad=final["max_phase_error_rad"],
        r240_amplitude_target_passed=final["amplitude_target_passed"],
        r240_phase_target_passed=final["phase_target_passed"],
        r240_window_max_complex_change=slab["window_max_complex_change"],
        max_complex_change_r160_to_r240=float(np.max(abs(scattering(slab)-scattering(earlier)))),
        r160_input_sha256=digest(BASELINE/"r160.json"), grid_comparisons=grid_comparisons,
        grid_interpretation="The sampled interior native Ex coordinates and inverse-permittivity entries are compared directly. Changing nominal cell length or boundary origin does not imply changing the physical interior Yee registration.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("r240", *GRID_CASES))
    parser.add_argument("--output-dir", type=Path, default=BASE/"results/diffraction_fin_slab_extension")
    args = parser.parse_args()
    if sorted(os.sched_getaffinity(0)) != [63]:
        raise RuntimeError("Run this bounded control on CPU 63")
    if args.case:
        if args.case == "r240":
            r240_case(args.output_dir)
        else:
            grid_case(args.case, args.output_dir)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    receipt = dict(started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=SOURCE_HASH,
        original_control_sha256=CONTROL_HASH, original_receipt_sha256=digest(BASELINE/"receipt.json"),
        command=sys.argv, cases={}, executions=[],
        limits=["The r240 result is a homogeneous 1D control, not a patterned-fin convergence certificate.",
                "Native-coordinate inspection samples Ex points in z=[-0.3,0.3] at r80 only, for the three preserved padding layouts.",
                "The three coordinate probes initialize only; r240 alone performs time stepping."])
    for tag in ("r240", *GRID_CASES):
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--case", tag, "--output-dir", str(args.output_dir)]
        row = dict(tag=tag, command=command)
        started = time.perf_counter()
        try:
            with (args.output_dir/f"{tag}.log").open("x") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
            row["returncode"] = result.returncode
            if result.returncode:
                raise RuntimeError("Extension case failed; log retained")
            receipt["cases"][tag] = json.loads((args.output_dir/f"{tag}.json").read_text())
        except Exception as error:
            row["error"] = repr(error)
        row["wall_seconds"] = time.perf_counter()-started
        receipt["executions"].append(row)
        print(json.dumps(row), flush=True)
        if row.get("error"):
            break
    receipt["status"] = "complete" if len(receipt["cases"]) == 4 else "failed_case_retained"
    if receipt["status"] == "complete":
        receipt["comparison"] = comparison(receipt["cases"])
    receipt["sources_unchanged"] = digest(CONTROL) == CONTROL_HASH and digest(Path(__file__).resolve()) == SOURCE_HASH
    write_json(args.output_dir/"receipt.json", receipt)
    if receipt["status"] != "complete" or not receipt["sources_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
