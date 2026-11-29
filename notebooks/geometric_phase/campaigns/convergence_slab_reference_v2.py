"""Version 2 exact-1D slab reference with matched explicit PML settings.

This is the transversely uniform epsilon=2.25, height=0.2 control. It does not
reduce a fin or establish patterned-device convergence. No imported numerical
source is modified. Each child has a 2 GiB address-space cap and 120 s timeout.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "campaigns/snapshots/diffraction_v3/fdtd_diffraction.py").is_file())
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
GAPS, WINDOWS = [0.6, 0.8, 1.0], [80.0, 160.0]
LAYOUT_GAP = 1.0
SETTING_DEFAULTS = dict(wavelength=1., pml=2., padding=.6, courant=.5,
                        frequency_width=.05, pml_reflection=1e-30)
TARGETS = dict(complex_amplitude=0.002, phase_rad=0.01, phase_minimum_power=0.001,
               exact_reduction_absolute=2e-12)


def analytic_slab(epsilon=2.25, height=0.2, wavelength=1.0):
    """Independent Fresnel sum, with physical-face phases and RH outputs."""
    import numpy as np
    if not np.isfinite([epsilon, height, wavelength]).all() or epsilon < 1 or min(height, wavelength) <= 0:
        raise ValueError("Use finite epsilon>=1 and positive height/wavelength")
    n = np.sqrt(epsilon)
    r01 = (1-n)/(1+n)
    propagation = np.exp(2j*np.pi*n*height/wavelength)
    denominator = 1-r01**2*propagation**2
    return (r01*(1-propagation**2)/denominator*np.diag([1., -1.]),
            (1-r01**2)*propagation/denominator*np.eye(2))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _load_driver(path):
    spec = importlib.util.spec_from_file_location("_slab_convergence_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_slab_simulation(driver, spec, settings):
    """Construct the actual homogeneous reduction using the driver's PML factory."""
    import meep as mp
    fixed = driver.layout(spec, settings, LAYOUT_GAP)
    frequency = 1/settings["wavelength"]
    return mp.Simulation(cell_size=mp.Vector3(z=fixed["nominal_cell"][2]), dimensions=1,
        resolution=settings["resolution"], Courant=settings["courant"], k_point=mp.Vector3(), eps_averaging=True,
        boundary_layers=driver.boundary_layers(settings),
        geometry=[mp.Block(size=mp.Vector3(mp.inf, mp.inf, spec["height"]), center=mp.Vector3(),
                           material=mp.Medium(epsilon=spec["blocks"][0]["epsilon"]))],
        sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency*settings["frequency_width"]),
                           component=mp.Ex, center=mp.Vector3(z=fixed["source_z"]))])


def run_case(resolution, driver_path, folder, options=None, windows=None):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2*1024**3, 2*1024**3))
    import meep as mp
    import numpy as np
    if mp.count_processors() != 1 or mp.is_single_precision():
        raise ValueError("Use serial double-precision Meep for the homogeneous reduction")
    driver = _load_driver(driver_path)
    mp.verbosity(0)
    settings = dict(driver.DEFAULTS, **(SETTING_DEFAULTS if options is None else options))
    settings["resolution"] = resolution
    windows = list(WINDOWS if windows is None else windows)
    spec = driver.device("slab")
    driver.validate(spec, settings, windows, GAPS, LAYOUT_GAP)
    output = folder/f"r{resolution}.json"
    parts = driver.prepare_output(output)
    orders = driver.df.propagating_orders(spec["period"], settings["wavelength"])
    zero = next(i for i, order in enumerate(orders) if order.mx == order.my == 0)
    source_hashes = dict(driver.SOURCE_HASHES, **{str(Path(__file__).resolve()): SOURCE_HASH})
    started = time.perf_counter()
    reference, artifacts, reference_execution = driver._measure(
        spec, settings, windows, GAPS, LAYOUT_GAP, orders, parts, empty=True, capture=True)
    fixed = driver.layout(spec, settings, LAYOUT_GAP)
    frequency = 1/settings["wavelength"]
    sim = make_slab_simulation(driver, spec, settings)
    positions = driver.plane_positions(spec["height"], GAPS)
    monitors, fluxes = [], []
    for z in np.asarray(positions).ravel():
        monitors.append(sim.add_dft_fields(list(driver.base.COMPONENTS), frequency, 0, 1,
            center=mp.Vector3(z=z), size=mp.Vector3(), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1,
            mp.FluxRegion(center=mp.Vector3(z=z), direction=mp.Z), decimation_factor=1))

    def collect(window):
        fields, arrays, metadata = [], {}, []
        for i, (monitor, z) in enumerate(zip(monitors, np.asarray(positions).ravel())):
            meta = sim.get_array_metadata(dft_cell=monitor)
            if len(meta.z) != 1 or not np.isclose(meta.z[0], z, rtol=0, atol=1e-12):
                raise ValueError("Actual slab plane differs from the declared face convention")
            raw = np.array([np.sum(meta.w*sim.get_dft_array(monitor, c, 0))/np.sum(meta.w)
                            for c in driver.base.COMPONENTS])
            fields.append(raw)
            arrays[f"plane{i}_fields"] = raw
            for axis in ("x", "y", "z", "w"):
                arrays[f"plane{i}_{axis}"] = np.asarray(getattr(meta, axis))
            metadata.append(dict(z=np.asarray(meta.z).tolist(), weight_sum=float(np.sum(meta.w))))
        fields = np.asarray(fields).reshape(len(GAPS), 2, 4)
        fields = np.stack((fields, fields[:, :, [1, 0, 3, 2]]*[-1, 1, -1, 1]), axis=-1)
        row = dict(after_sources=window, fields=fields,
            net_flux=np.asarray([mp.get_fluxes(f)[0] for f in fluxes]).reshape(len(GAPS), 2)*np.prod(spec["period"]),
            final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt,
            native_grid_origin_z=sim.fields.gv.get_origin().z(), plane_metadata=metadata)
        artifacts.append(driver.publish_part(parts, f"homogeneous_1d_window{window:.17g}",
            dict(kind="homogeneous_1d", input=None, device=spec, settings=settings, layout=fixed,
                 monitor_gaps=GAPS, source_sha256=source_hashes, derived_second_input="Ey/-Hx by isotropy", **row), arrays))
        return row

    actual_started = time.perf_counter()
    try:
        actual = driver.base.checkpoint_run(sim, windows, collect)
    finally:
        sim.reset_meep()
    actual_seconds = time.perf_counter()-actual_started
    columns = [[], []]
    for row in actual:
        coefficients = np.zeros((len(GAPS), 2, len(orders), 4, 2), complex)
        coefficients[:, :, zero] = row["fields"]
        for j in (0, 1):
            columns[j].append(dict(fields=coefficients[..., j], net_flux=row["net_flux"],
                **{key: row[key] for key in ("final_time", "time_steps", "dt")}))
    checkpoints = driver.combine_checkpoints(spec, settings, windows, GAPS, orders, reference, columns)
    exact_r, exact_t = analytic_slab(spec["blocks"][0]["epsilon"], spec["height"], settings["wavelength"])
    exact = np.stack((exact_r, exact_t))
    mask = abs(exact)**2 >= TARGETS["phase_minimum_power"]
    for checkpoint in checkpoints:
        for plane in checkpoint["planes"]:
            measured = np.stack((plane["reflection"][zero], plane["transmission"][zero]))
            amplitude = float(np.max(abs(measured-exact)))
            phase = float(np.max(abs(np.angle(measured[mask]*exact[mask].conj()))))
            plane["fresnel_comparison"] = dict(max_complex_amplitude_error=amplitude, max_phase_error_rad=phase,
                amplitude_target_passed=amplitude <= TARGETS["complex_amplitude"], phase_target_passed=phase <= TARGETS["phase_rad"],
                phase_mask=mask.tolist())
    if source_hashes != {path: digest(path) for path in source_hashes}:
        raise RuntimeError("An imported numerical source changed")
    record = dict(schema_version=1, device=spec, settings=settings, recording_windows=windows,
        monitor_gaps=GAPS, layout=fixed, orders=[order._asdict() for order in orders], zero_order_index=zero,
        checkpoints=checkpoints, exact_reflection=exact_r, exact_transmission=exact_t, targets=TARGETS,
        partial_directory=parts.name, checkpoint_artifacts=artifacts,
        timings=dict(reference_seconds=reference_execution["seconds"], device_seconds=actual_seconds,
                     elapsed_seconds=time.perf_counter()-started),
        actual_1d_metadata=[{key: row[key] for key in ("after_sources", "native_grid_origin_z", "plane_metadata")} for row in actual],
        provenance=dict(driver_sha256=SOURCE_HASH, convergence_driver_sha256=driver.SOURCE_HASH,
            source_sha256=source_hashes, meep=mp.__version__, python=sys.version, numpy=np.__version__,
            executable=sys.executable, cpu_affinity=sorted(os.sched_getaffinity(0)),
            address_space_limit_bytes=2*1024**3, peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            exact_reduction="Uniform scalar slab: one Ex/Hy simulation; Ey/-Hx from rotational symmetry. No patterned geometry is reduced.",
            pml_consistency="Reference and actual slab use the same explicit boundary_layers(settings) factory and R_asymptotic input.",
            phase_reference="Frozen continuum face_scattering at every paired plane; reflection basis(x,-y), transmission(x,y)."))
    write_json(output, driver._json_value(record))


def compare_three_d(reference, three_d):
    """Read-only absolute comparison, requiring identical physical settings."""
    import numpy as np
    for key in ("device", "settings", "recording_windows", "monitor_gaps", "layout", "orders"):
        if reference[key] != three_d[key]:
            raise ValueError(f"1D/3D control mismatch: {key}")
    errors = []
    for one, three in zip(reference["checkpoints"], three_d["checkpoints"]):
        for a, b in zip(one["planes"], three["planes"]):
            values = {}
            for key in ("reflection", "transmission", "coefficients", "reference_fields", "reference_flux", "device_net_flux"):
                av, bv = np.asarray(a[key]), np.asarray(b[key])
                if key in ("reflection", "transmission", "coefficients", "reference_fields"):
                    av, bv = av[..., 0]+1j*av[..., 1], bv[..., 0]+1j*bv[..., 1]
                values[key] = float(np.max(abs(av-bv)))
            errors.append(dict(window=one["after_sources"], gap=a["gap"], errors=values,
                               passed=max(values.values()) <= TARGETS["exact_reduction_absolute"]))
    return dict(absolute_tolerance=TARGETS["exact_reduction_absolute"], comparisons=errors,
                passed=all(row["passed"] for row in errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, default=ROOT/"fdtd_convergence_v2.py")
    parser.add_argument("--resolution", type=int, choices=(40, 80))
    parser.add_argument("--output-dir", type=Path, default=ROOT/"results/convergence_slab_reference_v2")
    parser.add_argument("--three-d-r40", type=Path)
    for key, default in SETTING_DEFAULTS.items():
        parser.add_argument("--"+key.replace("_", "-"), type=float, default=default)
    parser.add_argument("--windows", type=float, nargs="+", default=WINDOWS)
    args = parser.parse_args()
    options = {key: getattr(args, key) for key in SETTING_DEFAULTS}
    if args.resolution:
        run_case(args.resolution, args.driver.resolve(), args.output_dir, options, args.windows)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    receipt = dict(started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=SOURCE_HASH,
        convergence_driver_sha256=digest(args.driver), command=sys.argv, cpu_affinity=sorted(os.sched_getaffinity(0)),
        settings=options, recording_windows=args.windows,
        cases=[], executions=[], scope="Exact homogeneous 1D calibration; no new full 3D or patterned simulation.")
    for resolution in (40, 80):
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--resolution", str(resolution),
                   "--driver", str(args.driver.resolve()), "--output-dir", str(args.output_dir)]
        command += ["--"+key.replace("_", "-")+"="+str(value) for key, value in options.items()]
        command += ["--windows", *map(str, args.windows)]
        row, started = dict(resolution=resolution, command=command), time.perf_counter()
        try:
            with (args.output_dir/f"r{resolution}.log").open("x") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
            row["returncode"] = result.returncode
            if result.returncode:
                raise RuntimeError("Slab reference failed; partial evidence retained")
            receipt["cases"].append(json.loads((args.output_dir/f"r{resolution}.json").read_text()))
        except Exception as error:
            row["error"] = repr(error)
        row["wall_seconds"] = time.perf_counter()-started
        receipt["executions"].append(row)
        print(json.dumps(row), flush=True)
        if row.get("error"):
            break
    receipt["status"] = "complete" if len(receipt["cases"]) == 2 else "failed_case_retained"
    if receipt["status"] == "complete":
        receipt["r80_targets_passed_at_all_planes_windows"] = all(
            p["fresnel_comparison"]["amplitude_target_passed"] and p["fresnel_comparison"]["phase_target_passed"]
            for c in receipt["cases"][1]["checkpoints"] for p in c["planes"])
        if args.three_d_r40:
            receipt["three_d_input_sha256"] = digest(args.three_d_r40)
            receipt["one_d_three_d_comparison"] = compare_three_d(receipt["cases"][0], json.loads(args.three_d_r40.read_text()))
    receipt["sources_unchanged"] = digest(Path(__file__).resolve()) == SOURCE_HASH and digest(args.driver) == receipt["convergence_driver_sha256"]
    write_json(args.output_dir/"receipt.json", receipt)
    if receipt["status"] != "complete" or not receipt["sources_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
