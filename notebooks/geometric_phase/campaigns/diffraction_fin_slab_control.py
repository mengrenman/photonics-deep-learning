"""Bounded 1D homogeneous calibration at the fin permittivity and height.

The slab is transversely uniform, so normal-incidence Maxwell equations reduce
exactly to Ex/Hy in 1D. This does not reduce or establish convergence of fins.
Run on CPU 63 in the serial Meep environment with one numerical thread.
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
CASES = {
    "r40": (40, 0.4), "r60": (60, 0.4), "r80": (80, 0.4), "r160": (160, 0.4),
    "r80_padding040625": (80, 0.40625), "r80_padding04125": (80, 0.4125),
}
WINDOWS = [40.0, 80.0]
TARGETS = dict(complex_amplitude=0.002, phase_rad=0.01, phase_minimum_power=0.001,
               window_amplitude=0.0002)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def case(tag, output):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    import meep as mp
    import numpy as np
    sys.path.insert(0, str(SNAPSHOT))
    import fdtd_diffraction as frozen
    if sorted(os.sched_getaffinity(0)) != [63] or mp.count_processors() != 1 or mp.is_single_precision():
        raise RuntimeError("Use serial double-precision Meep on CPU 63")
    mp.verbosity(0)
    epsilon, height = 6.25, 0.43
    resolution, padding = CASES[tag]
    spec = dict(name="fin_material_homogeneous_slab", period=[2.2, 0.55], height=height,
                blocks=[dict(size=[2.2, 0.55, height], center=[0., 0., 0.], angle_deg=0.,
                             epsilon=epsilon, infinite_xy=True)])
    settings = dict(frozen.DEFAULTS, resolution=resolution, padding=padding, frequency_width=0.2)
    frozen.validate(spec, settings, WINDOWS)
    source_paths = [Path(__file__).resolve(), Path(frozen.__file__), Path(frozen.df.__file__)]
    sources = {str(path.relative_to(BASE)): digest(path) for path in source_paths}
    input_paths = [BASE / "campaigns/diffraction_slab_control.py", BASE / "results/diffraction_slab_control.json"]
    inputs = {str(path.relative_to(BASE)): digest(path) for path in input_paths}
    started = time.perf_counter()
    reference, reference_seconds = frozen.empty_reference(spec, settings, WINDOWS)
    length, positions, source_z = frozen.layout(spec, settings)
    frequency = 1 / settings["wavelength"]
    sim = mp.Simulation(cell_size=mp.Vector3(z=length), dimensions=1,
        resolution=resolution, Courant=settings["courant"], k_point=mp.Vector3(), eps_averaging=True,
        boundary_layers=[mp.PML(settings["pml"], direction=mp.Z)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, mp.inf, height), center=mp.Vector3(),
                           material=mp.Medium(epsilon=epsilon))],
        sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency * settings["frequency_width"]),
                           component=mp.Ex, center=mp.Vector3(z=source_z))])
    planes, fluxes = [], []
    for z in positions:
        planes.append(sim.add_dft_fields(list(frozen.COMPONENTS), frequency, 0, 1,
            center=mp.Vector3(z=z), size=mp.Vector3(), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1,
            mp.FluxRegion(center=mp.Vector3(z=z), direction=mp.Z), decimation_factor=1))

    def collect(window):
        raw, metadata = [], []
        for monitor, z in zip(planes, positions):
            meta = sim.get_array_metadata(dft_cell=monitor)
            if len(meta.z) != 1 or not np.isclose(meta.z[0], z, rtol=0, atol=1e-12):
                raise ValueError("Actual plane differs from the face-phase convention")
            raw.append([np.sum(meta.w * sim.get_dft_array(monitor, c, 0)) / np.sum(meta.w)
                        for c in frozen.COMPONENTS])
            metadata.append(dict(z=np.asarray(meta.z).tolist(), weight_sum=float(np.sum(meta.w))))
        raw = np.asarray(raw)
        fields = np.stack((raw, raw[:, [1, 0, 3, 2]] * [-1, 1, -1, 1]), axis=-1)
        return dict(after_sources=window, fields=fields,
                    net_flux=np.asarray([mp.get_fluxes(f)[0] for f in fluxes]) * np.prod(spec["period"]),
                    final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt,
                    grid_origin_z=sim.fields.gv.get_origin().z(), plane_metadata=metadata)

    actual_started = time.perf_counter()
    actual = frozen.checkpoint_run(sim, WINDOWS, collect)
    actual_seconds = time.perf_counter() - actual_started
    sim.reset_meep()
    # Fresnel multiple-reflection sum for exp(-i omega t), referenced to faces.
    index = np.sqrt(epsilon)
    r01 = (1 - index) / (1 + index)
    propagation = np.exp(2j * np.pi * index * height / settings["wavelength"])
    denominator = 1 - r01**2 * propagation**2
    exact_r = r01 * (1 - propagation**2) / denominator * np.diag([1., -1.])
    exact_t = (1 - r01**2) * propagation / denominator * np.eye(2)
    assert np.max(abs(exact_r.conj().T @ exact_r + exact_t.conj().T @ exact_t - np.eye(2))) < 1e-14
    orders = frozen.df.propagating_orders(spec["period"], settings["wavelength"])
    zero = next(i for i, order in enumerate(orders) if order.mx == order.my == 0)
    exact = np.stack((exact_r, exact_t))
    phase_mask = abs(exact)**2 >= TARGETS["phase_minimum_power"]
    checkpoints, measured = [], []
    for row, ref in zip(actual, reference):
        assert row["time_steps"] == ref["time_steps"]
        coeff = np.zeros((2, len(orders), 4, 2), complex)
        coeff[:, zero] = row["fields"]
        r, t = frozen.df.face_scattering(coeff[0], coeff[1], ref["fields"], orders, height, settings["gap"])
        values = np.stack((r[zero], t[zero]))
        measured.append(values)
        errors = abs(values - exact)
        phase_error = float(np.max(abs(np.angle(values[phase_mask] * exact[phase_mask].conj()))))
        flux_r = float(1 - row["net_flux"][0] / ref["flux"][0])
        flux_t = float(row["net_flux"][1] / ref["flux"][1])
        power_r, power_t = float(abs(r[zero, 0, 0])**2), float(abs(t[zero, 0, 0])**2)
        checkpoints.append(dict(after_sources=row["after_sources"],
            zero_order_reflection=frozen.encode(r[zero]), zero_order_transmission=frozen.encode(t[zero]),
            all_order_reflection=frozen.encode(r), all_order_transmission=frozen.encode(t),
            device_fields=frozen.encode(row["fields"]), reference_fields=frozen.encode(ref["fields"]),
            device_net_flux=row["net_flux"].tolist(), reference_flux=ref["flux"].tolist(),
            max_reflection_error=float(errors[0].max()), max_transmission_error=float(errors[1].max()),
            max_complex_amplitude_error=float(errors.max()), max_phase_error_rad=phase_error,
            phase_mask=phase_mask.tolist(),
            amplitude_target_passed=bool(errors.max() <= TARGETS["complex_amplitude"]),
            phase_target_passed=phase_error <= TARGETS["phase_rad"],
            power_reflection=power_r, power_transmission=power_t,
            flux_reflection=flux_r, flux_transmission=flux_t,
            max_flux_amplitude_difference=max(abs(power_r-flux_r), abs(power_t-flux_t)),
            lossless_matrix_defect=float(np.linalg.norm(r[zero].conj().T @ r[zero] + t[zero].conj().T @ t[zero]-np.eye(2), 2)),
            time_record={key: row[key] for key in ("final_time", "time_steps", "dt")},
            grid_origin_z=row["grid_origin_z"], plane_metadata=row["plane_metadata"]))
    window_change = float(np.max(abs(measured[1] - measured[0])))
    assert sources == {str(path.relative_to(BASE)): digest(path) for path in source_paths}
    assert inputs == {str(path.relative_to(BASE)): digest(path) for path in input_paths}
    record = dict(tag=tag, device=spec, settings=settings, recording_windows=WINDOWS,
        orders=[order._asdict() for order in orders], zero_order_index=zero,
        exact_reflection=frozen.encode(exact_r), exact_transmission=frozen.encode(exact_t),
        checkpoints=checkpoints, window_max_complex_change=window_change,
        window_target_passed=window_change <= TARGETS["window_amplitude"],
        layout=dict(nominal_z_length=length, monitor_z=positions, source_z=source_z),
        timings=dict(reference_seconds=reference_seconds, device_seconds=actual_seconds,
                     elapsed_seconds=time.perf_counter()-started),
        source_sha256=sources, historical_reduction_evidence_sha256=inputs,
        environment=dict(meep=mp.__version__, single_precision=mp.is_single_precision(), numpy=np.__version__,
            python=sys.version, executable=sys.executable, cpu_affinity=sorted(os.sched_getaffinity(0)),
            address_space_limit_bytes=2*1024**3,
            peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        phase_reference="Physical slab faces with exp(-i omega t); reflection basis(x,-y), transmission(x,y).")
    write_json(output, record)


def summarize(cases):
    import numpy as np
    def matrix(row):
        checkpoint = row["checkpoints"][-1]
        value = np.asarray([checkpoint["zero_order_reflection"], checkpoint["zero_order_transmission"]])
        return value[..., 0] + 1j * value[..., 1]
    rows = {row["tag"]: row for row in cases}
    summary = []
    for tag, row in rows.items():
        last = row["checkpoints"][-1]
        item = dict(tag=tag, max_complex_amplitude_error=last["max_complex_amplitude_error"],
                    max_phase_error_rad=last["max_phase_error_rad"], window_max_complex_change=row["window_max_complex_change"])
        if tag.startswith("r80_padding"):
            item["max_complex_change_from_r80_padding04"] = float(np.max(abs(matrix(row)-matrix(rows["r80"]))))
        summary.append(item)
    refinement = []
    for previous, current in zip(("r40", "r60", "r80"), ("r60", "r80", "r160")):
        a, b = rows[previous], rows[current]
        refinement.append(dict(previous=previous, current=current,
            max_complex_change=float(np.max(abs(matrix(b)-matrix(a)))),
            observed_analytic_error_order=float(np.log(a["checkpoints"][-1]["max_complex_amplitude_error"] / b["checkpoints"][-1]["max_complex_amplitude_error"])
                                               / np.log(b["settings"]["resolution"] / a["settings"]["resolution"]))))
    return dict(final_window_cases=summary, refinement_comparisons=refinement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES))
    parser.add_argument("--output-dir", type=Path, default=BASE / "results/diffraction_fin_slab_control")
    args = parser.parse_args()
    if sorted(os.sched_getaffinity(0)) != [63]:
        raise RuntimeError("Run the bounded campaign on CPU 63")
    if args.case:
        case(args.case, args.output_dir / f"{args.case}.json")
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    record = dict(started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=SOURCE_HASH,
        command=sys.argv, targets=TARGETS, planned_cases=CASES, cases=[], executions=[],
        scope="Exact homogeneous normal-incidence 1D reduction at epsilon 6.25 and height 0.43; no patterned or 3D simulation.",
        limits=["Earlier 1D/3D agreement was checked for epsilon 2.25 and height 0.2; no new full 3D run validates this changed geometry.",
                "A uniform slab has no transverse corners, coupling, or diffraction. Its convergence cannot establish patterned-fin convergence.",
                "This probes longitudinal grid refinement and two padding/grid-registration changes with matched empty references.",
                "Small window or flux changes cannot substitute for agreement with analytic complex amplitudes."])
    for tag in CASES:
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--case", tag, "--output-dir", str(args.output_dir)]
        execution = dict(tag=tag, command=command)
        started = time.perf_counter()
        try:
            with (args.output_dir / f"{tag}.log").open("x") as stream:
                completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
            execution["returncode"] = completed.returncode
            if completed.returncode:
                raise RuntimeError("Homogeneous control failed; log retained")
            record["cases"].append(json.loads((args.output_dir / f"{tag}.json").read_text()))
        except Exception as error:
            execution["error"] = repr(error)
        execution["wall_seconds"] = time.perf_counter()-started
        record["executions"].append(execution)
        print(json.dumps(execution), flush=True)
        if execution.get("error"):
            break
    record["status"] = "complete" if len(record["cases"]) == len(CASES) else "failed_case_retained"
    if record["status"] == "complete":
        record["summary"] = summarize(record["cases"])
    record["source_hash_unchanged"] = SOURCE_HASH == digest(Path(__file__).resolve())
    write_json(args.output_dir / "receipt.json", record)
    if record["status"] != "complete" or not record["source_hash_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
