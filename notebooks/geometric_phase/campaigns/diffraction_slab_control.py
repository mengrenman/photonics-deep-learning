"""Bounded exact-1D calibration for the notebook-05 homogeneous slab.

Normal incidence and transverse invariance reduce this particular 3D Maxwell
problem exactly to Ex/Hy in one spatial dimension. The Ey/-Hx channel follows
by rotational symmetry. First compare absolute fields, flux, and complex R/T
against the preserved full-3D resolutions 20 and 40; only then refine the 1D
grid against the analytic Fresnel slab. No patterned device is reduced to 1D.

Run in photonics-meep, pinned to CPU 32 with one BLAS thread. Output creation
is exclusive. Existing numerical modules and simulation records are untouched.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import meep as mp
import numpy as np


BASE = Path(__file__).resolve().parents[1]
SNAPSHOT = BASE / "campaigns/snapshots/diffraction_v2"
sys.path.insert(0, str(SNAPSHOT))
import fdtd_diffraction as frozen

df = frozen.df
SOURCE_PATHS = [Path(__file__).resolve(), Path(frozen.__file__).resolve(), Path(df.__file__).resolve()]
SOURCE_HASHES = {str(path.relative_to(BASE)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in SOURCE_PATHS}
RESOLUTIONS = (20, 40, 80, 160, 240)
WINDOWS = [40.0]
TARGETS = dict(max_complex_amplitude_error=0.002, max_phase_error_rad=0.01,
               phase_minimum_power=0.001, one_d_three_d_absolute_tolerance=2e-12)


def decode(value):
    value = np.asarray(value)
    return value[..., 0] + 1j * value[..., 1]


def analytic_slab(index, thickness, wavelength):
    """Exact Fresnel multiple-reflection sum, with exp(-i omega t)."""
    r01 = (1 - index) / (1 + index)
    propagation = np.exp(2j * np.pi * index * thickness / wavelength)
    denominator = 1 - r01**2 * propagation**2
    r = r01 * (1 - propagation**2) / denominator
    t = (1 - r01**2) * propagation / denominator
    # The reflected right-handed zero-order basis is (x,-y).
    return r * np.diag([1., -1.]), t * np.eye(2)


def slab_one_d(spec, settings):
    """One actual 1D slab run; matching empty reference is handled separately."""
    length, positions, source_z = frozen.layout(spec, settings)
    frequency = 1 / settings["wavelength"]
    sim = mp.Simulation(
        cell_size=mp.Vector3(z=length), dimensions=1,
        resolution=settings["resolution"], Courant=settings["courant"],
        k_point=mp.Vector3(), eps_averaging=True,
        boundary_layers=[mp.PML(settings["pml"], direction=mp.Z)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, mp.inf, spec["height"]),
                           center=mp.Vector3(), material=mp.Medium(epsilon=2.25))],
        sources=[mp.Source(mp.GaussianSource(frequency, fwidth=frequency * settings["frequency_width"]),
                           component=mp.Ex, center=mp.Vector3(z=source_z))])
    planes, fluxes = [], []
    for z in positions:
        planes.append(sim.add_dft_fields(list(frozen.COMPONENTS), frequency, 0, 1,
                                        center=mp.Vector3(z=z), size=mp.Vector3(), decimation_factor=1))
        fluxes.append(sim.add_flux(frequency, 0, 1,
                                  mp.FluxRegion(center=mp.Vector3(z=z), direction=mp.Z), decimation_factor=1))
    start = time.perf_counter()
    sim.run(until_after_sources=WINDOWS[0])
    raw, metadata = [], []
    for monitor in planes:
        meta = sim.get_array_metadata(dft_cell=monitor)
        raw.append([np.sum(meta.w * sim.get_dft_array(monitor, c, 0)) / np.sum(meta.w)
                    for c in frozen.COMPONENTS])
        metadata.append(dict(z=np.asarray(meta.z).tolist(), weight_sum=float(np.sum(meta.w))))
    raw = np.asarray(raw)
    fields = np.stack((raw, raw[:, [1, 0, 3, 2]] * [-1, 1, -1, 1]), axis=-1)
    flux = np.asarray([mp.get_fluxes(f)[0] for f in fluxes]) * np.prod(spec["period"])
    record = dict(fields=fields, flux=flux, seconds=time.perf_counter() - start,
                  final_time=sim.meep_time(), time_steps=sim.fields.t, dt=sim.fields.dt,
                  nominal_z_length=length, monitor_z=positions, source_z=source_z, plane_metadata=metadata)
    sim.reset_meep()
    return record


def calibration_case(spec, resolution, preserved=None):
    settings = dict(frozen.DEFAULTS, resolution=resolution)
    frozen.validate(spec, settings, WINDOWS)
    reference_rows, reference_seconds = frozen.empty_reference(spec, settings, WINDOWS)
    reference = reference_rows[0]
    actual = slab_one_d(spec, settings)
    orders = df.propagating_orders(spec["period"], settings["wavelength"])
    zero = next(i for i, order in enumerate(orders) if order.mx == order.my == 0)
    coefficients = np.zeros((2, len(orders), 4, 2), complex)
    coefficients[:, zero] = actual["fields"]
    reflection, transmission = df.face_scattering(coefficients[0], coefficients[1], reference["fields"],
                                                 orders, spec["height"], settings["gap"])
    exact_r, exact_t = analytic_slab(1.5, spec["height"], settings["wavelength"])
    measured = np.stack((reflection[zero], transmission[zero]))
    exact = np.stack((exact_r, exact_t))
    phase_mask = abs(exact)**2 >= TARGETS["phase_minimum_power"]
    phase_errors = np.abs(np.angle(measured[phase_mask] * exact[phase_mask].conj()))
    error = float(np.max(abs(measured - exact)))
    phase_error = float(np.max(phase_errors))
    row = dict(
        resolution=resolution, settings=settings, after_sources=WINDOWS[0],
        reflection=frozen.encode(reflection), transmission=frozen.encode(transmission),
        zero_order_index=zero, orders=[order._asdict() for order in orders],
        zero_order_reflection=frozen.encode(reflection[zero]), zero_order_transmission=frozen.encode(transmission[zero]),
        device_fields=frozen.encode(actual["fields"]), reference_fields=frozen.encode(reference["fields"]),
        device_net_flux=actual["flux"].tolist(), reference_flux=reference["flux"].tolist(),
        max_reflection_error=float(np.max(abs(reflection[zero] - exact_r))),
        max_transmission_error=float(np.max(abs(transmission[zero] - exact_t))),
        max_complex_amplitude_error=error, max_phase_error_rad=phase_error,
        phase_mask=phase_mask.tolist(), phase_errors_rad=phase_errors.tolist(),
        amplitude_target_passed=error <= TARGETS["max_complex_amplitude_error"],
        phase_target_passed=phase_error <= TARGETS["max_phase_error_rad"],
        power_defect=float(np.linalg.norm(reflection[zero].conj().T @ reflection[zero]
                                         + transmission[zero].conj().T @ transmission[zero] - np.eye(2), 2)),
        timings=dict(reference_seconds=reference_seconds, device_seconds=actual["seconds"]),
        time_record={key: actual[key] for key in ("final_time", "time_steps", "dt")},
        layout={key: actual[key] for key in ("nominal_z_length", "monitor_z", "source_z", "plane_metadata")})
    if preserved is not None:
        if preserved["device"] != spec or preserved["settings"] != settings or preserved["recording_windows"] != WINDOWS:
            raise ValueError("Preserved 3D slab parameters do not match the planned 1D control")
        checkpoint = preserved["checkpoints"][0]
        old_zero = next(i for i, o in enumerate(preserved["orders"]) if o["mx"] == o["my"] == 0)
        comparison = dict(
            absolute_device_field_error=float(np.max(abs(actual["fields"] - decode(checkpoint["coefficients"])[:, old_zero]))),
            absolute_reference_field_error=float(np.max(abs(reference["fields"] - decode(checkpoint["reference_fields"])))),
            absolute_net_flux_error=float(np.max(abs(actual["flux"][:, None] - np.asarray(checkpoint["device_net_flux"])))),
            absolute_reference_flux_error=float(np.max(abs(reference["flux"] - np.asarray(checkpoint["reference_flux"])))),
            max_complex_scattering_error=float(max(np.max(abs(reflection - decode(checkpoint["reflection"]))),
                                                   np.max(abs(transmission - decode(checkpoint["transmission"]))))),
            time_records_equal=all(row["time_record"] == value for value in checkpoint["time_records"]),
            original_driver_sha256=preserved["provenance"]["driver_sha256"])
        comparison["passed"] = comparison["time_records_equal"] and all(
            value <= TARGETS["one_d_three_d_absolute_tolerance"]
            for key, value in comparison.items() if key.endswith("error"))
        row["one_d_three_d_comparison"] = comparison
    return row


def run():
    if sorted(os.sched_getaffinity(0)) != [32]:
        raise RuntimeError("Run this bounded control on CPU 32 as planned")
    mp.verbosity(0)
    spec = frozen.device("slab")
    input_paths = [BASE / f"results/diffraction_controls/slab_r{resolution}.json" for resolution in (20, 40)]
    inputs = {str(path.relative_to(BASE)): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}
    preserved = {resolution: json.loads(path.read_text()) for resolution, path in zip((20, 40), input_paths)}
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    rows = []
    status = "bounded_ladder_exhausted"
    for resolution in RESOLUTIONS:
        row = calibration_case(spec, resolution, preserved.get(resolution))
        if rows:
            row["observed_amplitude_error_order_from_previous"] = float(
                np.log(rows[-1]["max_complex_amplitude_error"] / row["max_complex_amplitude_error"])
                / np.log(resolution / rows[-1]["resolution"]))
        rows.append(row)
        print(json.dumps({key: row[key] for key in ("resolution", "max_complex_amplitude_error", "max_phase_error_rad")}), flush=True)
        if not row.get("one_d_three_d_comparison", {"passed": True})["passed"]:
            status = "one_d_three_d_match_failed"
            break
        if resolution >= 80 and row["amplitude_target_passed"] and row["phase_target_passed"]:
            status = "targets_met_after_verified_reduction"
            break
    exact_r, exact_t = analytic_slab(1.5, spec["height"], 1.0)
    if SOURCE_HASHES != {str(path.relative_to(BASE)): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCE_PATHS}:
        raise RuntimeError("A source changed while the calibration was running")
    if inputs != {str(path.relative_to(BASE)): hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}:
        raise RuntimeError("A preserved 3D input changed while the calibration was running")
    return dict(
        status=status, started_utc=started, elapsed_seconds=time.perf_counter() - start,
        device=spec, targets=TARGETS, planned_resolutions=list(RESOLUTIONS),
        executed_resolutions=[row["resolution"] for row in rows],
        stopping_rule="Verify the 20/40 exact reductions, then stop at the first of 80/160/240 meeting both analytic amplitude and phase targets.",
        exact_reflection=frozen.encode(exact_r), exact_transmission=frozen.encode(exact_t), cases=rows,
        provenance=dict(source_sha256=SOURCE_HASHES, input_sha256=inputs,
                        source_hash_capture="module import before simulations; verified unchanged afterward",
                        cpu_affinity=sorted(os.sched_getaffinity(0)), python=platform.python_version(),
                        numpy=np.__version__, meep=mp.__version__, single_precision=mp.is_single_precision(),
                        executable=sys.executable, command=sys.argv,
                        threads={key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                        time_convention="exp(-i omega t)", reflection_basis="(x,-y), right-handed about -z",
                        transmission_basis="(x,y), right-handed about +z", phase_reference="physical slab faces",
                        exact_reduction="Uniform transverse geometry, k_parallel=0, scalar epsilon=2.25: Ex/Hy in 1D; Ey/-Hx by isotropy."),
        limits=[
            "This exact reduction applies only to this homogeneous slab, not rotated fins, gratings, or supercells.",
            "Agreement with full 3D is checked at resolutions 20 and 40; finer values are 1D controls, not new 3D runs.",
            "The analytic Fresnel comparison independently checks complex amplitudes and face phases; small flux defects alone are insufficient.",
            "This is one aligned longitudinal refinement family at a fixed post-source window, not a device-wide grid-registration or time-convergence certificate.",
            "This notebook-05 slab has epsilon=2.25 and height=0.2; results for a different earlier slab cannot replace this control."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "results/diffraction_slab_control.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    record = run()
    serialized = json.dumps(record, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    print(json.dumps(dict(output=str(args.output), status=record["status"])), flush=True)
    if record["status"] != "targets_met_after_verified_reduction":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
