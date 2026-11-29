"""Compare saved serial/MPI diffraction records and their raw field artifacts.

This script performs no field simulations. It requires identical physical and
numerical settings and compares all saved complex matrices, Fourier coefficients,
reference fields, native fluxes, and raw coordinate/weight/field arrays.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


BASE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(value):
    value = np.asarray(value)
    return value[..., 0] + 1j * value[..., 1]


def difference(first, second):
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape:
        raise ValueError(f"Compared array shapes differ: {first.shape} versus {second.shape}")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Compared arrays must be finite")
    return float(np.max(abs(first - second))) if first.size else 0.0


def compare(serial_path, parallel_path, tolerance):
    serial = json.loads(serial_path.read_text())
    parallel = json.loads(parallel_path.read_text())
    settings_checks = {key: serial[key] == parallel[key]
                       for key in ("device", "settings", "recording_windows", "orders", "field_slices_captured")}
    if not all(settings_checks.values()):
        raise ValueError(f"Cases are not directly comparable: {settings_checks}")
    complex_keys = ("reflection", "transmission", "coefficients", "reference_fields")
    real_keys = ("reference_flux", "device_net_flux", "reflected_power_per_input", "transmitted_power_per_input",
                 "flux_reflected_power_per_input", "flux_transmitted_power_per_input",
                 "max_flux_amplitude_difference", "lossless_matrix_defect")
    if len(serial["checkpoints"]) != len(parallel["checkpoints"]):
        raise ValueError("Checkpoint counts differ")
    checkpoints = []
    for left, right in zip(serial["checkpoints"], parallel["checkpoints"]):
        if left["after_sources"] != right["after_sources"]:
            raise ValueError("Checkpoint windows differ")
        errors = {key: difference(decode(left[key]), decode(right[key])) for key in complex_keys}
        errors.update({key: difference(left[key], right[key]) for key in real_keys})
        checkpoints.append(dict(after_sources=left["after_sources"], maximum_absolute_errors=errors,
                                time_records_equal=left["time_records"] == right["time_records"],
                                passed=max(errors.values()) <= tolerance and left["time_records"] == right["time_records"]))
    artifacts = [path.parent / record["artifact"]["npz"]
                 for path, record in ((serial_path, serial), (parallel_path, parallel))]
    artifact_hash_checks = [digest(path) == record["artifact"]["sha256"]
                            for path, record in zip(artifacts, (serial, parallel))]
    if not all(artifact_hash_checks):
        raise ValueError("An NPZ artifact no longer matches its recorded hash")
    raw_arrays = {}
    with np.load(artifacts[0], allow_pickle=False) as left, np.load(artifacts[1], allow_pickle=False) as right:
        if set(left.files) != set(right.files):
            raise ValueError("Raw artifact array keys differ")
        for key in sorted(left.files):
            error = difference(left[key], right[key])
            raw_arrays[key] = dict(shape=list(left[key].shape),
                                   dtype_equal=left[key].dtype == right[key].dtype,
                                   maximum_absolute_error=error,
                                   passed=error <= tolerance and left[key].dtype == right[key].dtype)
    all_paths = [serial_path, parallel_path, *artifacts]
    passed = all(row["passed"] for row in checkpoints) and all(row["passed"] for row in raw_arrays.values())
    return dict(
        passed=passed, absolute_tolerance=tolerance, compared_utc=datetime.now(timezone.utc).isoformat(),
        serial=str(serial_path), parallel=str(parallel_path), settings_checks=settings_checks,
        checkpoints=checkpoints, raw_arrays=raw_arrays,
        maxima=dict(
            complex_scattering=max(row["maximum_absolute_errors"][key] for row in checkpoints for key in ("reflection", "transmission")),
            fourier_coefficients=max(row["maximum_absolute_errors"]["coefficients"] for row in checkpoints),
            raw_fields=max(row["maximum_absolute_error"] for key, row in raw_arrays.items() if key.endswith("_fields") or key.endswith("_E")),
            raw_coordinates_and_weights=max(row["maximum_absolute_error"] for key, row in raw_arrays.items() if key.endswith(("_x", "_y", "_z", "_w"))),
            native_flux=max(row["maximum_absolute_errors"][key] for row in checkpoints for key in ("reference_flux", "device_net_flux"))),
        input_sha256={str(path): digest(path) for path in all_paths},
        source_sha256=digest(Path(__file__).resolve()), command=sys.argv,
        serial_provenance=serial["provenance"], parallel_provenance=parallel["provenance"],
        mpi_ranks=parallel.get("mpi_ranks"), artifact_hashes_verified=artifact_hash_checks,
        scope="Saved-result numerical comparison. No new simulation. Vacuum equivalence does not establish patterned-device convergence or parallel speedup.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", type=Path, default=BASE / "results/diffraction_pilots/vacuum_r20.json")
    parser.add_argument("--parallel", type=Path, default=BASE / "results/diffraction_mpi_checks/vacuum_r20_mpi2.json")
    parser.add_argument("--output", type=Path, default=BASE / "results/diffraction_mpi_checks/vacuum_equivalence.json")
    parser.add_argument("--tolerance", type=float, default=2e-12)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        raise ValueError("Tolerance must be finite and positive")
    record = compare(args.serial.resolve(), args.parallel.resolve(), args.tolerance)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(passed=record["passed"], maxima=record["maxima"])), flush=True)
    if not record["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
