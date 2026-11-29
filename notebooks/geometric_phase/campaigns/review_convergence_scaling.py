"""Verify identical physics across MPI allocations before selecting throughput.

Runtime is compared only after the complete complex matrices, native flux, and
saved raw arrays agree. This checks the tested partitions, not every possible
parallel decomposition and not continuum accuracy.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np

TOPIC = Path(__file__).resolve().parents[1]
SCALAR_SETTINGS = ("resolution", "wavelength", "pml", "padding", "courant", "frequency_width", "pml_reflection")
COMPARISON_METRICS = (
    "maximum_complex_amplitude_difference", "maximum_native_flux_difference",
    "maximum_derived_power_difference", "maximum_fourier_coefficient_difference",
    "maximum_scaled_raw_array_difference", "maximum_coordinate_or_weight_difference",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complex_array(value):
    value = np.asarray(value, float)
    if value.ndim == 0 or value.shape[-1] != 2 or not np.isfinite(value).all():
        raise ValueError("Invalid encoded complex array")
    return value[..., 0] + 1j * value[..., 1]


def array_difference(left, right, shape, label, *, complex_encoded=False):
    convert = complex_array if complex_encoded else lambda value: np.asarray(value, float)
    a, b = convert(left), convert(right)
    if a.shape != shape or b.shape != shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Invalid {label} shape or finite values")
    return float(np.max(abs(a-b), initial=0))


def verify_job_record(record, job, plan, topic=TOPIC):
    """Bind actual physics to explicit plan values, not just to other timings."""
    arguments = job["arguments"]
    expected_device = deepcopy(plan["expected_device"])
    if expected_device["name"] != arguments["geometry"]:
        raise ValueError("Declared benchmark geometry disagrees with expected_device")
    for block in expected_device["blocks"]:
        for index, axis in enumerate(("shift_x", "shift_y")):
            block["center"][index] += arguments[axis]
    if record["device"] != expected_device:
        raise ValueError("Actual device differs from the declared shifted benchmark geometry")
    expected_settings = {key: arguments[key] for key in SCALAR_SETTINGS}
    if record["settings"] != expected_settings:
        raise ValueError("Actual settings differ from the declared benchmark job")
    for actual_key, argument_key in (("recording_windows", "windows"), ("monitor_gaps", "gaps")):
        if record[actual_key] != arguments[argument_key]:
            raise ValueError(f"Actual {actual_key} differ from the declared benchmark job")
    if record["layout"]["layout_gap"] != arguments["layout_gap"]:
        raise ValueError("Actual fixed layout gap differs from the benchmark job")
    if arguments.get("capture") is not True or record["raw_plane_fields_captured"] is not True:
        raise ValueError("The scaling comparison requires declared and actual raw-field capture")
    if [row["after_sources"] for row in record["checkpoints"]] != arguments["windows"]:
        raise ValueError("Actual completed checkpoints do not cover every declared recording window")
    if any([plane["gap"] for plane in row["planes"]] != arguments["gaps"] for row in record["checkpoints"]):
        raise ValueError("Actual completed checkpoints do not cover every declared monitor pair")
    expected_parts = {(kind, column, window) for window in arguments["windows"]
                      for kind, column in (("reference", None), ("input", 0), ("input", 1))}
    actual_parts = [(row["kind"], row["input"], row["after_sources"]) for row in record["checkpoint_artifacts"]]
    if len(actual_parts) != len(expected_parts) or set(actual_parts) != expected_parts:
        raise ValueError("Completed partials do not cover reference and both inputs at every declared window")
    expected_sources = {str((topic/path).resolve()): value for path, value in plan["source_sha256"].items()}
    provenance = record["provenance"]
    if provenance["source_sha256"] != expected_sources or provenance["driver_sha256"] != plan["source_sha256"][plan["driver"]]:
        raise ValueError("Actual numerical sources differ from the declared benchmark job")
    if provenance["single_precision"] is not False:
        raise ValueError("The benchmark requires double precision")


def compare_records(left, right):
    """Return partition differences, rejecting changed scientific settings."""
    for key in ("device", "settings", "recording_windows", "monitor_gaps", "layout", "orders", "raw_plane_fields_captured"):
        if left[key] != right[key]:
            raise ValueError(f"MPI cases differ in {key}")
    for key in ("driver_sha256", "source_sha256", "single_precision"):
        if left["provenance"][key] != right["provenance"][key]:
            raise ValueError(f"MPI cases differ in numerical provenance {key}")
    if len(left["execution"]) != 2 or len(right["execution"]) != 2:
        raise ValueError("Both input executions are required")
    for a, b in zip(left["execution"], right["execution"]):
        if a["native_grid"] != b["native_grid"]:
            raise ValueError("Actual native material grids differ")
    if left["reference_execution"]["native_grid"] != right["reference_execution"]["native_grid"]:
        raise ValueError("Actual native reference grids differ")
    if len(left["checkpoints"]) != len(right["checkpoints"]):
        raise ValueError("Checkpoint counts differ")
    amplitude, flux, power, coefficients = 0., 0., 0., 0.
    orders = len(left["orders"])
    for a, b in zip(left["checkpoints"], right["checkpoints"]):
        if a["after_sources"] != b["after_sources"] or a["time_records"] != b["time_records"]:
            raise ValueError("Recording times differ")
        if len(a["planes"]) != len(b["planes"]):
            raise ValueError("Monitor counts differ")
        for pa, pb in zip(a["planes"], b["planes"]):
            if pa["gap"] != pb["gap"]:
                raise ValueError("Monitor gaps differ")
            for key in ("reflection", "transmission"):
                amplitude = max(amplitude, array_difference(pa[key], pb[key], (orders, 2, 2), key, complex_encoded=True))
            for key, shape in (("coefficients", (2, orders, 4, 2)), ("reference_fields", (2, 4, 2))):
                coefficients = max(coefficients, array_difference(pa[key], pb[key], shape, key, complex_encoded=True))
            for key, shape in (("device_net_flux", (2, 2)), ("reference_flux", (2,))):
                flux = max(flux, array_difference(pa[key], pb[key], shape, key))
            for key in ("reflected_power_per_input", "transmitted_power_per_input",
                        "flux_reflected_power_per_input", "flux_transmitted_power_per_input"):
                power = max(power, array_difference(pa[key], pb[key], (2,), key))
            for key in ("max_flux_amplitude_difference", "lossless_matrix_defect"):
                power = max(power, array_difference(pa[key], pb[key], (), key))
    return dict(maximum_complex_amplitude_difference=amplitude,
                maximum_native_flux_difference=flux, maximum_derived_power_difference=power,
                maximum_fourier_coefficient_difference=coefficients)


def compare_artifacts(directory, left, right):
    def keyed(record):
        rows = record["checkpoint_artifacts"]
        keys = {row["path"]: row for row in rows}
        if not rows or len(keys) != len(rows):
            raise ValueError("Incremental artifact inventory is empty or has duplicate paths")
        return keys
    a, b = keyed(left), keyed(right)
    if a.keys() != b.keys():
        raise ValueError("Incremental artifact inventories differ")
    maximum, coordinate_maximum, count = 0., 0., 0
    for key in a:
        aa, bb = a[key]["artifact"], b[key]["artifact"]
        if (aa is None) != (bb is None):
            raise ValueError("Incremental field capture differs")
        if aa is None:
            raise ValueError("Complete raw-field artifacts are required for scaling comparison")
        paths = [directory / rec["partial_directory"] / art["path"]
                 for rec, art in ((left, aa), (right, bb))]
        for path, art in zip(paths, (aa, bb)):
            if digest(path) != art["sha256"]:
                raise ValueError("Raw array checksum differs")
        with np.load(paths[0], allow_pickle=False) as x, np.load(paths[1], allow_pickle=False) as y:
            if set(x.files) != set(y.files):
                raise ValueError("Saved array inventories differ")
            required_fields = {f"plane{index}_fields" for index in range(2*len(left["monitor_gaps"]))}
            if not required_fields <= set(x.files):
                raise ValueError("A declared monitor's raw field array is missing")
            required_coordinates = {f"plane{index}_{axis}" for index in range(2*len(left["monitor_gaps"]))
                                    for axis in ("x", "y", "z", "w")}
            if not required_coordinates <= set(x.files):
                raise ValueError("A declared monitor's coordinate or weight array is missing")
            if set(x.files) != set(aa["arrays"]) or set(y.files) != set(bb["arrays"]):
                raise ValueError("Saved array inventories disagree with their descriptors")
            for name in sorted(x.files):
                ax, ay = x[name], y[name]
                if ax.shape != ay.shape or ax.dtype != ay.dtype or not np.isfinite(ax).all() or not np.isfinite(ay).all():
                    raise ValueError("Saved array shapes or finite values differ")
                for values, art in ((ax, aa), (ay, bb)):
                    metadata = art["arrays"][name]
                    if list(values.shape) != metadata["shape"] or str(values.dtype) != metadata["dtype"]:
                        raise ValueError("Saved array metadata disagrees with its descriptor")
                error = float(np.max(abs(ax - ay), initial=0))
                if name.endswith(("_x", "_y", "_z", "_w")):
                    coordinate_maximum = max(coordinate_maximum, error)
                else:
                    maximum = max(maximum, error / max(1., float(np.max(abs(ax), initial=0))))
                count += 1
    return dict(maximum_scaled_raw_array_difference=maximum,
                maximum_coordinate_or_weight_difference=coordinate_maximum,
                compared_arrays=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest["status"] != "complete":
        raise ValueError("Scaling campaign is incomplete")
    plan, directory = manifest["plan"], args.manifest.resolve().parent
    expected = plan["scaling_acceptance"]
    if set(expected) != set(COMPARISON_METRICS) or any(not np.isfinite(value) or value < 0 for value in expected.values()):
        raise ValueError("Declare a finite nonnegative threshold for every scaling comparison metric")
    if [job["ranks"] for job in plan["jobs"]] != [16, 32, 64, 128]:
        raise ValueError("The declared 16/32/64/128 allocation inventory is required")
    if len(manifest["completed"]) != len(plan["jobs"]):
        raise ValueError("The completed job inventory differs")
    from run_convergence import verify_output
    data, bindings = [], {}
    for job, row in zip(plan["jobs"], manifest["completed"]):
        path = directory / (job["tag"] + ".json")
        if row["tag"] != job["tag"] or row["returncode"] != 0 or digest(path) != row["output_sha256"]:
            raise ValueError("A completed record changed or failed")
        record = json.loads(path.read_text())
        verify_job_record(record, job, plan)
        verify_output(path, record, plan, plan["cpus"][:job["ranks"]], TOPIC)
        data.append(record)
        bindings[str(path.relative_to(TOPIC))] = digest(path)
    comparisons = []
    for job, row, record in zip(plan["jobs"], manifest["completed"], data):
        if not np.isfinite(row["wall_seconds"]) or row["wall_seconds"] <= 0:
            raise ValueError("A finite positive measured wall time is required")
        values = dict(**compare_records(data[0], record), **compare_artifacts(directory, data[0], record))
        passed = all(values[key] <= threshold for key, threshold in expected.items())
        comparisons.append(dict(tag=job["tag"], ranks=job["ranks"], wall_seconds=row["wall_seconds"],
                                service_peak_bytes=row["sampled_peak_service_memory_bytes"],
                                partition_passed=passed, **values))
    passed = all(row["partition_passed"] for row in comparisons)
    result = dict(approved_for_production_allocation=passed, acceptance=expected,
                  recommended_ranks=min(comparisons, key=lambda row: row["wall_seconds"])["ranks"] if passed else None,
                  comparisons=comparisons, input_sha256=bindings,
                  manifest_sha256=digest(args.manifest), reviewer_sha256=digest(__file__),
                  limitation="A single timing sample per allocation on this geometry and grid; finer-grid scaling may differ.")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
