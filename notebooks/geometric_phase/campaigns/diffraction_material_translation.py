"""Bounded zero-step translation control for the aligned r60 material grid.

Reuse the unchanged, hashed native-tensor sampler. A process-local geometry
wrapper translates every fin before Meep initialization; no driver is edited.
"""
from datetime import datetime, timezone
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


BASE = Path(__file__).resolve().parents[1]
SAMPLER = BASE / "campaigns/diffraction_material_periodicity.py"
SAMPLER_HASH = "ba3a291f7b3bf908958e3fd8c86c054f6d15333d4eb0d7a70051b551575f4987"
BASELINE = BASE / "results/diffraction_material_periodicity_owned"
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SHIFTS = {"minus": -1e-9, "plus": 1e-9}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def case(label, folder):
    if digest(SAMPLER) != SAMPLER_HASH:
        raise RuntimeError("The validated sampler changed")
    module_spec = importlib.util.spec_from_file_location("native_tensor_sampler", SAMPLER)
    probe = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(probe)
    # This also ensures the reused sampler imports this same frozen module.
    sys.path.insert(0, str(probe.SNAPSHOT))
    import fdtd_diffraction as frozen
    original_geometry = frozen.geometry
    used_geometry = []

    def translated_geometry(spec):
        translated = copy.deepcopy(spec)
        for block in translated["blocks"]:
            block["center"][0] += SHIFTS[label]
        used_geometry.append(translated)
        return original_geometry(translated)

    records = []
    frozen.geometry = translated_geometry
    # Capture the completed record in memory so the saved JSON includes the
    # actual translated geometry on its first and only write.
    probe.write_json = lambda path, value: records.append((path, value))
    try:
        probe.case(60, folder)
    finally:
        frozen.geometry = original_geometry
    assert len(records) == len(used_geometry) == 1
    path, record = records[0]
    baseline_device = record["device"]
    record["device"] = used_geometry[0]
    record["baseline_device"] = baseline_device
    record["translation_x"] = SHIFTS[label]
    record["control_scope"] = "All fin centers translated uniformly in x; cell, source, monitors, settings, and native sampling points unchanged."
    record["sampler_source_sha256"] = record.pop("source_sha256")
    record["source_sha256"] = SOURCE_HASH
    record["baseline_sha256"] = {
        "r60.json": digest(BASELINE / "r60.json"),
        "r60.npz": digest(BASELINE / "r60.npz"),
    }
    assert digest(SAMPLER) == SAMPLER_HASH
    assert record["time_steps"] == 0 and record["simulation_time"] == 0
    write_json(path, record)


def mixing_comparison(folder):
    import numpy as np
    baseline = np.load(BASELINE / "r60.npz")
    datasets = {"zero": baseline}
    datasets.update({label: np.load(folder / label / "r60.npz") for label in SHIFTS})
    # Exact grid points from the baseline discrepancy, far from the z faces.
    points = (("ex", 0, (-49, -10, 0)), ("ey", 1, (-50, -11, 0)))
    result = []
    device = json.loads((BASELINE / "r60.json").read_text())["device"]
    for row, column, integer_point in points:
        position = np.asarray(integer_point) / 120
        # For these axis-aligned blocks the volume fraction of the cubic pixel
        # around the native point follows directly from interval overlap.
        pixel_half = 1 / 120
        fill = 0.0
        for block in device["blocks"]:
            center, half = np.asarray(block["center"]), np.asarray(block["size"]) / 2
            overlap = np.maximum(0, np.minimum(position + pixel_half, center + half)
                                 - np.maximum(position - pixel_half, center - half))
            fill += float(np.prod(overlap) * 60**3)
        assert 0 <= fill <= 1
        inverse_arithmetic_epsilon = 1 / (fill * 6.25 + (1 - fill))
        arithmetic_inverse_epsilon = fill / 6.25 + (1 - fill)
        values = {}
        for label, arrays in datasets.items():
            pair = []
            for point in (integer_point, (integer_point[0] + 66, *integer_point[1:])):
                index = tuple(int(np.flatnonzero(arrays[row + "_" + axis] == coord)[0])
                              for axis, coord in zip(("ix", "iy", "iz"), point))
                assert arrays[row + "_owned"][index]
                pair.append(float(arrays[row + "_inverse_epsilon"][(*index, column)].real))
            values[label] = dict(inverse_epsilon_pair=pair, absolute_difference=abs(pair[1] - pair[0]))
        result.append(dict(electric_row=row, tensor_column=("x", "y", "z")[column],
            integer_point=list(integer_point), physical_point=position.tolist(),
            translated_integer_point=[integer_point[0] + 66, *integer_point[1:]],
            geometric_cubic_pixel_fill_fraction=fill,
            inverse_of_arithmetic_epsilon=inverse_arithmetic_epsilon,
            arithmetic_average_of_inverse_epsilon=arithmetic_inverse_epsilon,
            baseline_distance_to_mixing_limits=[
                min(abs(value - inverse_arithmetic_epsilon), abs(value - arithmetic_inverse_epsilon))
                for value in values["zero"]["inverse_epsilon_pair"]], values=values))
    return dict(samples=result,
        interpretation="The baseline values coincide with the two principal planar-interface mixing limits for the geometric pixel fraction. This suggests a corner-normal selection ambiguity but does not prove the internal Meep cause. The actual corner pixel is not a planar interface.",
        limits="The tiny translations alter geometric fill fractions slightly; only the baseline mixing limits are evaluated here. No scattering effect is computed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(SHIFTS))
    parser.add_argument("--output-dir", type=Path, default=BASE / "results/diffraction_material_translation")
    args = parser.parse_args()
    if sorted(os.sched_getaffinity(0)) != [63]:
        raise RuntimeError("Run this bounded probe on CPU 63")
    if args.case:
        case(args.case, args.output_dir)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    record = dict(started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=SOURCE_HASH,
        sampler_sha256=digest(SAMPLER), baseline_receipt_sha256=digest(BASELINE / "receipt.json"),
        command=sys.argv, cases=[], executions=[], cpu_affinity=[63],
        scope="Two serial initialization-only translated r60 controls; zero time steps; 2 GiB child address-space cap and 120-second timeout per case.")
    for label in SHIFTS:
        folder = args.output_dir / label
        folder.mkdir(exist_ok=False)
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--case", label, "--output-dir", str(folder)]
        started = time.perf_counter()
        execution = dict(label=label, translation_x=SHIFTS[label], command=command)
        try:
            with (folder / "r60.log").open("x") as stream:
                completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
            execution["returncode"] = completed.returncode
            if completed.returncode:
                raise RuntimeError("Initialization failed; log retained")
            data = json.loads((folder / "r60.json").read_text())
            record["cases"].append(data)
        except Exception as error:
            execution["error"] = repr(error)
        execution["wall_seconds"] = time.perf_counter() - started
        record["executions"].append(execution)
        print(json.dumps(execution), flush=True)
        if execution.get("error"):
            break
    record["status"] = "complete" if len(record["cases"]) == 2 else "failed_probe_retained"
    if record["status"] == "complete":
        record["mixing_limit_comparison"] = mixing_comparison(args.output_dir)
    record["source_hash_unchanged"] = SOURCE_HASH == digest(Path(__file__).resolve())
    record["sampler_hash_unchanged"] = SAMPLER_HASH == digest(SAMPLER)
    record["limits"] = [
        "Serial native material initialization; no MPI construction or field stepping comparison.",
        "Seven z planes per native E row, not every voxel. Only owned pairs enter the periodicity test.",
        "Improved material periodicity after a tiny translation does not by itself establish the magnitude or cause of scattering leakage.",
    ]
    write_json(args.output_dir / "receipt.json", record)
    if record["status"] != "complete" or not record["source_hash_unchanged"] or not record["sampler_hash_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
