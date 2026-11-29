"""Stop further refinement if an individual case has unstable measurements.

Spatial-grid and independent-reference differences are deliberately reported
later: those are the quantities this campaign measures. Plane and recording
window consistency must hold before spending time on the next grid.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

TOPIC = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scaling = load("_case_identity", TOPIC / "campaigns/review_convergence_scaling.py")
yee = load("_case_yee_phase", TOPIC / "yee_exterior.py")


def read_bound(descriptor, topic=TOPIC):
    path = (topic / descriptor["path"]).resolve()
    if not path.is_relative_to(topic.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != descriptor["sha256"]:
        raise ValueError("Native evidence path or checksum differs")
    return json.loads(path.read_text()), path


def verify_native_registration(record, job, topic=TOPIC):
    """Bind a reduced fin to measured material pairs and its actual field grid."""
    binding = job.get("native_registration")
    if binding is None:
        if job["arguments"]["geometry"] in ("primitive", "aligned"):
            raise ValueError("A primitive or aligned refinement needs its own native registration evidence")
        return None
    reuse, _ = read_bound(binding["reuse_review"], topic)
    receipt, receipt_path = read_bound(binding["receipt"], topic)
    native, path = read_bound(binding["record"], topic)
    if (reuse.get("approved_for_native_reuse") is not True or receipt.get("status") != "complete"
            or receipt.get("all_native_pairs_passed") is not True):
        raise ValueError("Native material reuse was not approved")
    inventory = reuse.get("input_sha256", {})
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("Native reuse approval must bind its reviewed input inventory")

    def require_covered(source, expected):
        resolved = Path(source).resolve()
        if not resolved.is_relative_to(topic.resolve()):
            raise ValueError("A reused native input or production source is outside the reviewed topic")
        key = str(resolved.relative_to(topic.resolve()))
        if inventory.get(key) != expected:
            raise ValueError(f"Native reuse approval does not cover this input or source: {key}")

    require_covered(receipt_path, binding["receipt"]["sha256"])
    require_covered(path, binding["record"]["sha256"])
    declared_receipts = reuse.get("native_receipts", [])
    matching_receipts = [item for item in declared_receipts
                         if (topic/item["path"]).resolve() == receipt_path
                         and item["sha256"] == binding["receipt"]["sha256"]]
    if len(matching_receipts) != 1:
        raise ValueError("The selected native receipt is not in the approved reuse inventory")
    provenance = record["provenance"]
    if not provenance.get("source_sha256") or provenance.get("driver_sha256") not in provenance["source_sha256"].values():
        raise ValueError("The field driver must be among the bound production sources")
    for source, expected in provenance["source_sha256"].items():
        require_covered(source, expected)
    tag = native["tag"]
    if receipt["cases"].get(tag) != native:
        raise ValueError("The native case does not match the reviewed receipt")
    rows = [row for row in receipt["comparisons"]
            if tag in (row["primitive_tag"], row["supercell_tag"])]
    if len(rows) != 4 or {row["fin_index"] for row in rows} != set(range(4)) or not all(row["passed"] for row in rows):
        raise ValueError("Four passing native fin comparisons are required")
    artifact = path.parent / native["artifact"]["path"]
    if artifact.resolve().parent != path.parent or hashlib.sha256(artifact.read_bytes()).hexdigest() != native["artifact"]["sha256"]:
        raise ValueError("The raw native material artifact changed")
    require_covered(artifact, native["artifact"]["sha256"])
    if native["device"] != record["device"] or native["layout"] != record["layout"]:
        raise ValueError("Native and field geometry or fixed layout differs")
    native_settings = dict(native["settings"])
    native_settings.setdefault("pml_reflection", 1e-15)
    actual_settings = record["settings"]
    permitted = reuse.get("permitted_settings_differences", {})
    if set(permitted) != {"frequency_width", "pml_reflection"} or set(native_settings) != set(actual_settings):
        raise ValueError("Native settings or the approved difference policy do not match production")
    differences = {}
    for key, before in native_settings.items():
        after = actual_settings[key]
        if before == after:
            continue
        if key not in permitted or before not in permitted[key] or after not in permitted[key]:
            raise ValueError(f"Native and field settings differ outside the approved policy: {key}")
        differences[key] = dict(native=before, field=after)
    expected = native["native_grid"]
    if expected["time_steps"] != 0 or expected["simulation_time"] != 0:
        raise ValueError("Native evidence was not a zero-step material initialization")
    for execution in record["execution"]:
        actual = execution["native_grid"]
        for key in ("resolution", "dimensions", "native_grid_cells", "rows"):
            if actual[key] != expected[key]:
                raise ValueError("Actual native field mesh differs from the material probe")
        for key in ("origin", "fin_center_offsets_in_grid_cells"):
            a, b = np.asarray(actual[key]), np.asarray(expected[key])
            if a.shape != b.shape or not np.isfinite(a).all() or not np.allclose(a, b, rtol=0, atol=1e-12):
                raise ValueError("Actual native field registration differs from the material probe")
    return dict(case_tag=tag, compared_fins=4, actual_native_field_grids_matched=True,
                evidence=binding, approved_settings_differences=differences,
                native_initializer_driver_sha256=receipt["driver_sha256"],
                field_driver_sha256=provenance["driver_sha256"],
                limitation="Native samples retain their recorded initializer provenance. The separate reuse review binds unchanged geometry/material construction, permitted setting differences, and explicit coarse checks. These samples do not establish scattering or full-volume equivalence.")


def stability_metrics(record):
    """Use every outgoing matrix element; no fitted phase or weak-mode mask."""
    settings = record["settings"]
    history, windows = [], []
    if len(record["checkpoints"]) < 2 or len(record["monitor_gaps"]) < 3:
        raise ValueError("At least two recording windows and three monitor pairs are required")
    for checkpoint in record["checkpoints"]:
        clocks = checkpoint["time_records"]
        if len(clocks) != 2 or clocks[0] != clocks[1]:
            raise ValueError("Both linear inputs must use identical time steps")
        dt = clocks[0]["dt"]
        if not np.isfinite(dt) or not np.isclose(dt, settings["courant"] / settings["resolution"], rtol=0, atol=1e-15):
            raise ValueError("Actual Yee time step differs from the declared settings")
        matrices = []
        for plane in checkpoint["planes"]:
            r, t = (scaling.complex_array(plane[key]) for key in ("reflection", "transmission"))
            matrices.append(np.stack(yee.correct_face_amplitudes(
                r, t, record["orders"], settings["resolution"], dt, plane["gap"])))
        history.append(np.stack(matrices))
        windows.append(checkpoint["after_sources"])
    if not np.isfinite(windows).all() or any(a >= b for a, b in zip(windows, windows[1:])):
        raise ValueError("Recording windows must be finite and strictly increasing")
    last = history[-1]
    plane_rows = [dict(left_gap=record["monitor_gaps"][i], right_gap=record["monitor_gaps"][j],
                       maximum_complex_change=float(np.max(abs(last[i] - last[j]))))
                  for i in range(len(last)) for j in range(i + 1, len(last))]
    time_rows = [dict(earlier_window=windows[i], later_window=windows[i+1],
                     maximum_complex_change=float(np.max(abs(history[i+1] - history[i]))))
                 for i in range(len(windows) - 1)]
    return dict(plane_comparisons_at_final_window=plane_rows, recording_window_comparisons=time_rows,
                maximum_plane_change=max(row["maximum_complex_change"] for row in plane_rows),
                final_window_change=time_rows[-1]["maximum_complex_change"])


def review_record(record, job, recipe):
    """Called only after the runner verifies source, affinity, and artifact hashes."""
    plan = dict(recipe, expected_device=job["expected_device"])
    scaling.verify_job_record(record, job, plan)
    # This traverses both inputs, all matrices, coefficients, incident and net
    # flux, and derived diagnostics, rejecting nonfinite or malformed values.
    scaling.compare_records(record, record)
    native = verify_native_registration(record, job)
    target = recipe["case_review"]["targets"]["plane_and_time_change"]
    if not np.isfinite(target) or target <= 0:
        raise ValueError("The frozen measurement target must be positive and finite")
    values = stability_metrics(record)
    gates = [dict(name=key, value=values[key], target=target, passed=values[key] <= target)
             for key in ("maximum_plane_change", "final_window_change")]
    sources = (Path(__file__), TOPIC / "yee_exterior.py", TOPIC / "campaigns/review_convergence_scaling.py")
    return dict(approved_for_continued_campaign=all(gate["passed"] for gate in gates),
                tag=job["tag"], resolution=record["settings"]["resolution"], native_registration=native, gates=gates, **values,
                analysis_sha256={str(path.relative_to(TOPIC)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
                scope="Per-case measurement stability only; this does not establish spatial convergence or agreement with an independent solver.")
