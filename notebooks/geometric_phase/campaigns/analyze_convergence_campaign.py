"""Analyze a source-bound running diffraction campaign without launching FDTD.

The plan's ``analysis`` block declares expected_devices, diffraction_helper,
yee_helper, measurement_reviews, targets, and explicit comparisons. Each job
declares analysis role/family/resolution/physical_translation/selected_window/
selected_gap/desired_order_sign. Missing evidence stays unfinished; corrupt
bound evidence raises an error. Complete incremental checkpoints may be shown
as provisional while their process or final manifest entry is unfinished.

CLI output is a new immutable analysis directory. Re-run into a new directory
to retain earlier campaign states. No phase is fitted and no extrapolation or
Richardson convergence model is assumed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


TOPIC = Path(__file__).resolve().parents[1]
SCALAR_SETTINGS = ("resolution", "wavelength", "pml", "padding", "courant",
                   "frequency_width", "pml_reflection")
TARGETS = dict(complex_amplitude=.002, qualified_phase_rad=.01,
               phase_minimum_power=.001, control_change=.0002,
               primitive_supercell_amplitude=.0002, forbidden_order_power=1e-12)
IDENTITY_TOLERANCE = 3e-12
CIRCULAR = np.array([[1., 1.], [1j, -1j]])/np.sqrt(2)


class IntegrityError(ValueError):
    """A present, bound artifact is inconsistent, not merely unfinished."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode(value):
    value = np.asarray(value, float)
    if value.ndim == 0 or value.shape[-1] != 2 or not np.isfinite(value).all():
        raise IntegrityError("Invalid encoded complex array")
    return value[..., 0]+1j*value[..., 1]


def encode(value):
    value = np.asarray(value, complex)
    return np.stack((value.real, value.imag), axis=-1).tolist()


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def close(actual, expected, message):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), message+": shape or finite values")
    require(float(np.max(abs(a-b), initial=0)) <= IDENTITY_TOLERANCE, message)


class Inputs:
    def __init__(self, topic):
        self.topic = Path(topic).resolve()
        self.hashes = {}
        self.snapshots = {}

    def path(self, path):
        path = Path(path)
        return path if path.is_absolute() else self.topic/path

    def key(self, path):
        path = Path(path).resolve()
        return str(path.relative_to(self.topic)) if path.is_relative_to(self.topic) else str(path)

    def read(self, path, expected=None, *, snapshot=False):
        path = self.path(path)
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        require(expected is None or actual == expected, f"Changed artifact: {path}")
        record = json.loads(data)
        key = self.key(path)
        self.hashes[key] = actual
        if snapshot:
            self.snapshots[key] = dict(original_path=key, sha256=actual, json_text=data.decode("utf-8"))
        return record

    def bind(self, path, expected):
        path = self.path(path)
        actual = sha256(path)
        require(actual == expected, f"Changed artifact: {path}")
        self.hashes[self.key(path)] = actual
        return path


def bound_module(binding, inputs, name):
    path = inputs.bind(binding["path"], binding["sha256"])
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bound_record(binding, inputs):
    require(isinstance(binding.get("sha256"), str) and len(binding["sha256"]) == 64,
            "A completed evidence binding requires an explicit SHA256 digest")
    return inputs.read(binding["path"], binding["sha256"])


def validate_analysis_schema(plan):
    """Validate scientific metadata without admitting an unfinished recipe."""
    configuration = plan["analysis"]
    require(configuration["targets"] == TARGETS, "Production analysis targets differ from the declared unchanged targets")
    require(not configuration.get("reference_accuracy_reviews"),
            "A combined source-bound FDTD/FMM accuracy comparison is not implemented; an approval boolean cannot certify reference accuracy")
    jobs = {job["tag"]: job for job in plan["jobs"]}
    require(len(jobs) == len(plan["jobs"]), "Plan job tags are not unique")
    for job in jobs.values():
        metadata, arguments = job["analysis"], job["arguments"]
        expected_device(job, configuration)
        require(metadata["role"] in ("baseline", "control", "registration"), "Unknown job role")
        require(metadata["resolution"] == arguments["resolution"], "Analysis resolution differs")
        require(metadata["physical_translation"] == [arguments["shift_x"], arguments["shift_y"]], "Analysis translation differs")
        require(metadata["selected_window"] in arguments["windows"] and metadata["selected_gap"] in arguments["gaps"], "Selected measurement is unplanned")
    identifiers, terminal_families = set(), {}
    for row in configuration["comparisons"]:
        require(row["id"] not in identifiers, "Comparison IDs must be unique")
        identifiers.add(row["id"])
        require(row["left"] in jobs and row["right"] in jobs, "Comparison refers to an unplanned job")
        require(isinstance(row["required_for_final_accuracy"], bool), "Comparison needs an explicit terminal-accuracy role")
        if row["kind"] == "grid":
            left, right = jobs[row["left"]]["analysis"], jobs[row["right"]]["analysis"]
            family = (left["family"], left.get("registration_family"))
            require(family == (right["family"], right.get("registration_family")), "A grid trajectory mixes distinct families")
            require(left["resolution"] < right["resolution"], "Grid comparisons must increase resolution")
            if row["required_for_final_accuracy"]:
                terminal_families.setdefault(family, []).append((row["left"], row["right"]))
    for family, links in terminal_families.items():
        links.sort(key=lambda pair: jobs[pair[0]]["analysis"]["resolution"])
        require(len(links) >= 2 and all(a[1] == b[0] for a, b in zip(links, links[1:])),
                f"Terminal accuracy needs multiple consecutive grid changes for {family}")
    return dict(jobs=len(jobs), comparisons=len(identifiers), terminal_grid_families=len(terminal_families))


def expected_device(job, analysis):
    arguments = job["arguments"]
    device = deepcopy(job["expected_device"])
    if "expected_devices" in analysis:
        require(device == analysis["expected_devices"][arguments["geometry"]], "Per-job and common expected devices differ")
    require(device["name"] == arguments["geometry"], "Expected device name differs from job geometry")
    for block in device["blocks"]:
        for axis, name in enumerate(("shift_x", "shift_y")):
            block["center"][axis] += arguments[name]
    return device


def verify_metadata(record, job, plan, inputs, *, partial=False):
    arguments, metadata = job["arguments"], job["analysis"]
    require(record["device"] == expected_device(job, plan["analysis"]), "Actual device differs from its declared geometry and translation")
    require(record["settings"] == {key: arguments[key] for key in SCALAR_SETTINGS}, "Actual settings differ from the declared job")
    require(record["monitor_gaps"] == arguments["gaps"], "Actual monitor list differs")
    require(record["layout"]["layout_gap"] == arguments["layout_gap"], "Actual fixed layout differs")
    require(metadata["resolution"] == arguments["resolution"], "Analysis resolution differs from job")
    require(metadata["physical_translation"] == [arguments["shift_x"], arguments["shift_y"]], "Analysis translation differs from the physical job")
    require(metadata["selected_window"] in arguments["windows"] and metadata["selected_gap"] in arguments["gaps"], "Selected measurement was not planned")
    require(metadata["desired_order_sign"] in (-1, 1, None), "Invalid desired order sign")
    expected_sources = {str(inputs.path(path).resolve()): value for path, value in plan["source_sha256"].items()}
    provenance = record if partial else record["provenance"]
    require(provenance["source_sha256"] == expected_sources, "Actual numerical source map differs")
    require(provenance["driver_sha256"] == plan["source_sha256"][plan["driver"]], "Actual driver source differs")
    if not partial:
        require(provenance["single_precision"] is False, "Double precision is required")
        require(record["recording_windows"] == arguments["windows"], "Actual recording windows differ")
        require(record["raw_plane_fields_captured"] == arguments["capture"], "Raw field capture differs")
        assigned = plan["cpus"][:job["ranks"]]
        require([rank["cpu_affinity"] for rank in record["mpi_ranks"]] == [[cpu] for cpu in assigned], "Actual MPI affinity differs")


def verify_partial(path, part, job, plan, inputs, diffraction):
    verify_metadata(part, job, plan, inputs, partial=True)
    require(part["kind"] in ("reference", "input"), "Unknown partial kind")
    require(part["input"] is None if part["kind"] == "reference" else part["input"] in (0, 1), "Invalid partial input column")
    require(part["after_sources"] in job["arguments"]["windows"], "Unplanned partial window")
    require(np.isfinite(part["dt"]) and part["dt"] > 0, "Invalid actual time step")
    close(part["dt"], part["settings"]["courant"]/part["settings"]["resolution"], "Actual time step differs from declared Courant factor")
    expected_orders = [order._asdict() for order in diffraction.propagating_orders(part["device"]["period"], part["settings"]["wavelength"])]
    require(part["orders"] == expected_orders, "Saved exterior orders differ from the physical periods and wavelength")
    fields = decode(part["fields"])
    order_count, gaps = len(part["orders"]), len(part["monitor_gaps"])
    shape = (gaps, 2, 4, 2) if part["kind"] == "reference" else (gaps, 2, order_count, 4)
    require(fields.shape == shape, "Partial field shape differs")
    artifact = part["artifact"]
    require(artifact is not None, "Partial coordinate/weight artifact is missing")
    array_path = Path(path).parent/artifact["path"]
    require(array_path.resolve().parent == Path(path).resolve().parent, "Partial array escapes its directory")
    inputs.bind(array_path, artifact["sha256"])
    orders = tuple(diffraction.Order(**order) for order in part["orders"])
    with np.load(array_path, allow_pickle=False) as arrays:
        require(set(arrays.files) == set(artifact["arrays"]), "Array descriptor inventory differs")
        for name in arrays.files:
            value, descriptor = arrays[name], artifact["arrays"][name]
            require(list(value.shape) == descriptor["shape"] and str(value.dtype) == descriptor["dtype"]
                    and np.isfinite(value).all(), "Invalid raw array descriptor or finite values")
        for plane in range(2*gaps):
            prefix, (g, side) = f"plane{plane}", divmod(plane, 2)
            require(all(prefix+"_"+axis in arrays for axis in ("x", "y", "z", "w")), "Missing monitor coordinates or weights")
            close(arrays[prefix+"_z"], np.full_like(arrays[prefix+"_z"],
                (2*side-1)*(part["device"]["height"]/2+part["monitor_gaps"][g])), "Actual plane coordinate differs")
            close(np.sum(arrays[prefix+"_w"]), part["plane_metadata"][plane]["weight_sum"], "Plane weight sum differs")
            if job["arguments"]["capture"]:
                require(prefix+"_fields" in arrays, "Planned raw field capture is missing")
            if prefix+"_fields" not in arrays:
                continue
            value, weights = arrays[prefix+"_fields"], arrays[prefix+"_w"]
            if part["kind"] == "reference":
                column = np.array([np.sum(weights*value[..., c])/np.sum(weights) for c in range(4)])
                reconstructed = np.stack((column, column[[1, 0, 3, 2]]*[-1, 1, -1, 1]), axis=-1)
            else:
                reconstructed = diffraction.fourier_project(value, arrays[prefix+"_x"], arrays[prefix+"_y"], weights, orders)
            close(reconstructed, fields[g, side], "Raw Fourier/reference reconstruction differs")
    return fields


def assemble_window(parts, window, diffraction):
    reference = parts[("reference", None, window)]
    columns = [parts[("input", j, window)] for j in (0, 1)]
    for column in columns:
        for key in ("device", "settings", "monitor_gaps", "layout", "orders", "dt", "time_steps", "final_time"):
            require(column[key] == reference[key], f"Partial columns differ in {key}")
    orders = tuple(diffraction.Order(**order) for order in reference["orders"])
    planes = []
    for g, gap in enumerate(reference["monitor_gaps"]):
        coefficients = np.stack([decode(column["fields"])[g] for column in columns], axis=-1)
        references = decode(reference["fields"])[g]
        r, t = diffraction.face_scattering(coefficients[0], coefficients[1], references, orders, reference["device"]["height"], gap)
        incident = np.asarray(reference["net_flux"])[g]
        net_flux = np.stack([np.asarray(column["net_flux"])[g] for column in columns], axis=-1)
        require(incident.shape == (2,) and net_flux.shape == (2, 2) and np.isfinite(incident).all()
                and np.isfinite(net_flux).all() and np.all(incident > 0), "Invalid native flux normalization")
        native_r, native_t = 1-net_flux[0]/incident[0], net_flux[1]/incident[1]
        modal_r, modal_t = np.sum(abs(r)**2, axis=(0, 1)), np.sum(abs(t)**2, axis=(0, 1))
        gram = sum(matrix.conj().T@matrix for port in (r, t) for matrix in port)
        planes.append(dict(gap=gap, reflection=encode(r), transmission=encode(t), coefficients=encode(coefficients),
            reference_fields=encode(references), reference_flux=incident.tolist(), device_net_flux=net_flux.tolist(),
            reflected_power_per_input=modal_r.tolist(), transmitted_power_per_input=modal_t.tolist(),
            flux_reflected_power_per_input=native_r.tolist(), flux_transmitted_power_per_input=native_t.tolist(),
            max_flux_amplitude_difference=float(max(np.max(abs(native_r-modal_r)), np.max(abs(native_t-modal_t)))),
            lossless_matrix_defect=float(np.linalg.norm(gram-np.eye(2), 2))))
    return dict(after_sources=window, planes=planes,
                time_records=[{key: column[key] for key in ("final_time", "time_steps", "dt")} for column in columns])


def read_job(job, plan, manifest, directory, inputs, diffraction, case_reviewer=None):
    tag, final_path = job["tag"], directory/(job["tag"]+".json")
    attempts = [row for row in manifest["completed"] if row["tag"] == tag]
    require(len(attempts) <= 1, "Duplicate attempt tags need an explicit continuation recipe")
    attempt = attempts[0] if attempts else None
    returncode = None if attempt is None else attempt.get("returncode")
    authoritative = bool(attempt and (attempt.get("output_sha256") or (returncode == 0 and "error" not in attempt)))
    final, parts, pending, measurement_review = None, {}, [], None
    if final_path.exists():
        try:
            final = inputs.read(final_path, attempt.get("output_sha256") if attempt else None, snapshot=not authoritative)
        except json.JSONDecodeError:
            require(not authoritative, "A completed final record is incomplete JSON")
            pending.append(final_path.name+": final JSON still incomplete")
        if final is not None:
            verify_metadata(final, job, plan, inputs)
    if attempt and returncode == 0 and "error" not in attempt:
        require(final is not None and attempt.get("output_sha256"), "Successful manifest entry lacks a bound final output")
    part_directory = directory/(final["partial_directory"] if final else tag+".parts")
    require(part_directory.resolve().parent == directory.resolve(), "Partial directory escapes campaign")
    bound = {row["path"]: row for row in final["checkpoint_artifacts"]} if final else {}
    paths = [part_directory/name for name in bound] if final else sorted(part_directory.glob("*.json"))
    for path in paths:
        try:
            part = inputs.read(path, bound[path.name]["sha256"] if final else None, snapshot=final is None)
        except json.JSONDecodeError:
            require(final is None, "Bound partial JSON is incomplete")
            pending.append(path.name+": checkpoint JSON still incomplete")
            continue
        if final:
            require(part["artifact"] == bound[path.name]["artifact"], "Final and partial artifact descriptors differ")
        verify_partial(path, part, job, plan, inputs, diffraction)
        key = (part["kind"], part["input"], part["after_sources"])
        require(key not in parts, "Duplicate incremental measurement")
        parts[key] = part
    windows = [window for window in job["arguments"]["windows"]
               if all((kind, column, window) in parts for kind, column in (("reference", None), ("input", 0), ("input", 1)))]
    if final:
        require(windows == job["arguments"]["windows"], "Final output has incomplete reference/input coverage")
    checkpoints = [assemble_window(parts, window, diffraction) for window in windows]
    if final:
        require(len(final["checkpoints"]) == len(checkpoints), "Final checkpoint count differs")
        for saved, rebuilt in zip(final["checkpoints"], checkpoints):
            require(saved["after_sources"] == rebuilt["after_sources"] and saved["time_records"] == rebuilt["time_records"], "Final recording times differ")
            require([plane["gap"] for plane in saved["planes"]] == job["arguments"]["gaps"], "Final checkpoint omits or reorders a planned monitor")
            for original, reconstructed in zip(saved["planes"], rebuilt["planes"]):
                for key, value in reconstructed.items():
                    close(original[key], value, "Final measurement reconstruction: "+key)
        require(len(final["execution"]) == 2, "Final output needs both input executions")
        for j, execution in enumerate(final["execution"]):
            for window in windows:
                require(execution["native_grid"] == parts[("input", j, window)]["native_grid"], "Final actual grid differs from partial")
        review_path = directory/(tag+"_measurement_review.json")
        if review_path.exists():
            try:
                measurement_review = inputs.read(review_path, snapshot=not authoritative)
            except json.JSONDecodeError:
                require(not authoritative, "A registered case has incomplete measurement-review JSON")
                pending.append(review_path.name+": measurement review JSON still incomplete")
        if measurement_review is not None:
            binding = measurement_review["stage_binding"]
            require(binding["output_sha256"] == inputs.hashes[inputs.key(final_path)], "Measurement review binds a different output")
            require(binding["case_review"] == plan["case_review"], "Measurement reviewer binding differs from the plan")
            frozen_job = deepcopy(job)
            frozen_job["ranks"] = None
            require(binding["frozen_job"] == frozen_job, "Measurement review binds a different frozen job")
            require(case_reviewer is not None, "A bound per-case reviewer is required")
            actual_review = case_reviewer.review_record(final, job, plan)
            for key in ("approved_for_continued_campaign", "native_registration", "gates", "analysis_sha256"):
                require(actual_review[key] == measurement_review[key], "Measurement review reconstruction differs: "+key)
            for key in ("maximum_plane_change", "final_window_change"):
                close(actual_review[key], measurement_review[key], "Measurement criterion readback")
            for source, value in measurement_review["analysis_sha256"].items():
                inputs.bind(source, value)
        elif attempt and returncode == 0 and "error" not in attempt:
            raise IntegrityError("Finalized successful case lacks its measurement review")
        if job.get("native_registration"):
            for descriptor in job["native_registration"].values():
                bound_record(descriptor, inputs)
    complete = bool(final is not None and measurement_review is not None and attempt is not None and returncode == 0)
    state = ("complete" if measurement_review["approved_for_continued_campaign"] else "complete_failed_measurement") if complete else "failed_attempt" if attempt and (returncode or "error" in attempt) else "partial" if parts or final or pending else "awaiting"
    reference = final or next(iter(parts.values()), None)
    record = None if reference is None else {key: reference[key] for key in ("device", "settings", "monitor_gaps", "layout", "orders")}
    if record is not None:
        record["checkpoints"] = checkpoints
    return dict(tag=tag, state=state, finalized=complete, analysis=job["analysis"], available_windows=windows,
                planned_windows=job["arguments"]["windows"], partial_count=len(parts), pending_files=pending,
                process_returncode=returncode,
                process_error=None if attempt is None else attempt.get("error"),
                measurement_review=measurement_review, record=record)


def selected_scattering(job_state, yee, *, window=None, gap=None):
    metadata, record = job_state["analysis"], job_state["record"]
    window = metadata["selected_window"] if window is None else window
    gap = metadata["selected_gap"] if gap is None else gap
    if record is None or window not in job_state["available_windows"]:
        return None
    checkpoint = next(row for row in record["checkpoints"] if row["after_sources"] == window)
    plane = next(row for row in checkpoint["planes"] if row["gap"] == gap)
    dt = checkpoint["time_records"][0]["dt"]
    require(all(row["dt"] == dt for row in checkpoint["time_records"]), "Input time steps differ")
    matrices = yee.correct_face_amplitudes(decode(plane["reflection"]), decode(plane["transmission"]),
        record["orders"], record["settings"]["resolution"], dt, gap)
    shift = np.asarray(metadata["physical_translation"])
    phase = np.exp(1j*(np.array([[order["kx"], order["ky"]] for order in record["orders"]])@shift))
    return tuple(matrix*phase[:, None, None] for matrix in matrices)


def phase_difference(left, right, minimum_power):
    values, count = [], 0
    for a, b in zip(left, right):
        ah, bh = CIRCULAR.conj().T@a@CIRCULAR, CIRCULAR.conj().T@b@CIRCULAR
        mask = (abs(ah)**2 >= minimum_power) & (abs(bh)**2 >= minimum_power)
        values.extend(abs(np.angle(ah[mask]*bh[mask].conj())).tolist())
        count += int(np.sum(mask))
    return (float(max(values)) if values else None), count


def power_observables(matrices, orders, desired_sign):
    rows = []
    zero = next(i for i, order in enumerate(orders) if (order["mx"], order["my"]) == (0, 0))
    for j, sigma in enumerate((1, -1)):
        outgoing = [matrix@CIRCULAR[:, j] for matrix in matrices]
        powers = [np.sum(abs(value)**2, axis=-1) for value in outgoing]
        helicity = [np.einsum("ab,ob->oa", CIRCULAR.conj().T, value) for value in outgoing]
        target = None if desired_sign is None else (int(desired_sign*sigma), 0)
        selected = None if target is None else next((i for i, order in enumerate(orders)
            if (order["mx"], order["my"]) == target), None)
        rows.append(dict(sigma=sigma, reflected_power=float(np.sum(powers[0])), transmitted_power=float(np.sum(powers[1])),
            total_outgoing_power=float(sum(np.sum(power) for power in powers)), zero_order_transmitted_power=float(powers[1][zero]),
            desired_order=None if target is None else list(target),
            desired_order_power=None if selected is None else float(powers[1][selected]),
            desired_opposite_helicity_power=None if selected is None else float(abs(helicity[1][selected, 1-j])**2),
            reflected_order_powers=powers[0].tolist(), transmitted_order_powers=powers[1].tolist(),
            reflected_helicity_powers=(abs(helicity[0])**2).tolist(),
            transmitted_helicity_powers=(abs(helicity[1])**2).tolist()))
    return rows


def forbidden_power(matrices, orders):
    gram = np.zeros((2, 2), complex)
    for matrix in matrices:
        for order, amplitude in zip(orders, matrix):
            if (order["mx"], order["my"]) != (0, 0):
                gram += amplitude.conj().T@amplitude
    return float(np.linalg.norm(gram, 2))


def temporal_change(state, early, late, yee):
    """Use all planned monitor gaps, matching the per-case measurement gate."""
    if state["record"] is None or early not in state["available_windows"] or late not in state["available_windows"]:
        return None
    values = []
    for gap in state["record"]["monitor_gaps"]:
        a = selected_scattering(state, yee, window=early, gap=gap)
        b = selected_scattering(state, yee, window=late, gap=gap)
        values.extend(float(np.max(abs(x-y))) for x, y in zip(a, b))
    return max(values)


def terminal_assessment(states, comparisons, controls):
    required = [row for row in comparisons if row["required_for_final_accuracy"]]
    tags = {row[side] for row in required for side in ("left", "right")}
    gates = [gate for row in required for gate in row["gates"]]
    gates += [row for row in controls if row["required_for_final_accuracy"]]
    summary = {status: sum(row["status"] == status for row in gates)
               for status in ("passed", "failed", "provisional", "unfinished")}
    cases = [dict(tag=tag, complete=states[tag]["finalized"],
                  measurement_approved=(states[tag].get("measurement_review") or {}).get("approved_for_continued_campaign") is True)
             for tag in sorted(tags)]
    native_pending = [row["id"] for row in required if row["kind"] == "primitive_supercell"
                      and row["native_registration"]["status"] != "verified"]
    passed = bool(gates and all(row["status"] == "passed" for row in gates)
                  and all(row["complete"] and row["measurement_approved"] for row in cases) and not native_pending)
    return dict(gate_summary=summary, required_cases=cases, native_pending=native_pending,
                terminal_refinement_checks_passed=passed)


def workflow_completion(manifest, states):
    available = bool(states) and all(row["finalized"] for row in states.values())
    successful = manifest["status"] == "complete" and available and all(
        (row.get("measurement_review") or {}).get("approved_for_continued_campaign") is True for row in states.values())
    return available, successful


def criterion(name, value, target, *, finalized, reason=None, **details):
    available = value is not None and np.isfinite(value)
    return dict(name=name, value=float(value) if available else None, target=target,
        status=("passed" if value <= target else "failed") if available and finalized else "provisional" if available else "unfinished",
        passed=bool(value <= target) if available else None, reason=reason, **details)


def measurement_status(*states):
    reviews = [state.get("measurement_review") for state in states]
    if any(review is not None and review.get("approved_for_continued_campaign") is False for review in reviews):
        return "failed"
    if all(state["finalized"] and review is not None and review.get("approved_for_continued_campaign") is True
           for state, review in zip(states, reviews)):
        return "passed"
    return "pending"


def comparison_rows(specification, states, yee, targets, inputs):
    left, right = states[specification["left"]], states[specification["right"]]
    a, b = selected_scattering(left, yee), selected_scattering(right, yee)
    finalized, kind = left["finalized"] and right["finalized"], specification["kind"]
    require(kind in ("grid", "control", "registration", "primitive_supercell"), "Unknown comparison kind")
    amplitude_target = targets["primitive_supercell_amplitude"] if kind == "primitive_supercell" else targets["control_change"] if kind in ("control", "registration") else targets["complex_amplitude"]
    result = dict(specification, left_resolution=left["analysis"]["resolution"], right_resolution=right["analysis"]["resolution"],
                  finalized=finalized, measurement_status=measurement_status(left, right),
                  gates=[], power_changes=[], qualified_phase_channels=0)
    require(isinstance(specification["required_for_final_accuracy"], bool), "Each comparison needs an explicit terminal-accuracy role")
    amplitude = phase = leakage = None
    if a is not None and b is not None:
        ao, bo = left["record"]["orders"], right["record"]["orders"]
        if kind == "primitive_supercell":
            az = next(i for i, order in enumerate(ao) if (order["mx"], order["my"]) == (0, 0))
            bz = next(i for i, order in enumerate(bo) if (order["mx"], order["my"]) == (0, 0))
            leakage = max(forbidden_power(a, ao), forbidden_power(b, bo))
            aa, bb = tuple(port[az:az+1] for port in a), tuple(port[bz:bz+1] for port in b)
        else:
            require(ao == bo, "A full-order comparison has different exterior channels")
            aa, bb = a, b
        amplitude = float(max(np.max(abs(x-y)) for x, y in zip(aa, bb)))
        phase, result["qualified_phase_channels"] = phase_difference(aa, bb, targets["phase_minimum_power"])
        pa = power_observables(a, ao, left["analysis"]["desired_order_sign"])
        pb = power_observables(b, bo, right["analysis"]["desired_order_sign"])
        for x, y in zip(pa, pb):
            changes = {key: y[key]-x[key] if x[key] is not None and y[key] is not None else None
                       for key in ("reflected_power", "transmitted_power", "zero_order_transmitted_power",
                                   "desired_order_power", "desired_opposite_helicity_power")}
            result["power_changes"].append(dict(sigma=x["sigma"], signed_changes=changes,
                max_transmitted_order_power_change=None if ao != bo else float(np.max(abs(np.asarray(y["transmitted_order_powers"])-x["transmitted_order_powers"])))))
    reason = "Selected complete reference/input checkpoint unavailable" if a is None or b is None else None
    result["gates"].append(criterion("complex_amplitude", amplitude, amplitude_target, finalized=finalized, reason=reason))
    result["gates"].append(criterion("qualified_phase_rad", phase, targets["qualified_phase_rad"], finalized=finalized,
        reason=reason or ("No finite channels exceed the power threshold in both records" if phase is None else None)))
    if kind == "primitive_supercell":
        result["gates"].append(criterion("forbidden_order_power", leakage, targets["forbidden_order_power"], finalized=finalized, reason=reason))
        binding = specification.get("native_review")
        native = None if binding is None else bound_record(binding, inputs)
        approved = native is not None and native.get(binding["approval_key"]) is True
        result["native_registration"] = dict(status="verified" if approved and finalized else
            "receipt_approved_fields_pending" if approved else "unfinished", binding=binding)
    return result


def historical_reference_diagnostics(binding, states, yee, targets, inputs):
    """Compare with the old finite FMM family without promoting it to a gate."""
    reference = bound_record(binding, inputs)
    for path, value in reference["source_hashes"].items():
        inputs.bind(path, value)
    mx, my = binding["truncation"]
    selected = [row for row in reference["cases"] if (row["Mx"], row["My"]) == (mx, my)]
    require(len(selected) == 1, "The historical FMM truncation is not uniquely identified")
    row, geometry = selected[0], reference["geometry"]
    reference_matrices = (np.diag([1., -1.])@decode(row["zero_order_reflection"]), decode(row["zero_order_transmission"]))
    rows = []
    for tag, state in states.items():
        if state["analysis"]["family"] not in ("aligned_primitive", "aligned_supercell"):
            continue
        matrices = selected_scattering(state, yee)
        if matrices is None:
            rows.append(dict(tag=tag, family=state["analysis"]["family"], resolution=state["analysis"]["resolution"],
                registration_family=state["analysis"].get("registration_family"), status="unfinished", amplitude_error=None, phase_error_rad=None))
            continue
        record = state["record"]
        require(record["settings"]["wavelength"] == geometry["wavelength"], "FMM diagnostic frequency differs")
        require(record["device"]["height"] == geometry["depth"] and record["device"]["period"][1] == geometry["period_y"], "FMM diagnostic height or transverse period differs")
        require(np.isclose(record["device"]["period"][0], len(record["device"]["blocks"])*geometry["period_x"], rtol=0, atol=1e-12), "FMM diagnostic primitive pitch differs")
        for block in record["device"]["blocks"]:
            require(block["size"] == [geometry["width_x"], geometry["width_y"], geometry["depth"]]
                    and block["epsilon"] == geometry["eps_in"] and block["angle_deg"] % 180 == 0, "FMM diagnostic fin geometry differs")
        zero = next(i for i, order in enumerate(record["orders"]) if (order["mx"], order["my"]) == (0, 0))
        actual = tuple(port[zero] for port in matrices)
        phase, channels = phase_difference(actual, reference_matrices, targets["phase_minimum_power"])
        rows.append(dict(tag=tag, family=state["analysis"]["family"], resolution=state["analysis"]["resolution"],
            registration_family=state["analysis"].get("registration_family"),
            status="measured_diagnostic" if state["finalized"] else "provisional_diagnostic",
            measurement_status=measurement_status(state),
            amplitude_error=float(max(np.max(abs(a-b)) for a, b in zip(actual, reference_matrices))),
            phase_error_rad=phase, qualified_phase_channels=channels))
    return dict(binding=binding, geometry=geometry, finite_family_evidence=reference["convergence"], rows=rows,
        scope="Historical finite FMM comparison only; no new independent-reference acceptance gate and no rigorous error bound.")


def analyze(plan_path, manifest_path, *, topic=TOPIC):
    inputs = Inputs(topic)
    plan, manifest = inputs.read(plan_path, snapshot=True), inputs.read(manifest_path, snapshot=True)
    require(manifest["plan"] == plan and manifest["plan_sha256"] == inputs.hashes[inputs.key(inputs.path(plan_path))], "Manifest does not bind the declared plan")
    configuration = plan["analysis"]
    targets = configuration["targets"]
    schema = validate_analysis_schema(plan)
    for path, value in plan["source_sha256"].items():
        inputs.bind(path, value)
    require(plan["source_sha256"].get(configuration["diffraction_helper"]["path"]) == configuration["diffraction_helper"]["sha256"],
            "The extraction helper is not the one bound by the numerical driver")
    require(plan["case_review"]["source_sha256"].get("yee_exterior.py") == configuration["yee_helper"]["sha256"],
            "Case admission and production analysis use different exterior-phase helpers")
    diffraction = bound_module(configuration["diffraction_helper"], inputs, "production_bound_diffraction")
    yee = bound_module(configuration["yee_helper"], inputs, "production_bound_yee")
    for source, value in plan["case_review"]["source_sha256"].items():
        inputs.bind(source, value)
    case_reviewer = bound_module(plan["case_review"]["module"], inputs, "production_bound_case_review")
    reviews = []
    for binding in configuration["measurement_reviews"]:
        review = bound_record(binding, inputs)
        require(review.get(binding["approval_key"]) is True, "A required measurement review has not passed")
        for path, value in review.get("input_sha256", {}).items():
            inputs.bind(path, value)
        reviews.append(dict(binding=binding, helper_source_sha256=review.get("helper_source_sha256")))
    require(reviews and any(row["helper_source_sha256"] == configuration["yee_helper"]["sha256"] for row in reviews), "The selected phase helper is not bound by a passed measurement review")
    tags = [job["tag"] for job in plan["jobs"]]
    require(len(tags) == len(set(tags)), "Plan job tags are not unique")
    require(set(row["tag"] for row in manifest["completed"]) <= set(tags), "Manifest contains unplanned jobs")
    historical_binding = configuration["historical_evidence"]
    historical = bound_record(historical_binding, inputs)
    historical_gates = historical["main_campaign_failed_gates"]
    require(len(historical_gates) == 15 and all(not row["passed"] for row in historical_gates), "Historical fifteen failures changed")
    states = {job["tag"]: read_job(job, plan, manifest, inputs.path(manifest_path).parent, inputs, diffraction, case_reviewer) for job in plan["jobs"]}
    comparisons = [comparison_rows(row, states, yee, targets, inputs) for row in configuration["comparisons"]]
    historical_reference = historical_reference_diagnostics(configuration["historical_aligned_reference"], states, yee, targets, inputs)
    required_tags = {row[side] for row in comparisons if row["required_for_final_accuracy"] for side in ("left", "right")}
    observables, controls = [], []
    for tag, state in states.items():
        selected = selected_scattering(state, yee)
        if selected is not None:
            record, metadata = state["record"], state["analysis"]
            row = dict(tag=tag, family=metadata["family"], role=metadata["role"], resolution=metadata["resolution"],
                finalized=state["finalized"], measurement_status=measurement_status(state),
                window=metadata["selected_window"], gap=metadata["selected_gap"],
                inputs=power_observables(selected, record["orders"], metadata["desired_order_sign"]),
                forbidden_order_power=forbidden_power(selected, record["orders"]))
            plane = next(p for cp in record["checkpoints"] if cp["after_sources"] == metadata["selected_window"]
                         for p in cp["planes"] if p["gap"] == metadata["selected_gap"])
            row.update(lossless_matrix_defect=plane["lossless_matrix_defect"],
                       native_modal_power_discrepancy=plane["max_flux_amplitude_difference"])
            observables.append(row)
        record = state["record"]
        for window in state["planned_windows"]:
            matrices = [] if record is None or window not in state["available_windows"] else [selected_scattering(state, yee, window=window, gap=gap) for gap in record["monitor_gaps"]]
            spread = None if len(matrices) < 2 else max(float(np.max(abs(a-b))) for i, left in enumerate(matrices)
                for right in matrices[i+1:] for a, b in zip(left, right))
            controls.append(dict(tag=tag, kind="planes", window=window,
                measurement_status=measurement_status(state),
                required_for_final_accuracy=tag in required_tags and window == state["analysis"]["selected_window"],
                **criterion("plane_spread", spread, targets["control_change"], finalized=state["finalized"],
                    reason="Fewer than two complete planned plane pairs" if spread is None else None)))
        for early, late in zip(state["planned_windows"], state["planned_windows"][1:]):
            change = temporal_change(state, early, late, yee)
            controls.append(dict(tag=tag, kind="time", earlier_window=early, later_window=late,
                measurement_status=measurement_status(state),
                required_for_final_accuracy=tag in required_tags and late == state["analysis"]["selected_window"],
                **criterion("window_change", change, targets["control_change"], finalized=state["finalized"],
                    reason="Required recording window unavailable" if change is None else None)))
    public_states = [{key: value for key, value in state.items() if key != "record"} for state in states.values()]
    gates = [gate for row in comparisons for gate in row["gates"]]+controls
    summary = {status: sum(row["status"] == status for row in gates) for status in ("passed", "failed", "provisional", "unfinished")}
    terminal = terminal_assessment(states, comparisons, controls)
    unresolved = ["Independent aligned-fin accuracy awaits a combined source-bound FDTD/FMM comparison with amplitude and phase gates."]
    unresolved += ["Native registration review unfinished for "+name for name in terminal["native_pending"]]
    unresolved += ["Required case not complete with passing measurement review: "+row["tag"]
                   for row in terminal["required_cases"] if not row["complete"] or not row["measurement_approved"]]
    measurements_available, workflow_complete = workflow_completion(manifest, states)
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha256(__file__),
        manifest_status=manifest["status"], campaign_complete=workflow_complete,
        planned_measurements_available=measurements_available,
        targets=targets, phase_transport=configuration["yee_helper"], measurement_reviews=reviews,
        declared_analysis_inventory=schema,
        jobs=public_states, comparisons=comparisons, observables=observables, measurement_controls=controls,
        gate_summary=summary, terminal_gate_summary=terminal["gate_summary"],
        terminal_required_cases=terminal["required_cases"],
        terminal_refinement_checks_passed=terminal["terminal_refinement_checks_passed"],
        final_accuracy_requirements_passed=False, unresolved_final_accuracy=unresolved,
        reference_accuracy_reviews=[],
        historical_aligned_reference=historical_reference,
        historical_failed_gates=historical_gates, historical_gate_scope="Fifteen Notebook05 main-campaign failures; never reclassified by fresh results.",
        input_sha256=inputs.hashes, input_snapshots=inputs.snapshots,
        snapshot_scope="Exact UTF-8 JSON text preserves the observed plan, running manifest, and unregistered JSON inputs. Verify these snapshot bytes instead of subsequently changed live paths.",
        limitations=["This analysis does not authorize further simulations or certify continuum convergence.",
            "Provisional checkpoint values do not imply a successful or fully verified MPI process.",
            "Power changes are diagnostics without a separately declared acceptance threshold.",
            "Qualified phase omits weak channels; the complex-amplitude gate includes every open channel.",
            "Exterior Yee phase and known uniform-translation phase are corrected; no device phase is fitted."])


def plot_analysis(result, directory):
    """Export readable static figures; unfinished comparisons remain visible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18, "legend.frameon": False,
        "figure.constrained_layout.use": True, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "svg.fonttype": "none", "axes.prop_cycle": matplotlib.cycler(color=["#2369b4", "#d65d34", "#13856d", "#8b55a5"])})
    directory, exported = Path(directory), []
    def point_style(row, marker, color, finalized, size=6):
        failed = row.get("measurement_status") == "failed"
        return dict(marker="x" if failed else marker, color=color,
                    markerfacecolor="none" if failed or not finalized else color,
                    markersize=max(size, 7) if failed else size, markeredgewidth=1.8 if failed else 1.)
    def comparison_label(row):
        if "label" in row:
            return row["label"]
        controls = dict(forward_courant04="Forward · Courant 0.4", forward_xy_half="Forward · half-cell transverse shift",
            forward_pml3="Forward · PML thickness 3", forward_reflection45="Forward · attenuation 10⁻⁴⁵",
            forward_bandwidth10="Forward · bandwidth 0.1")
        name = controls.get(row["id"], row["id"].replace("primitive_supercell", "Primitive ↔ supercell")
            .replace("primitive_plus", "Primitive +").replace("primitive_minus", "Primitive −")
            .replace("aligned_supercell", "Aligned supercell").replace("primitive", "Primitive")
            .replace("forward", "Forward").replace("reverse", "Reverse")
            .replace("_registrations", " · +/− registration").replace("_r", " · r"))
        return name
    def export(fig, name):
        for extension in ("png", "svg"):
            path = directory/(name+"."+extension)
            require(not path.exists(), "Analysis plots must not overwrite previous artifacts")
            fig.savefig(path, dpi=180, bbox_inches="tight")
            if extension == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
            exported.append(dict(path=path.name, sha256=sha256(path)))
        plt.close(fig)
    grid = [row for row in result["comparisons"] if row["kind"] == "grid"]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.4, .28*len(grid)+1.8)), sharey=True)
    labels = [comparison_label(row) for row in grid]
    for ax, metric, target, title in zip(axes, ("complex_amplitude", "qualified_phase_rad"),
        (result["targets"]["complex_amplitude"], result["targets"]["qualified_phase_rad"]),
        ("Every open order and both ports", "Qualified input/output helicity channels")):
        for i, row in enumerate(grid):
            gate = next(item for item in row["gates"] if item["name"] == metric)
            if gate["value"] is None:
                status = "unfinished · required" if row["required_for_final_accuracy"] else "unfinished · trajectory"
                ax.text(.98, i, status, ha="right", va="center", transform=ax.get_yaxis_transform(), color="#777777", fontsize=8)
            else:
                color = "#2369b4" if gate["passed"] else "#d65d34"
                marker = "D" if row["required_for_final_accuracy"] else "o"
                ax.semilogx(max(gate["value"], 1e-16), i, **point_style(row, marker, color, row["finalized"]))
        ax.axvline(target, color="#333333", linestyle="--", label="Unchanged target")
        ax.set_xscale("log")
        ax.set_yticks(range(len(labels)), labels)
        ax.set(title=title, xlabel="Max complex amplitude change" if metric == "complex_amplitude" else "Max phase change (rad)")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    axes[0].set_ylim(max(len(grid), 1)-.4, -.6)
    fig.suptitle("Grid refinement · diamonds: required terminal checks · circles: trajectory checks")
    fig.supxlabel("Filled: finalized; open: provisional; ×: a required case measurement check failed. Missing data are unfinished.\n"
                  "Zero or smaller-than-10⁻¹⁶ differences are shown at the plotting floor; JSON values are unchanged.", fontsize=9)
    export(fig, "grid_and_phase_convergence")
    reference = result.get("historical_aligned_reference")
    if reference:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.7))
        rows = reference["rows"]
        families = sorted({(row["family"], row.get("registration_family") or "unspecified") for row in rows})
        for family, registration in families:
            selected = sorted([row for row in rows if row["family"] == family and
                (row.get("registration_family") or "unspecified") == registration], key=lambda row: row["resolution"])
            label = family.replace("aligned_", "").replace("_", " ")+" · "+registration
            for ax, key in zip(axes[:2], ("amplitude_error", "phase_error_rad")):
                measured = [row for row in selected if row[key] is not None]
                if measured:
                    line, = ax.semilogy([row["resolution"] for row in measured], [max(row[key], 1e-16) for row in measured], "-", label=label)
                    for row in measured:
                        ax.plot(row["resolution"], max(row[key], 1e-16),
                                **point_style(row, "o", line.get_color(), row["status"] == "measured_diagnostic"))
        terminal = [row for row in grid if row["required_for_final_accuracy"] and row["left"].startswith("primitive_")]
        for registration, marker in (("plus", "o"), ("minus", "s")):
            selected = [row for row in terminal if row["left"].endswith("_"+registration)]
            measured = [(row, next(g for g in row["gates"] if g["name"] == "complex_amplitude")) for row in selected]
            measured = [(row, gate) for row, gate in measured if gate["value"] is not None]
            if measured:
                line, = axes[2].semilogy([row["right_resolution"] for row, _ in measured],
                    [max(gate["value"], 1e-16) for _, gate in measured], "-", label=registration+" registration")
                for row, gate in measured:
                    axes[2].plot(row["right_resolution"], max(gate["value"], 1e-16),
                                 **point_style(row, marker, line.get_color(), row["finalized"]))
        for ax, target, title, ylabel in zip(axes, (result["targets"]["complex_amplitude"], result["targets"]["qualified_phase_rad"], result["targets"]["complex_amplitude"]),
            ("Historical M13 comparison", "Historical M13 qualified phase", "Two terminal successive changes"),
            ("Max m0 complex amplitude difference", "Max phase difference (rad)", "Max complex amplitude change")):
            ax.axhline(target, linestyle="--", color="#555555")
            ax.set_yscale("log")
            ax.set(xlabel="Grid points per vacuum wavelength", ylabel=ylabel, title=title)
            if rows:
                ax.set_xlim(min(row["resolution"] for row in rows)-5, max(row["resolution"] for row in rows)+5)
            if not ax.lines[:-1]:
                ax.text(.5, .5, "Awaiting completed checkpoints", ha="center", va="center", transform=ax.transAxes, color="#777777")
            else:
                ax.legend(fontsize=8)
            ax.yaxis.set_minor_formatter(NullFormatter())
        fig.supxlabel("Open: provisional; filled: finalized; ×: a case measurement check failed.\n"
                      "Left panels compare with a finite FMM family; strengthened independent-reference accuracy remains separate.", fontsize=9)
        export(fig, "aligned_reference_and_terminal_changes")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True)
    rows = [row for row in result["observables"] if row["role"] == "baseline"]
    for ax, sigma in zip(axes, (1, -1)):
        for family in sorted({row["family"] for row in rows}):
            selected = sorted([row for row in rows if row["family"] == family], key=lambda row: row["resolution"])
            desired = [next(item for item in row["inputs"] if item["sigma"] == sigma)["desired_order_power"] for row in selected]
            if not any(value is not None for value in desired):
                continue
            x = [row["resolution"] for row in selected]
            line, = ax.plot(x, desired, "-", label=family.replace("_", " "))
            color = line.get_color()
            converted = [next(item for item in row["inputs"] if item["sigma"] == sigma)["desired_opposite_helicity_power"] for row in selected]
            ax.plot(x, converted, ":", color=color, alpha=.85)
            for resolution, total, helicity, row in zip(x, desired, converted, selected):
                ax.plot(resolution, total, **point_style(row, "o", color, row["finalized"]))
                ax.plot(resolution, helicity, **point_style(row, "s", color, row["finalized"], 4))
        ax.set(xlabel="Grid points per vacuum wavelength", title=f"Incident $C_{{{sigma:+d}}}$", ylabel="Fraction of incident power")
        planned = [row["analysis"]["resolution"] for row in result.get("jobs", []) if row["analysis"]["desired_order_sign"] is not None]
        if planned:
            ax.set_xlim(min(planned)-5, max(planned)+5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, "Awaiting completed checkpoints", ha="center", va="center", transform=ax.transAxes, color="#777777")
    fig.suptitle("Desired-order power (solid) and opposite-helicity part (dotted) · no renormalization")
    fig.supxlabel("Open: provisional; filled: finalized; ×: a case measurement check failed.", fontsize=9)
    export(fig, "desired_order_power")
    changed = [row for row in result["comparisons"] if row["power_changes"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.3, .28*len(changed)+1.7)), sharey=True)
    labels = [comparison_label(row) for row in changed]
    for ax, sigma in zip(axes, (1, -1)):
        for key, marker, label in (("desired_order_power", "o", "Desired order"),
                                    ("zero_order_transmitted_power", "s", "Undeflected"),
                                    ("reflected_power", "^", "Total reflected")):
            points = [(i, next(item for item in row["power_changes"] if item["sigma"] == sigma)["signed_changes"][key]) for i, row in enumerate(changed)]
            points = [(i, value) for i, value in points if value is not None]
            line, = ax.plot([], [], marker, label=label)
            for i, value in points:
                ax.plot(100*value, i, **point_style(changed[i], marker, line.get_color(), changed[i]["finalized"]))
        ax.axvline(0, color="#444444", linewidth=1)
        ax.set(xlabel="Right minus left power (percentage points)", title=f"Incident $C_{{{sigma:+d}}}$")
        ax.set_yticks(range(len(labels)), labels)
        if not changed:
            ax.text(.5, .5, "Awaiting both comparison endpoints", ha="center", va="center", transform=ax.transAxes, color="#777777")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.suptitle("Direct observable changes · open: provisional · filled: finalized · ×: measurement failure\nDiagnostics, not extra acceptance criteria")
    export(fig, "power_changes_both_helicities")
    history = result.get("historical_failed_gates", [])
    if history:
        fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
        for ax, category, title in zip(axes, ("grid", "boundary_or_time_step", "aligned_reference"),
                                       ("Grid trajectory", "Settings sensitivity", "Aligned FMM reference")):
            selected = [row for row in history if row["category"] == category]
            ax.semilogx([row["value"]/row["target"] for row in selected], range(len(selected)), "o", color="#d65d34")
            ax.axvline(1, color="#333333", linestyle="--")
            ax.set_yticks(range(len(selected)), [row["name"].replace("qualified phase", "phase") for row in selected], fontsize=8)
            ax.invert_yaxis()
            ax.set(title=title, xlabel="Original value / original target")
            ax.set_xticks([1, 2, 5, 10, 20], [1, 2, 5, 10, 20])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="y", visible=False)
        fig.suptitle("Historical Notebook05 failures · preserved independently of fresh terminal evidence")
        export(fig, "historical_fifteen_failures")
    controls = [(comparison_label(row), dict(gate, required_for_final_accuracy=row["required_for_final_accuracy"],
                                             measurement_status=row.get("measurement_status")))
                for row in result["comparisons"] if row["kind"] != "grid" for gate in row["gates"]]
    controls += [(f"{row['tag']} · {row['kind']} · "+(f"window {row['window']:g}" if row["kind"] == "planes" else f"{row['earlier_window']:g}→{row['later_window']:g}"), row) for row in result["measurement_controls"]]
    # Split long control inventories into readable pages while retaining every row.
    for page, start in enumerate(range(0, max(1, len(controls)), 28), 1):
        selected = controls[start:start+28]
        fig, ax = plt.subplots(figsize=(11.5, max(3.5, .24*len(selected)+1.5)))
        for i, (_, gate) in enumerate(selected):
            if gate["value"] is None:
                status = "unfinished · required" if gate.get("required_for_final_accuracy") else "unfinished · trajectory"
                ax.text(.98, i, status, transform=ax.get_yaxis_transform(), ha="right", va="center", color="#777777", fontsize=8)
            else:
                color = "#2369b4" if gate["passed"] else "#d65d34"
                marker = "D" if gate.get("required_for_final_accuracy") else "o"
                ax.semilogx(max(gate["value"]/gate["target"], 1e-12), i,
                            **point_style(gate, marker, color, gate["status"] != "provisional"))
        ax.axvline(1, color="#333333", linestyle="--")
        ax.set_xscale("log")
        ax.set_yticks(range(len(selected)), [label+" · "+gate["name"].replace("_", " ") for label, gate in selected])
        ax.invert_yaxis()
        ax.set_ylim(max(len(selected), 1)-.4, -.6)
        ax.set(xlabel="Measured change divided by its declared target", title=f"Control and measurement checks · page {page}")
        fig.supxlabel("Diamonds: required checks; circles: trajectory checks; open: provisional; ×: case measurement failure.\n"
                      "Ratios below 10⁻¹² are shown at the plotting floor; exact values remain in JSON.", fontsize=8)
        ax.grid(axis="y", visible=False)
        export(fig, f"controls_{page:02d}")
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", "--plan", dest="plan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    arguments = parser.parse_args()
    result = analyze(arguments.plan, arguments.manifest)
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    result["figures"] = [] if arguments.no_plots else plot_analysis(result, arguments.output_dir)
    with (arguments.output_dir/"analysis.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(path=str(arguments.output_dir/"analysis.json"), campaign_complete=result["campaign_complete"],
                         gates=result["gate_summary"])))


if __name__ == "__main__":
    main()
