"""Read-only numerical and artifact validation for the strengthened fin FMM study.

Finite truncation agreement is reported separately from artifact integrity and
does not certify a continuum error bound. No eigensolves run in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TOPIC = next(p for p in Path(__file__).resolve().parents
             if (p/"campaigns/patterned_fmm_reference.py").is_file())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode(value):
    raw = np.asarray(value, float)
    if raw.shape != (2, 2, 2) or not np.isfinite(raw).all():
        raise ValueError("Expected finite 2x2 complex matrix in real/imaginary pairs")
    return raw[..., 0]+1j*raw[..., 1]


def matrices(row):
    return decode(row["R_lab"]), decode(row["T_lab"])


def circular(transmission):
    basis = np.array([[1., 1.], [1j, -1j]])/np.sqrt(2)
    return basis.conj().T@transmission@basis


def compare(left, right, thresholds):
    """Direct matrix and observable phase changes; no eigenphase or global fit."""
    a, b = matrices(left), matrices(right)
    changes = {name: float(np.max(abs(y-x))) for name, x, y in zip(("R", "T"), a, b)}
    phases = []
    ca, cb = circular(a[1]), circular(b[1])
    for incoming in (0, 1):
        for outgoing in (0, 1):
            first, last = ca[outgoing, incoming], cb[outgoing, incoming]
            power = float(min(abs(first)**2, abs(last)**2))
            observed = power >= thresholds["phase_minimum_power"]
            delta = float(abs(np.angle(last/first))) if observed else None
            phases.append(dict(input_sigma=(1, -1)[incoming], output_sigma=(1, -1)[outgoing],
                channel="co" if incoming == outgoing else "cross", minimum_power=power,
                observable=observed, phase_change_rad=delta,
                passed=bool(observed and delta <= thresholds["reference_phase_rad"])))
    amplitude = max(changes.values())
    return dict(left=left["id"], right=right["id"], port_maximum_complex_change=changes,
        maximum_complex_change=amplitude, amplitude_passed=bool(amplitude <= thresholds["reference_amplitude"]),
        transmission_circular_channels=phases, qualified_phase_passed=all(row["passed"] for row in phases))


def convergence(rows, plan):
    by_id = {row["id"]: row for row in rows if row["kind"] == "fin"}
    comparisons = []
    for specification in plan["comparisons"]:
        left, right = specification["left"], specification["right"]
        value = dict(specification)
        if left in by_id and right in by_id:
            value.update(compare(by_id[left], by_id[right], plan["thresholds"]))
            value["available"] = True
        else:
            value.update(available=False, amplitude_passed=False, qualified_phase_passed=False)
        comparisons.append(value)
    required = [row for row in comparisons if row["required"]]
    families = {row["family"] for row in required}
    covered = {"square", "x_rectangle", "y_rectangle", "axis", "parity", "terminal_envelope"} <= families
    complete = all(row["id"] in by_id for row in plan["cases"] if row["kind"] == "fin")
    amplitude = covered and complete and all(row["available"] and row["amplitude_passed"] for row in required)
    phase = covered and complete and all(row["available"] and row["qualified_phase_passed"] for row in required)
    return dict(comparisons=comparisons, complete=complete, required_families_present=covered,
        amplitude_target_met=bool(amplitude), qualified_phase_target_met=bool(phase),
        selected_reference_id=plan["selected_reference_id"] if amplitude and phase else None,
        largest_available_id=max(by_id, key=lambda key: by_id[key]["fourier_orders"]) if by_id else None,
        interpretation="Agreement of the predeclared finite truncations is not a rigorous continuum error bound.")


def validate(directory):
    directory = Path(directory)
    plan_path, manifest_path = directory/"plan.json", directory/"manifest.json"
    plan, manifest = json.loads(plan_path.read_text()), json.loads(manifest_path.read_text())
    checks = []

    def check(name, result):
        checks.append(dict(name=name, passed=bool(result)))

    check("plan_hash", digest(plan_path) == manifest["plan_sha256"])
    check("start_hash", digest(directory/"start.json") == manifest["start_sha256"])
    check("processes_complete", manifest["status"] == "processes_complete")
    check("source_unchanged_report", manifest["source_hashes_unchanged"])
    for path, expected in plan["source_sha256"].items():
        check("current_source_hash:"+path, digest(TOPIC/path) == expected)
    history_path = TOPIC/plan["historical_input"]["path"]
    check("historical_input_hash", digest(history_path) == plan["historical_input"]["sha256"])
    history = json.loads(history_path.read_text())
    for name in ("../fourier_modal/crossed.py", "../fourier_modal/fmm.py"):
        check("historical_solver_hash:"+name, history["source_hashes"][name] == plan["source_sha256"][name])
    rows = []
    expected_cases = {row["id"]: row for row in plan["cases"]}
    seen = set()
    for entry in manifest["completed"]:
        identifier, path = entry["id"], directory/entry["file"]
        if path.parent.resolve() != directory.resolve():
            raise ValueError("Case artifacts must stay in their campaign directory")
        row = json.loads(path.read_text())
        check(identifier+":hash", digest(path) == entry["sha256"])
        check(identifier+":planned_unique", identifier in expected_cases and identifier not in seen)
        seen.add(identifier)
        check(identifier+":identity", all(row[key] == expected_cases[identifier][key] for key in ("id", "kind", "Mx", "My")))
        execution_path = directory/(identifier+".execution.json")
        execution = json.loads(execution_path.read_text())
        check(identifier+":execution_hash", digest(execution_path) == entry["execution_sha256"])
        check(identifier+":exit", execution["returncode"] == 0 and execution["error"] is None)
        check(identifier+":source_hashes", row["source_sha256"] == plan["source_sha256"])
        check(identifier+":one_thread", all(value == "1" for value in row["thread_environment"].values()))
        r, t = matrices(row)
        check(identifier+":finite", np.isfinite(r).all() and np.isfinite(t).all())
        count = (2*row["Mx"]+1)*(2*row["My"]+1)
        check(identifier+":dimensions", (row["fourier_orders"], row["eigenproblem_dimension"],
            row["largest_interface_linear_system_dimension"]) == (count, 2*count, 4*count))
        check(identifier+":zero_order", row["zero_order_indices"] == [count//2, count+count//2] and row["propagating_order_count"] == 1)
        check(identifier+":reflected_basis", np.max(abs(decode(row["R_outgoing"])-np.diag([1., -1.])@r)) <= 2e-14)
        check(identifier+":transmitted_basis", np.max(abs(decode(row["T_outgoing"])-t)) <= 2e-14)
        check(identifier+":circular_basis", np.max(abs(decode(row["T_circular"])-circular(t))) <= 2e-14)
        defect = float(np.linalg.norm(r.conj().T@r+t.conj().T@t-np.eye(2), 2))
        check(identifier+":flux_readback", abs(row["flux_operator_defect"]-defect) <= 2e-14)
        check(identifier+":reflected_power_readback", np.max(abs(np.sum(abs(r)**2, axis=0)-row["reflected_power_per_linear_input"])) <= 2e-14)
        check(identifier+":transmitted_power_readback", np.max(abs(np.sum(abs(t)**2, axis=0)-row["transmitted_power_per_linear_input"])) <= 2e-14)
        expected_geometry = dict(plan["geometry"])
        if row["kind"] == "vacuum":
            expected_geometry["eps_in"] = expected_geometry["eps_out"]
        elif row["kind"] == "slab":
            expected_geometry.update(width_x=expected_geometry["period_x"], width_y=expected_geometry["period_y"])
        check(identifier+":geometry", row["physical_geometry"] == expected_geometry)
        rows.append(row)
    check("all_planned_cases_present", seen == set(expected_cases))
    scientific = []
    for row in rows:
        r, t = matrices(row)
        if row["kind"] != "fin":
            g = row["physical_geometry"]
            n, k0 = np.sqrt(g["eps_in"]), 2*np.pi/g["wavelength"]
            rho, prop = (1-n)/(1+n), np.exp(1j*k0*n*g["depth"])
            er, et = rho*(1-prop*prop)/(1-rho*rho*prop*prop), (1-rho*rho)*prop/(1-rho*rho*prop*prop)
            error = float(max(np.max(abs(r-er*np.eye(2))), np.max(abs(t-et*np.eye(2)))))
            scientific.append(dict(name=row["id"]+":analytic", value=error,
                target=plan["thresholds"]["analytic_control"], passed=error <= plan["thresholds"]["analytic_control"]))
        for name, value in (("flux", float(np.linalg.norm(r.conj().T@r+t.conj().T@t-np.eye(2), 2))),
                            ("mirror_symmetry", float(max(abs(r[0, 1]), abs(r[1, 0]), abs(t[0, 1]), abs(t[1, 0]))))):
            target = plan["thresholds"]["flux_defect" if name == "flux" else "symmetry"]
            scientific.append(dict(name=row["id"]+":"+name, value=value, target=target, passed=value <= target))
    anchor = next((r for r in rows if r["id"] == "fin_Mx13_My13"), None)
    old_anchor = next(r for r in history["cases"] if r["Mx"] == 13 and r["My"] == 13)
    if anchor is not None:
        r, t = matrices(anchor)
        delta = float(max(np.max(abs(r-decode(old_anchor["zero_order_reflection"]))),
                          np.max(abs(t-decode(old_anchor["zero_order_transmission"])))))
        scientific.append(dict(name="historical_M13_reproduction", value=delta,
            target=plan["thresholds"]["historical_reproduction"], passed=delta <= plan["thresholds"]["historical_reproduction"]))
    conv = convergence(rows, plan)
    artifact_passed = all(row["passed"] for row in checks)
    scientific_passed = artifact_passed and all(row["passed"] for row in scientific) and conv["amplitude_target_met"] and conv["qualified_phase_target_met"]
    return dict(schema_version=1, artifact_checks=checks, artifact_checks_passed=artifact_passed,
        scientific_checks=scientific, convergence=conv, scientific_targets_met=bool(scientific_passed),
        input_sha256={str(path.resolve()): digest(path) for path in (plan_path, manifest_path, history_path)},
        validator_sha256=digest(__file__),
        grid_registration_interpretation=plan["grid_registration_interpretation"], limits=plan["limits"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = validate(args.directory)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({key: result[key] for key in ("artifact_checks_passed", "scientific_targets_met")}))
    if not result["artifact_checks_passed"]:
        raise SystemExit(1)
    if not result["scientific_targets_met"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
