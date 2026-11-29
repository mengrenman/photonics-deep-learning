"""Lightweight campaign, basis, and gate tests; no FMM eigensolves."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


TOPIC = Path(__file__).resolve().parents[1]/"notebooks/geometric_phase"


def load(name):
    specification = importlib.util.spec_from_file_location(name, TOPIC/"campaigns"/(name+".py"))
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


runner = load("convergence_aligned_fmm")
validator = load("validate_aligned_fmm")


def planned():
    plan = json.loads((TOPIC/"campaigns/convergence_aligned_fmm_plan.json").read_text())
    # Tests bind the files being tested, even before the final plan freeze.
    plan["source_sha256"] = {name: runner.digest(TOPIC/name) for name in plan["source_sha256"]}
    return plan


def row(mx, my, transmission=None):
    reflection = np.zeros((2, 2), complex)
    if transmission is None:
        transmission = np.diag([.8+.2j, .3-.6j])
    return dict(id=f"fin_Mx{mx}_My{my}", kind="fin", Mx=mx, My=my,
        fourier_orders=(2*mx+1)*(2*my+1), R_lab=runner.complex_json(reflection),
        T_lab=runner.complex_json(transmission))


def test_plan_binds_fixed_geometry_and_distinct_truncation_families(tmp_path):
    plan = planned()
    path = tmp_path/"plan.json"
    runner.write_new(path, plan)
    bound = runner.read_plan(path)
    assert bound["geometry"] == runner.GEOMETRY
    assert len(bound["cases"]) == 15
    assert bound["resource_policy"]["case_wall_seconds"] == 1800
    assert bound["thresholds"]["reference_amplitude"] == .0002
    assert {row["family"] for row in bound["comparisons"] if row["required"]} == {
        "square", "x_rectangle", "y_rectangle", "axis", "parity", "terminal_envelope"}


@pytest.mark.parametrize("mutation", ["geometry", "duplicate", "case", "controls", "threads", "memory", "threshold", "comparison", "source", "history"])
def test_plan_rejects_unbound_or_invalid_inputs(tmp_path, mutation):
    plan = planned()
    if mutation == "geometry":
        plan["geometry"]["depth"] = .44
    elif mutation == "duplicate":
        plan["cases"].append(plan["cases"][-1])
    elif mutation == "case":
        plan["cases"][-1]["Mx"] = 0
    elif mutation == "controls":
        plan["cases"][:2] = plan["cases"][1::-1]
    elif mutation == "threads":
        plan["resource_policy"]["blas_threads"] = 2
    elif mutation == "memory":
        plan["resource_policy"]["address_space_limit_bytes"] = -1
    elif mutation == "threshold":
        plan["thresholds"]["reference_amplitude"] = float("inf")
    elif mutation == "comparison":
        plan["comparisons"][0]["right"] = plan["comparisons"][0]["left"]
    elif mutation == "source":
        plan["source_sha256"]["../fourier_modal/crossed.py"] = "0"*64
    elif mutation == "history":
        plan["historical_input"]["sha256"] = "0"*64
    path = tmp_path/"bad.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        runner.read_plan(path)


def test_matrix_difference_measures_complex_phase_not_just_power():
    left = row(19, 19)
    right = row(21, 21, validator.decode(left["T_lab"])*np.exp(.002j))
    compared = validator.compare(left, right, planned()["thresholds"])
    assert compared["maximum_complex_change"] > .001
    assert not compared["amplitude_passed"]
    assert not compared["qualified_phase_passed"]
    for channel in compared["transmission_circular_channels"]:
        assert channel["phase_change_rad"] == pytest.approx(.002, abs=1e-15)


def test_wrapped_phase_and_unobservable_channel_are_distinct():
    left = row(19, 19, np.diag([np.exp(1j*(np.pi-1e-4)), .4]))
    right = row(21, 21, np.diag([np.exp(1j*(-np.pi+1e-4)), .4]))
    compared = validator.compare(left, right, planned()["thresholds"])
    assert compared["qualified_phase_passed"]
    identity = row(21, 21, np.eye(2))
    quiet = validator.compare(identity, identity, planned()["thresholds"])
    assert quiet["amplitude_passed"]
    assert not quiet["qualified_phase_passed"]
    assert all(c["phase_change_rad"] is None for c in quiet["transmission_circular_channels"] if c["channel"] == "cross")


def test_all_terminal_families_are_required_even_when_squares_agree():
    plan = planned()
    rows = [row(case["Mx"], case["My"]) for case in plan["cases"] if case["kind"] == "fin"]
    assert validator.convergence(rows, plan)["amplitude_target_met"]
    assert validator.convergence(rows, plan)["qualified_phase_target_met"]
    squares = [case for case in rows if case["Mx"] == case["My"]]
    assert not validator.convergence(squares, plan)["amplitude_target_met"]
    bad = next(case for case in rows if case["Mx"] == 17 and case["My"] == 21)
    bad["T_lab"] = runner.complex_json(validator.decode(bad["T_lab"])+.0003*np.eye(2))
    assert not validator.convergence(rows, plan)["amplitude_target_met"]


def test_family_labels_cannot_make_one_ladder_sufficient():
    plan = planned()
    plan["comparisons"] = [c for c in plan["comparisons"] if c["family"] == "square"]
    rows = [row(case["Mx"], case["My"]) for case in plan["cases"] if case["kind"] == "fin"]
    result = validator.convergence(rows, plan)
    assert not result["required_families_present"]
    assert result["selected_reference_id"] is None


@pytest.mark.parametrize("value", [np.zeros((2, 2)), np.full((2, 2, 2), np.nan)])
def test_invalid_matrix_shape_or_values_rejected(value):
    with pytest.raises(ValueError):
        validator.decode(value)


def test_output_never_overwrites_and_rejects_nonfinite_json(tmp_path):
    path = tmp_path/"receipt.json"
    runner.write_new(path, {"value": 1})
    with pytest.raises(FileExistsError):
        runner.write_new(path, {"value": 2})
    assert json.loads(path.read_text()) == {"value": 1}
    with pytest.raises(ValueError):
        runner.write_new(tmp_path/"bad.json", {"value": np.nan})
    assert not (tmp_path/"bad.json").exists()


def test_worker_installs_bounds_before_solver_import(monkeypatch):
    bounds = []
    monkeypatch.setattr(runner.resource, "setrlimit", lambda which, value: bounds.append((which, value)))
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    plan = planned()
    with pytest.raises(ValueError, match="one numerical thread"):
        runner.solve_case(plan["cases"][0], plan)
    assert bounds == [(runner.resource.RLIMIT_AS, (16*1024**3, 16*1024**3)),
                      (runner.resource.RLIMIT_CPU, (1800, 1800))]


def test_low_memory_admission_preserves_failure_without_starting_solver(tmp_path, monkeypatch):
    plan = planned()
    path = tmp_path/"plan.json"
    runner.write_new(path, plan)
    monkeypatch.setattr(runner.os, "sched_getaffinity", lambda pid: {1})
    monkeypatch.setattr(runner.os, "sched_setaffinity", lambda pid, cpus: None)
    monkeypatch.setattr(runner, "available_memory", lambda: 1)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: pytest.fail("A solver must not start"))
    destination = tmp_path/"new"
    with pytest.raises(RuntimeError, match="stopped"):
        runner.run(path, destination, [1])
    manifest = json.loads((destination/"manifest.json").read_text())
    assert manifest["failure"]["reason"] == "insufficient_host_memory"
    assert manifest["completed"] == []
    assert (destination/"vacuum_Mx3_My3.failure.json").is_file()


def test_existing_campaign_refused_before_any_solver(tmp_path, monkeypatch):
    plan = planned()
    path = tmp_path/"plan.json"
    runner.write_new(path, plan)
    monkeypatch.setattr(runner.os, "sched_getaffinity", lambda pid: {1})
    monkeypatch.setattr(runner.os, "sched_setaffinity", lambda pid, cpus: None)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: pytest.fail("A solver must not start"))
    with pytest.raises(FileExistsError):
        runner.run(path, tmp_path, [1])


def synthetic_artifacts(directory):
    """Create a consistent artifact fixture from analytic controls and saved M13.

    Every synthetic fin row deliberately reuses the historical M13 matrices;
    this exercises the readback contract without claiming higher-order solves.
    """
    plan = planned()
    runner.write_new(directory/"plan.json", plan)
    runner.write_new(directory/"start.json", {"synthetic_test_fixture": True})
    history = json.loads((TOPIC/plan["historical_input"]["path"]).read_text())
    anchor = next(r for r in history["cases"] if r["Mx"] == r["My"] == 13)
    completed = []
    for case in plan["cases"]:
        g = dict(plan["geometry"])
        if case["kind"] == "vacuum":
            g["eps_in"] = g["eps_out"]
        elif case["kind"] == "slab":
            g.update(width_x=g["period_x"], width_y=g["period_y"])
        if case["kind"] == "fin":
            r = validator.decode(anchor["zero_order_reflection"])
            t = validator.decode(anchor["zero_order_transmission"])
        else:
            n, k0 = np.sqrt(g["eps_in"]), 2*np.pi/g["wavelength"]
            rho, prop = (1-n)/(1+n), np.exp(1j*k0*n*g["depth"])
            r = np.eye(2)*rho*(1-prop*prop)/(1-rho*rho*prop*prop)
            t = np.eye(2)*(1-rho*rho)*prop/(1-rho*rho*prop*prop)
        count = (2*case["Mx"]+1)*(2*case["My"]+1)
        fixture = dict(**case, R_lab=runner.complex_json(r), T_lab=runner.complex_json(t),
            R_outgoing=runner.complex_json(np.diag([1., -1.])@r), T_outgoing=runner.complex_json(t),
            T_circular=runner.complex_json(validator.circular(t)), source_sha256=plan["source_sha256"],
            thread_environment={key: "1" for key in runner.THREAD_VARIABLES}, physical_geometry=g,
            fourier_orders=count, eigenproblem_dimension=2*count, largest_interface_linear_system_dimension=4*count,
            zero_order_indices=[count//2, count+count//2], propagating_order_count=1,
            flux_operator_defect=float(np.linalg.norm(r.conj().T@r+t.conj().T@t-np.eye(2), 2)),
            reflected_power_per_linear_input=np.sum(abs(r)**2, axis=0).tolist(),
            transmitted_power_per_linear_input=np.sum(abs(t)**2, axis=0).tolist())
        path = directory/(case["id"]+".json")
        execution = directory/(case["id"]+".execution.json")
        runner.write_new(path, fixture)
        runner.write_new(execution, dict(returncode=0, error=None))
        completed.append(dict(id=case["id"], file=path.name, sha256=runner.digest(path),
                              execution_sha256=runner.digest(execution)))
    runner.write_new(directory/"manifest.json", dict(status="processes_complete", completed=completed,
        source_hashes_unchanged=True, plan_sha256=runner.digest(directory/"plan.json"),
        start_sha256=runner.digest(directory/"start.json")))


def test_full_validator_recomputes_bases_controls_and_all_required_gates(tmp_path):
    synthetic_artifacts(tmp_path)
    result = validator.validate(tmp_path)
    assert result["artifact_checks_passed"]
    assert result["scientific_targets_met"]
    assert result["convergence"]["selected_reference_id"] == "fin_Mx21_My21"
    assert len(result["convergence"]["comparisons"]) == 22


def test_validator_detects_hash_tampering_even_with_unchanged_numerical_values(tmp_path):
    synthetic_artifacts(tmp_path)
    path = tmp_path/"fin_Mx21_My21.json"
    value = json.loads(path.read_text())
    value["unbound_annotation"] = "tampered"
    path.write_text(json.dumps(value))
    result = validator.validate(tmp_path)
    assert not result["artifact_checks_passed"]
    assert not result["scientific_targets_met"]
    assert any(r["name"] == "fin_Mx21_My21:hash" and not r["passed"] for r in result["artifact_checks"])
