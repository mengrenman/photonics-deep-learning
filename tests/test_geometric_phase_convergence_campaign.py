"""Prerequisite admission and argument parsing without MPI simulations."""
import argparse
import importlib.util
import json
from pathlib import Path

import pytest


SOURCE = (Path(__file__).resolve().parents[1] / "notebooks/geometric_phase/campaigns/run_convergence.py")
SPEC = importlib.util.spec_from_file_location("convergence_campaign", SOURCE)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


@pytest.fixture
def plan(tmp_path):
    source = tmp_path / "driver.py"
    source.write_text("# frozen fixture\n")
    return dict(phase="prerequisite", cpus=[0, 4], driver="driver.py",
                source_sha256={"driver.py": RUNNER.digest(source)},
                memory_budget_gib=8, minimum_available_gib=16,
                jobs=[dict(tag="control", ranks=2, timeout_seconds=60, arguments={})])


def test_production_requires_passing_hash_bound_prerequisite(plan, tmp_path):
    plan["phase"] = "convergence"
    with pytest.raises(ValueError, match="passing prerequisite"):
        RUNNER.verify_plan(plan, tmp_path, [0, 4])
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(dict(approved_for_long_campaign=False)))
    plan["prerequisites"] = [dict(path="gate.json", sha256=RUNNER.digest(gate))]
    with pytest.raises(ValueError, match="did not approve"):
        RUNNER.verify_plan(plan, tmp_path, [0, 4])
    gate.write_text(json.dumps(dict(approved_for_long_campaign=True)))
    with pytest.raises(ValueError, match="receipt hash differs"):
        RUNNER.verify_plan(plan, tmp_path, [0, 4])
    plan["prerequisites"][0]["sha256"] = RUNNER.digest(gate)
    assert RUNNER.verify_plan(plan, tmp_path, [0, 4]) == [0, 4]


def test_source_mutation_rejected_before_dispatch(plan, tmp_path):
    (tmp_path / "driver.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="source hash differs"):
        RUNNER.verify_plan(plan, tmp_path, [0, 4])


@pytest.mark.parametrize("cpus", [[0, 0], [0, 8], []])
def test_unavailable_or_duplicate_cpu_assignment_rejected(plan, tmp_path, cpus):
    plan["cpus"] = cpus
    with pytest.raises(ValueError, match="CPU assignments"):
        RUNNER.verify_plan(plan, tmp_path, [0, 4])


def test_negative_scientific_scalar_and_monitor_list_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shift-x", type=float)
    parser.add_argument("--gaps", nargs="+", type=float)
    parser.add_argument("--capture", action="store_true")
    actual = parser.parse_args(RUNNER.job_arguments(dict(shift_x=-1e-9, gaps=[.6, .8, 1.], capture=False)))
    assert vars(actual) == dict(shift_x=-1e-9, gaps=[.6, .8, 1.], capture=False)


def test_incremental_artifact_mutation_is_rejected(plan, tmp_path):
    parts = tmp_path / "case.parts"
    parts.mkdir()
    array = parts / "fields.npz"
    array.write_bytes(b"fixture array bytes")
    descriptor = dict(path=array.name, sha256=RUNNER.digest(array))
    partial = parts / "window.json"
    partial.write_text(json.dumps(dict(artifact=descriptor)))
    data = dict(provenance=dict(driver_sha256=plan["source_sha256"]["driver.py"],
        source_sha256={str((tmp_path / "driver.py").resolve()): RUNNER.digest(tmp_path / "driver.py")}),
        mpi_ranks=[dict(cpu_affinity=[0]), dict(cpu_affinity=[4])], partial_directory=parts.name,
        checkpoint_artifacts=[dict(path=partial.name, sha256=RUNNER.digest(partial), artifact=descriptor)])
    RUNNER.verify_output(tmp_path / "case.json", data, plan, [0, 4], tmp_path)
    array.write_bytes(b"corrupted fixture")
    with pytest.raises(ValueError, match="array artifact"):
        RUNNER.verify_output(tmp_path / "case.json", data, plan, [0, 4], tmp_path)


def test_service_accounting_uses_dedicated_cgroup(tmp_path):
    membership = "0::/user.slice/app.slice/photonics-convergence-test.service\n"
    directory = RUNNER.service_directory(membership, tmp_path)
    directory.mkdir(parents=True)
    (directory / "memory.current").write_text("123456\n")
    (directory / "memory.peak").write_text("234567\n")
    (directory / "cgroup.procs").write_text("100\n101\n102\n")
    assert RUNNER.service_memory_bytes(directory) == (123456, 234567)
    assert RUNNER.service_members(directory) == {100, 101, 102}


@pytest.mark.parametrize("membership", ["0::/user.slice/session.scope\n", "1:memory:/legacy\n", "0::/other.service\n"])
def test_shared_or_unrelated_service_is_rejected(membership, tmp_path):
    with pytest.raises(RuntimeError):
        RUNNER.service_directory(membership, tmp_path)
