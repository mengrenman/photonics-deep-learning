"""No-simulation tests for same-process benchmark/production admission."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest


PATH = Path(__file__).resolve().parents[1]/"notebooks/geometric_phase/campaigns/run_convergence_stages.py"
specification = importlib.util.spec_from_file_location("convergence_stages_test", PATH)
stage = importlib.util.module_from_spec(specification)
specification.loader.exec_module(stage)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    topic = tmp_path/"topic"
    topic.mkdir()
    (topic/"campaigns").mkdir()
    monkeypatch.setattr(stage, "TOPIC", topic)
    for name in ("run_convergence.py", "review_convergence_scaling.py", "review_convergence_case.py"):
        (topic/"campaigns"/name).write_text("# Bound synthetic test executable\n")
    (topic/"yee_exterior.py").write_text("# Bound synthetic test helper\n")
    (topic/"driver.py").write_text("# Bound synthetic numerical source\n")
    gate = topic/"measurement.json"
    stage.write_new(gate, {"approved_for_long_campaign": True})

    def descriptor(path):
        return dict(path=str(path.relative_to(topic)), sha256=stage.digest(path))

    common = dict(phase="convergence", driver="driver.py", source_sha256={"driver.py": stage.digest(topic/"driver.py")},
        memory_budget_gib=48, minimum_available_gib=64, prerequisites=[descriptor(gate)])
    benchmark = dict(common, cpus=list(range(128)), jobs=[dict(tag=f"rank{rank}", ranks=rank, timeout_seconds=10,
        arguments=dict(resolution=60, geometry="forward", windows=[1.], capture=True)) for rank in stage.ALLOCATIONS])
    case_review = dict(module=descriptor(topic/"campaigns/review_convergence_case.py"),
        source_sha256={key: stage.digest(topic/key) for key in ("yee_exterior.py", "campaigns/review_convergence_scaling.py")},
        targets=dict(plane_and_time_change=.0002))
    recipe = dict(common, cpus=None, case_review=case_review,
        jobs=[dict(tag=f"forward_r{resolution}", ranks=None, timeout_seconds=18000,
            expected_device=dict(name="forward"),
            arguments=dict(resolution=resolution, geometry="forward", shift_x=1e-9, windows=[80., 160.], capture=True))
            for resolution in (120, 160)])
    stage.write_new(topic/"benchmark.json", benchmark)
    stage.write_new(topic/"recipe.json", recipe)
    specification = dict(schema_version=1, supervisor_sha256=stage.SOURCE_HASH,
        runner=descriptor(topic/"campaigns/run_convergence.py"), reviewer=descriptor(topic/"campaigns/review_convergence_scaling.py"),
        benchmark_plan=descriptor(topic/"benchmark.json"), production_recipe=descriptor(topic/"recipe.json"))
    spec_path = topic/"stage.json"
    stage.write_new(spec_path, specification)
    environment = tmp_path/"environment"
    (environment/"bin").mkdir(parents=True)
    for name in ("python", "mpiexec"):
        (environment/"bin"/name).touch()
    service = tmp_path/"photonics-convergence-test.service"
    service.mkdir()
    (service/"memory.max").write_text(str(stage.MEMORY_LIMIT))
    (service/"memory.swap.max").write_text("0")
    monkeypatch.setattr(stage.os, "sched_getaffinity", lambda pid: set(range(128)))
    return SimpleNamespace(topic=topic, benchmark=benchmark, recipe=recipe, specification=specification,
                           spec_path=spec_path, environment=environment, service=service, descriptor=descriptor)


def allocation_review(setup, **changes):
    result = dict(approved_for_production_allocation=True, manifest_sha256="manifest",
        reviewer_sha256="reviewer", recommended_ranks=64,
        comparisons=[dict(ranks=rank, wall_seconds=seconds, partition_passed=True)
                     for rank, seconds in zip(stage.ALLOCATIONS, (10., 6., 3., 4.))])
    result.update(changes)
    return result


def test_resolved_plan_preserves_every_scientific_job_and_recipe(setup):
    original = deepcopy(setup.recipe)
    result = stage.resolve_recipe(setup.recipe, setup.benchmark, 64, setup.topic/"allocation.json", "hash")
    assert setup.recipe == original
    assert result["cpus"] == list(range(64))
    assert all(job["ranks"] == 64 for job in result["jobs"])
    for before, after in zip(original["jobs"], result["jobs"]):
        assert {key: value for key, value in before.items() if key != "ranks"} == {key: value for key, value in after.items() if key != "ranks"}
    assert result["allocation_receipt"] == dict(path="allocation.json", sha256="hash", selected_ranks=64)


def test_fast_failed_allocation_is_never_selected(setup):
    review = allocation_review(setup)
    review["comparisons"][-1].update(wall_seconds=1., partition_passed=False)
    assert stage.select_allocation(review, setup.benchmark, "manifest", "reviewer") == 64
    review["recommended_ranks"] = 128
    with pytest.raises(ValueError, match="fastest passing"):
        stage.select_allocation(review, setup.benchmark, "manifest", "reviewer")


@pytest.mark.parametrize("change", [dict(approved_for_production_allocation=False), dict(manifest_sha256="wrong"),
                                    dict(reviewer_sha256="wrong"), dict(recommended_ranks=32)])
def test_bad_or_unbound_allocation_approval_is_rejected(setup, change):
    with pytest.raises(ValueError):
        stage.select_allocation(allocation_review(setup, **change), setup.benchmark, "manifest", "reviewer")


@pytest.mark.parametrize("which", ["benchmark", "recipe"])
def test_both_stages_need_measurement_approval(setup, which):
    benchmark, recipe = deepcopy(setup.benchmark), deepcopy(setup.recipe)
    (benchmark if which == "benchmark" else recipe)["prerequisites"] = []
    with pytest.raises(ValueError, match="measurement prerequisite"):
        stage.validate_recipe(recipe, benchmark)


@pytest.mark.parametrize("mutation", ["resolved_cpus", "resolved_ranks", "missing_helper", "wrong_memory", "different_source"])
def test_invalid_recipe_is_rejected_before_benchmark(setup, mutation):
    recipe = deepcopy(setup.recipe)
    if mutation == "resolved_cpus":
        recipe["cpus"] = [0]
    elif mutation == "resolved_ranks":
        recipe["jobs"][0]["ranks"] = 16
    elif mutation == "missing_helper":
        recipe["case_review"]["source_sha256"].pop("yee_exterior.py")
    elif mutation == "wrong_memory":
        recipe["memory_budget_gib"] = 64
    elif mutation == "different_source":
        recipe["source_sha256"] = {"driver.py": "wrong"}
    with pytest.raises(ValueError):
        stage.validate_recipe(recipe, setup.benchmark)


def test_changed_bound_source_is_refused(setup):
    (setup.topic/"campaigns/run_convergence.py").write_text("changed")
    with pytest.raises(ValueError, match="Bound file changed"):
        stage.verify_bindings(setup.specification)


def test_hash_valid_but_negative_measurement_receipt_is_not_approval(setup):
    gate = setup.topic/"negative.json"
    stage.write_new(gate, {"approved_for_long_campaign": False})
    recipe = deepcopy(setup.recipe)
    recipe["prerequisites"] = [setup.descriptor(gate)]
    with pytest.raises(ValueError, match="have not approved"):
        stage.validate_recipe(recipe, setup.benchmark)


def test_direct_main_preserves_pid_argv_and_signal_handlers(tmp_path):
    original_argv = sys.argv
    original = signal.getsignal(signal.SIGTERM)
    observed = []

    def main():
        observed.append((os.getpid(), list(sys.argv)))
        signal.signal(signal.SIGTERM, lambda *args: None)
        raise SystemExit(0)

    module = SimpleNamespace(__file__="bound_runner.py", main=main)
    stage.call_main(module, ["--plan", "frozen.json"], tmp_path/"log")
    assert observed == [(os.getpid(), ["bound_runner.py", "--plan", "frozen.json"])]
    assert sys.argv is original_argv
    assert signal.getsignal(signal.SIGTERM) is original


def test_shared_service_or_partial_cpu_affinity_is_refused(setup, monkeypatch):
    runner = SimpleNamespace(service_directory=lambda: setup.service, service_members=lambda service: {os.getpid(), 999999})
    with pytest.raises(ValueError, match="only this supervisor"):
        stage.verify_service(runner, setup.benchmark)
    monkeypatch.setattr(stage.os, "sched_getaffinity", lambda pid: {0})
    with pytest.raises(ValueError, match="full declared"):
        stage.verify_service(runner, setup.benchmark)


def fake_modules(setup, monkeypatch, *, approve_allocation=True, fail_case=None, mutate_source=False):
    calls, reviews, verifies = [], [], []
    runner = SimpleNamespace(__file__=str(setup.topic/"campaigns/run_convergence.py"), TOPIC=setup.topic,
        service_directory=lambda: setup.service, service_members=lambda service: {os.getpid()},
        stop_owned_service_children=lambda *a: pytest.fail("No test children exist"))
    runner.verify_plan = lambda plan, topic, cpus: plan["cpus"]
    runner.verify_output = lambda output, record, plan, assigned, topic: verifies.append(Path(output).stem)
    original_verify = runner.verify_output

    def argument(name):
        return Path(sys.argv[sys.argv.index(name)+1])

    def dispatch():
        plan_path, directory = argument("--plan"), argument("--output-dir")
        plan = json.loads(plan_path.read_text())
        directory.mkdir()
        calls.append((directory.name, os.getpid()))
        completed = []
        for job in plan["jobs"]:
            output = directory/(job["tag"]+".json")
            record = dict(tag=job["tag"])
            stage.write_new(output, record)
            row = dict(tag=job["tag"], returncode=0)
            try:
                runner.verify_output(output, record, plan, plan["cpus"][:job["ranks"]], setup.topic)
            except Exception as error:
                row.update(error=repr(error), returncode=1)
            completed.append(row)
            if row["returncode"]:
                break
        success = len(completed) == len(plan["jobs"]) and all(row["returncode"] == 0 for row in completed)
        stage.write_new(directory/"manifest.json", dict(status="complete" if success else "stopped_with_evidence_retained", plan=plan,
            plan_sha256=stage.digest(plan_path), runner_sha256=stage.digest(runner.__file__), runner_pid=os.getpid(), completed=completed))
        if mutate_source and directory.name == "benchmark":
            Path(runner.__file__).write_text("changed during benchmark")
        return 0 if success else 1

    runner.main = dispatch
    reviewer = SimpleNamespace(__file__=str(setup.topic/"campaigns/review_convergence_scaling.py"), TOPIC=setup.topic)

    def review():
        stage.write_new(argument("--output"), allocation_review(setup,
            approved_for_production_allocation=approve_allocation,
            manifest_sha256=stage.digest(argument("--manifest")), reviewer_sha256=stage.digest(reviewer.__file__)))

    reviewer.main = review
    case = SimpleNamespace(__file__=str(setup.topic/"campaigns/review_convergence_case.py"), TOPIC=setup.topic)

    def review_case(record, job, recipe):
        reviews.append(job["tag"])
        assert job["ranks"] is None
        assert verifies[-1] == job["tag"]
        return dict(approved_for_continued_campaign=job["tag"] != fail_case)

    case.review_record = review_case
    modules = dict(run_convergence=runner, review_convergence_scaling=reviewer, review_convergence_case=case)
    monkeypatch.setattr(stage, "import_bound", lambda path, name, **kw: modules[name])
    return SimpleNamespace(runner=runner, original_verify=original_verify, calls=calls, reviews=reviews, modules=modules)


def test_complete_pipeline_uses_same_pid_and_production_only_hooks(setup, monkeypatch):
    fake = fake_modules(setup, monkeypatch)
    output = setup.topic/"stage"
    assert stage.run(setup.spec_path, output, setup.environment) == 0
    assert fake.calls == [("benchmark", os.getpid()), ("production", os.getpid())]
    assert fake.reviews == ["forward_r120", "forward_r160"]
    assert fake.runner.verify_output is fake.original_verify
    assert json.loads((output/"receipt.json").read_text())["status"] == "complete"
    assert json.loads((output/"production_plan.json").read_text())["cpus"] == list(range(64))
    assert (output/"production/forward_r160_measurement_review.json").is_file()
    assert not list((output/"benchmark").glob("*_measurement_review.json"))
    assert json.loads((setup.topic/"recipe.json").read_text()) == setup.recipe


@pytest.mark.parametrize("failure", ["allocation", "source"])
def test_failed_gate_or_source_change_prevents_production(setup, monkeypatch, failure):
    fake = fake_modules(setup, monkeypatch, approve_allocation=failure != "allocation", mutate_source=failure == "source")
    output = setup.topic/"stage"
    assert stage.run(setup.spec_path, output, setup.environment) == 1
    assert fake.calls == [("benchmark", os.getpid())]
    assert not (output/"production").exists()
    assert json.loads((output/"receipt.json").read_text())["status"] == "failed"


def test_failed_measurement_preserves_receipt_and_stops_next_hours_case(setup, monkeypatch):
    fake = fake_modules(setup, monkeypatch, fail_case="forward_r120")
    output = setup.topic/"stage"
    assert stage.run(setup.spec_path, output, setup.environment) == 1
    assert fake.reviews == ["forward_r120"]
    assert not (output/"production/forward_r160.json").exists()
    receipt = json.loads((output/"production/forward_r120_measurement_review.json").read_text())
    assert receipt["approved_for_continued_campaign"] is False
    assert fake.runner.verify_output is fake.original_verify


def test_changed_analysis_source_during_hook_cannot_approve_case(setup):
    original_calls = []
    runner = SimpleNamespace(verify_output=lambda *args: original_calls.append(True))
    original = runner.verify_output
    job = setup.recipe["jobs"][0]
    output = setup.topic/(job["tag"]+".json")
    stage.write_new(output, {"raw": "preserved"})

    def review(record, job, recipe):
        (setup.topic/"yee_exterior.py").write_text("changed during analysis")
        return dict(approved_for_continued_campaign=True)

    with stage.production_case_review(runner, SimpleNamespace(review_record=review), setup.recipe):
        with pytest.raises(ValueError, match="Bound file changed"):
            runner.verify_output(output, {}, {}, [], setup.topic)
    assert original_calls == [True]
    assert runner.verify_output is original
    receipt = json.loads(output.with_name(output.stem+"_measurement_review.json").read_text())
    assert receipt["approved_for_continued_campaign"] is False


def test_existing_stage_is_never_reused(setup):
    output = setup.topic/"existing"
    output.mkdir()
    with pytest.raises(FileExistsError):
        stage.run(setup.spec_path, output, setup.environment)
    assert list(output.iterdir()) == []


def add_analysis(setup, fake, *, technical_failure=False):
    path = setup.topic/"campaigns/analyze_convergence_campaign.py"
    path.write_text("# Source-bound synthetic read-only analysis\n")
    setup.specification["analysis"] = dict(module=setup.descriptor(path),
        source_sha256={"yee_exterior.py": stage.digest(setup.topic/"yee_exterior.py")})
    setup.spec_path.write_text(json.dumps(setup.specification))
    calls = []

    def analysis():
        values = {name: Path(sys.argv[sys.argv.index(name)+1]) for name in ("--recipe", "--manifest", "--output-dir")}
        calls.append(values)
        values["--output-dir"].mkdir()
        if technical_failure:
            (values["--output-dir"] / "partial.txt").write_text("preserved analysis evidence")
            raise ValueError("Synthetic damaged input")
        stage.write_new(values["--output-dir"] / "report.json", dict(scientific_targets_met=False,
            field_status=json.loads(values["--manifest"].read_text())["status"]))

    fake.modules["analyze_convergence_campaign"] = SimpleNamespace(__file__=str(path), main=analysis)
    return calls


def test_terminal_analysis_reports_unresolved_science_without_execution_failure(setup, monkeypatch):
    fake = fake_modules(setup, monkeypatch)
    calls = add_analysis(setup, fake)
    output = setup.topic/"stage"
    assert stage.run(setup.spec_path, output, setup.environment) == 0
    assert len(calls) == 1
    assert calls[0]["--recipe"] == output/"production_plan.json"
    assert calls[0]["--manifest"] == output/"production/manifest.json"
    result = json.loads((output/"receipt.json").read_text())
    assert result["status"] == result["field_status"] == result["analysis_status"] == "complete"
    assert json.loads((output/"analysis/report.json").read_text())["scientific_targets_met"] is False
    assert fake.calls == [("benchmark", os.getpid()), ("production", os.getpid())]


def test_stopped_fields_still_get_report_without_analysis_overwriting_status(setup, monkeypatch):
    fake = fake_modules(setup, monkeypatch, fail_case="forward_r120")
    calls = add_analysis(setup, fake)
    output = setup.topic/"stage"
    assert stage.run(setup.spec_path, output, setup.environment) == 1
    assert len(calls) == 1
    result = json.loads((output/"receipt.json").read_text())
    assert result["status"] == "failed"
    assert result["field_status"] == "stopped_with_evidence_retained"
    assert result["analysis_status"] == "complete"
    assert not (output/"production/forward_r160.json").exists()


def test_technical_analysis_failure_preserves_successful_field_status_and_partial_report(setup, monkeypatch):
    fake = fake_modules(setup, monkeypatch)
    calls = add_analysis(setup, fake, technical_failure=True)
    output = setup.topic/"stage"
    assert stage.run(setup.spec_path, output, setup.environment) == 1
    assert len(calls) == 1
    result = json.loads((output/"receipt.json").read_text())
    assert result["status"] == result["field_status"] == "complete"
    assert result["analysis_status"] == "failed"
    assert "Synthetic damaged input" in result["analysis_error"]
    assert (output/"analysis/partial.txt").read_text() == "preserved analysis evidence"


def test_benchmark_rejection_never_invokes_terminal_production_analysis(setup, monkeypatch):
    fake = fake_modules(setup, monkeypatch, approve_allocation=False)
    calls = add_analysis(setup, fake)
    output = setup.topic/"stage"
    assert stage.run(setup.spec_path, output, setup.environment) == 1
    assert calls == []
    result = json.loads((output/"receipt.json").read_text())
    assert result["field_status"] == "not_started"
    assert result["analysis_status"] == "not_run"


def test_analysis_dependency_change_blocks_admission(setup, monkeypatch):
    fake = fake_modules(setup, monkeypatch)
    calls = add_analysis(setup, fake)
    (setup.topic/"yee_exterior.py").write_text("changed before dispatch")
    output = setup.topic/"stage"
    assert stage.run(setup.spec_path, output, setup.environment) == 1
    assert fake.calls == calls == []
    assert not (output/"production").exists()
