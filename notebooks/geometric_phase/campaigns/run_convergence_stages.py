"""Gate a frozen allocation benchmark and production recipe in one process.

The dispatcher must not be spawned as a child: its dedicated-cgroup cleanup
excludes its own PID, which must also be this supervisor's PID. Optional
terminal analysis reads saved evidence only; no FMM stage is dispatched here.
Every stage directory is new.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys


TOPIC = next(parent for parent in Path(__file__).resolve().parents
             if (parent/"campaigns/run_convergence.py").is_file())
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ALLOCATIONS = [16, 32, 64, 128]
MEMORY_LIMIT = 48*1024**3


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_new(path, value):
    text = json.dumps(value, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(text+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def bound_path(descriptor):
    path = (TOPIC/descriptor["path"]).resolve()
    if not path.is_relative_to(TOPIC.resolve()):
        raise ValueError("Stage input and executable paths must stay in the topic directory")
    observed = digest(path)
    if observed != descriptor["sha256"]:
        raise ValueError(f"Bound file changed: {descriptor['path']} (observed {observed})")
    return path


def verify_bindings(spec):
    if spec.get("schema_version") != 1 or spec.get("supervisor_sha256") != SOURCE_HASH or digest(__file__) != SOURCE_HASH:
        raise ValueError("Supervisor source is not bound to this stage specification")
    paths = {key: bound_path(spec[key]) for key in ("runner", "reviewer", "benchmark_plan", "production_recipe")}
    if "analysis" in spec:
        analysis = spec["analysis"]
        paths["analysis"] = bound_path(analysis["module"])
        if not isinstance(analysis.get("source_sha256"), dict):
            raise ValueError("Declare the analysis dependency hash inventory")
        for name, expected in analysis["source_sha256"].items():
            bound_path(dict(path=name, sha256=expected))
    return paths


def verify_measurement_prerequisites(plan):
    if plan.get("phase") != "convergence" or not plan.get("prerequisites"):
        raise ValueError("Both stages require an explicitly approved measurement prerequisite")
    for prerequisite in plan["prerequisites"]:
        path = bound_path(prerequisite)
        if json.loads(path.read_text()).get("approved_for_long_campaign") is not True:
            raise ValueError("Measurement prerequisites have not approved a long campaign")


def validate_recipe(recipe, benchmark):
    """Only allocations are unresolved; all scientific inputs are already fixed."""
    verify_measurement_prerequisites(recipe)
    verify_measurement_prerequisites(benchmark)
    if recipe.get("cpus", "missing") is not None or "allocation_receipt" in recipe:
        raise ValueError("The frozen recipe must leave only cpus and per-job ranks unresolved")
    if not recipe.get("jobs") or any(job.get("ranks", "missing") is not None for job in recipe["jobs"]):
        raise ValueError("Every production job must have an explicit null rank placeholder")
    if [job["ranks"] for job in benchmark["jobs"]] != ALLOCATIONS:
        raise ValueError("The benchmark must contain the ordered16/32/64/128 allocations")
    if len(benchmark["cpus"]) != 128 or len(set(benchmark["cpus"])) != 128:
        raise ValueError("The benchmark needs one frozen ordered128-CPU allocation")
    for key in ("driver", "source_sha256", "memory_budget_gib"):
        if recipe[key] != benchmark[key]:
            raise ValueError(f"Benchmark and production differ in bound {key}")
    if recipe["memory_budget_gib"] != 48:
        raise ValueError("The dedicated stage service must use the declared48GiB limit")
    verify_case_review_binding(recipe)


def verify_case_review_binding(recipe):
    review = recipe["case_review"]
    path = bound_path(review["module"])
    if (not {"yee_exterior.py", "campaigns/review_convergence_scaling.py"} <= set(review.get("source_sha256", {}))
            or not review.get("targets")):
        raise ValueError("Bind the per-case reviewer, Yee helper, and measurement targets")
    for name, expected in review["source_sha256"].items():
        bound_path(dict(path=name, sha256=expected))
    return path


def select_allocation(review, benchmark, manifest_hash, reviewer_hash):
    if [job["ranks"] for job in benchmark["jobs"]] != ALLOCATIONS:
        raise ValueError("The benchmark allocation inventory changed")
    if review.get("approved_for_production_allocation") is not True:
        raise ValueError("Allocation review did not approve production")
    if review.get("manifest_sha256") != manifest_hash or review.get("reviewer_sha256") != reviewer_hash:
        raise ValueError("Allocation approval is not bound to this benchmark and reviewer")
    rows = review.get("comparisons", [])
    if sorted(row["ranks"] for row in rows) != ALLOCATIONS:
        raise ValueError("Allocation review does not cover each declared allocation exactly once")
    for row in rows:
        if type(row["partition_passed"]) is not bool or not math.isfinite(row["wall_seconds"]) or row["wall_seconds"] <= 0:
            raise ValueError("Each allocation needs an explicit gate and a positive measured runtime")
    passing = [row for row in rows if row["partition_passed"]]
    if not passing:
        raise ValueError("No allocation passed the numerical comparison")
    selected = min(passing, key=lambda row: (row["wall_seconds"], row["ranks"]))["ranks"]
    if review.get("recommended_ranks") != selected:
        raise ValueError("Allocation recommendation is not the fastest passing allocation")
    return selected


def resolve_recipe(recipe, benchmark, ranks, review_path, review_hash):
    if ranks not in ALLOCATIONS:
        raise ValueError("Select one of the predeclared measured allocations")
    plan = deepcopy(recipe)
    plan["cpus"] = benchmark["cpus"][:ranks]
    for job in plan["jobs"]:
        job["ranks"] = ranks
    plan["allocation_receipt"] = dict(path=str(Path(review_path).resolve().relative_to(TOPIC.resolve())),
        sha256=review_hash, selected_ranks=ranks)
    restored = deepcopy(plan)
    restored["cpus"] = None
    for job in restored["jobs"]:
        job["ranks"] = None
    restored.pop("allocation_receipt")
    if restored != recipe:
        raise RuntimeError("Allocation resolution changed frozen scientific inputs")
    return plan


def import_bound(path, name, *, require_topic=True):
    """Register the verified runner so the reviewer imports that same module."""
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    if require_topic and Path(module.TOPIC).resolve() != TOPIC.resolve():
        raise ValueError("The bound executable must resolve the actual topic directory")
    return module


@contextmanager
def production_case_review(runner, reviewer, recipe):
    """Stop after a failed plane/time gate, preserving its per-case receipt."""
    original = runner.verify_output
    jobs = {job["tag"]: job for job in recipe["jobs"]}

    def verify(output, record, plan, assigned, topic):
        original(output, record, plan, assigned, topic)
        path = Path(output)
        if path.stem not in jobs:
            raise ValueError("An output has no matching frozen production job")
        target = path.with_name(path.stem+"_measurement_review.json")
        if target.exists():
            raise FileExistsError(target)
        binding = dict(output_sha256=digest(path), case_review=recipe["case_review"],
                       frozen_job=jobs[path.stem])
        try:
            verify_case_review_binding(recipe)
            result = reviewer.review_record(record, jobs[path.stem], recipe)
            if not isinstance(result, dict):
                raise TypeError("Per-case review must return a receipt dictionary")
            verify_case_review_binding(recipe)
            saved = dict(result, stage_binding=binding)
            write_new(target, saved)
        except Exception as error:
            if not target.exists():
                write_new(target, dict(approved_for_continued_campaign=False, error=repr(error), stage_binding=binding))
            raise
        if result.get("approved_for_continued_campaign") is not True:
            raise ValueError("Production measurement plane/time gates failed; remaining cases were not admitted")

    runner.verify_output = verify
    try:
        yield
    finally:
        runner.verify_output = original


def call_main(module, arguments, log_path):
    """Call directly, preserving the supervisor PID and restoring process state."""
    previous_argv = sys.argv
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        sys.argv = [str(module.__file__), *map(str, arguments)]
        with Path(log_path).open("x", encoding="utf-8") as stream, redirect_stdout(stream), redirect_stderr(stream):
            try:
                result = module.main()
            except SystemExit as error:
                result = error.code
        if result not in (None, 0):
            raise RuntimeError(f"{Path(module.__file__).name} exited {result}")
    finally:
        sys.argv = previous_argv
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def verify_manifest(path, plan, plan_hash, runner_hash):
    manifest = json.loads(Path(path).read_text())
    if (manifest.get("status") != "complete" or manifest.get("plan") != plan
            or manifest.get("plan_sha256") != plan_hash or manifest.get("runner_sha256") != runner_hash
            or manifest.get("runner_pid") != os.getpid()):
        raise ValueError("Dispatcher completion does not bind the admitted plan, source and same PID")
    rows = manifest.get("completed", [])
    if ([row["tag"] for row in rows] != [job["tag"] for job in plan["jobs"]]
            or any(row.get("returncode") != 0 or "error" in row for row in rows)):
        raise ValueError("A declared numerical case is missing or failed")
    return manifest


def verify_service(runner, benchmark):
    if set(os.sched_getaffinity(0)) != set(benchmark["cpus"]):
        raise ValueError("The supervisor must retain the full declared128-CPU affinity")
    service = runner.service_directory()
    if int((service/"memory.max").read_text()) != MEMORY_LIMIT or int((service/"memory.swap.max").read_text()) != 0:
        raise ValueError("Use the dedicated48GiB service with zero swap")
    if runner.service_members(service) != {os.getpid()}:
        raise ValueError("The dedicated stage service must initially contain only this supervisor")
    return service


def analyze_terminal_production(spec, output, production, production_path, state, event):
    """Report completed or stopped fields without changing their outcome."""
    state["analysis_status"] = "not_requested" if "analysis" not in spec else "not_run"
    manifest_path = output/"production/manifest.json"
    if state["field_status"] == "not_started" or not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text())
        state["field_status"] = manifest.get("status", "unknown")
        if state["field_status"] not in ("complete", "stopped_with_evidence_retained"):
            state["analysis_skipped_reason"] = "No terminal dispatcher manifest was saved"
            return
        if (manifest.get("plan") != production or manifest.get("plan_sha256") != digest(production_path)
                or digest(production_path) != state_plan_hash(production)
                or manifest.get("runner_sha256") != spec["runner"]["sha256"]
                or manifest.get("runner_pid") != os.getpid()):
            raise ValueError("Terminal analysis requires the bound production manifest and recipe")
        if "analysis" not in spec:
            return
        paths = verify_bindings(spec)
        verify_case_review_binding(production)
        event("analysis_started", set_status=False, field_status=state["field_status"], manifest_sha256=digest(manifest_path))
        module = import_bound(paths["analysis"], "analyze_convergence_campaign", require_topic=False)
        call_main(module, ["--recipe", production_path, "--manifest", manifest_path,
                           "--output-dir", output/"analysis"], output/"analysis.log")
        verify_bindings(spec)
        verify_case_review_binding(production)
        state["analysis_status"] = "complete"
        event("analysis_complete", set_status=False, field_status=state["field_status"],
              output_directory="analysis", module_sha256=spec["analysis"]["module"]["sha256"])
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        state["analysis_status"] = "failed"
        state["analysis_error"] = repr(error)
        event("analysis_failed", set_status=False, field_status=state["field_status"], error=repr(error))


def run(spec_path, output, environment):
    spec_path, output, environment = Path(spec_path).resolve(), Path(output).resolve(), Path(environment).resolve()
    if not output.is_relative_to(TOPIC.resolve()):
        raise ValueError("The fresh stage directory must be inside the topic directory")
    output.mkdir(parents=True, exist_ok=False)
    events = output/"events"
    events.mkdir()
    state = dict(schema_version=1, status="started", started_utc=timestamp(), supervisor_pid=os.getpid(),
        supervisor_sha256=SOURCE_HASH, spec_path=str(spec_path), environment=str(environment), events=[],
        field_status="not_started", analysis_status="not_run")
    runner, service = None, None
    spec, production, production_path = {}, None, None
    previous_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    def interrupted(signum, frame):
        raise InterruptedError(f"Stage supervisor received signal {signum}")

    for sig in previous_handlers:
        signal.signal(sig, interrupted)

    def event(status, *, set_status=True, **details):
        entry = dict(status=status, timestamp_utc=timestamp(), **details)
        path = events/f"{len(state['events']):03d}_{status}.json"
        write_new(path, entry)
        if set_status:
            state["status"] = status
        state["events"].append(dict(path=str(path.relative_to(output)), sha256=digest(path)))

    try:
        raw_spec = spec_path.read_bytes()
        with (output/"stage_spec.json").open("xb") as stream:
            stream.write(raw_spec)
        state["spec_sha256"] = hashlib.sha256(raw_spec).hexdigest()
        spec = json.loads(raw_spec)
        paths = verify_bindings(spec)
        state["bound_inputs"] = {key: dict(path=str(path), sha256=digest(path)) for key, path in paths.items()}
        for key in ("benchmark_plan", "production_recipe"):
            with (output/(key+".json")).open("xb") as stream:
                stream.write(paths[key].read_bytes())
        benchmark, recipe = (json.loads(paths[key].read_text()) for key in ("benchmark_plan", "production_recipe"))
        validate_recipe(recipe, benchmark)
        if not (environment/"bin/python").is_file() or not (environment/"bin/mpiexec").is_file():
            raise ValueError("The supplied environment must contain Python and MPI launchers")
        runner = import_bound(paths["runner"], "run_convergence")
        runner.verify_plan(benchmark, TOPIC, os.sched_getaffinity(0))
        temporary = resolve_recipe(recipe, benchmark, ALLOCATIONS[0], output/"allocation_review.json", "pending")
        runner.verify_plan(temporary, TOPIC, os.sched_getaffinity(0))
        service = verify_service(runner, benchmark)
        state["service_cgroup"] = str(service)
        event("inputs_admitted", benchmark_sha256=spec["benchmark_plan"]["sha256"], recipe_sha256=spec["production_recipe"]["sha256"])
        verify_bindings(spec)
        event("benchmark_started")
        call_main(runner, ["--plan", paths["benchmark_plan"], "--output-dir", output/"benchmark",
                          "--environment", environment], output/"benchmark_dispatch.log")
        verify_bindings(spec)
        manifest_path = output/"benchmark/manifest.json"
        verify_manifest(manifest_path, benchmark, spec["benchmark_plan"]["sha256"], spec["runner"]["sha256"])
        if runner.service_members(service) != {os.getpid()}:
            raise RuntimeError("Unexpected live service children after the benchmark")
        event("benchmark_complete", manifest_sha256=digest(manifest_path))
        reviewer = import_bound(paths["reviewer"], "review_convergence_scaling")
        review_path = output/"allocation_review.json"
        call_main(reviewer, ["--manifest", manifest_path, "--output", review_path], output/"allocation_review.log")
        verify_bindings(spec)
        review_hash = digest(review_path)
        review = json.loads(review_path.read_text())
        ranks = select_allocation(review, benchmark, digest(manifest_path), spec["reviewer"]["sha256"])
        verify_measurement_prerequisites(recipe)
        production = resolve_recipe(recipe, benchmark, ranks, review_path, review_hash)
        production_path = output/"production_plan.json"
        write_new(production_path, production)
        runner.verify_plan(production, TOPIC, os.sched_getaffinity(0))
        event("production_admitted", selected_ranks=ranks, cpus=production["cpus"],
              allocation_review_sha256=review_hash, production_plan_sha256=digest(production_path))
        verify_bindings(spec)
        case_reviewer_path = verify_case_review_binding(recipe)
        case_reviewer = import_bound(case_reviewer_path, "review_convergence_case", require_topic=False)
        verify_case_review_binding(recipe)
        if digest(review_path) != review_hash or digest(production_path) != state_plan_hash(production):
            raise ValueError("The resolved allocation or production plan changed before dispatch")
        event("production_started")
        state["field_status"] = "running"
        with production_case_review(runner, case_reviewer, recipe):
            call_main(runner, ["--plan", production_path, "--output-dir", output/"production",
                              "--environment", environment], output/"production_dispatch.log")
        verify_bindings(spec)
        verify_case_review_binding(recipe)
        verify_manifest(output/"production/manifest.json", production, digest(production_path), spec["runner"]["sha256"])
        if runner.service_members(service) != {os.getpid()}:
            raise RuntimeError("Unexpected live service children after production")
        event("complete", production_manifest_sha256=digest(output/"production/manifest.json"))
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        cleanup_error = None
        if service is not None and runner is not None:
            try:
                if runner.service_members(service)-{os.getpid()}:
                    runner.stop_owned_service_children(None, service)
            except Exception as cleanup:
                cleanup_error = repr(cleanup)
        event("failed", error=repr(error), cleanup_error=cleanup_error)
        state["error"] = repr(error)
    analyze_terminal_production(spec, output, production, production_path, state, event)
    state["finished_utc"] = timestamp()
    try:
        write_new(output/"receipt.json", state)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    return 0 if state["status"] == "complete" and state["analysis_status"] != "failed" else 1


def state_plan_hash(plan):
    """Hash the exact immutable JSON representation written by write_new."""
    return hashlib.sha256((json.dumps(plan, indent=2, allow_nan=False)+"\n").encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    args = parser.parse_args()
    return run(args.spec, args.output_dir, args.environment)


if __name__ == "__main__":
    raise SystemExit(main())
