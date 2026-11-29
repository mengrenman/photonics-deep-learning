"""Run a source-bound, memory-bounded MPI campaign with explicit prerequisites.

Only this launcher's process groups are terminated on a resource limit. Existing
results are never reused or overwritten. Completed driver partials survive an
interruption; they are evidence, not a claim of time-step restart support.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


TOPIC = Path(__file__).resolve().parents[1]
ROOT = TOPIC.parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def job_arguments(arguments):
    result = []
    for key, value in arguments.items():
        option = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                result.append(option)
        elif isinstance(value, list):
            result.extend([option, *map(str, value)])
        else:
            result.append(f"{option}={value}")
    return result


def memory_available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot determine available workstation memory")


def group_memory_bytes(group):
    """Sum RSS only for the process group created for this MPI case."""
    total, members = 0, []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        try:
            stat = (directory / "stat").read_text()
            tail = stat[stat.rfind(")") + 2:].split()
            if int(tail[2]) != group:  # proc stat field 5: process group
                continue
            rss = int(tail[21]) * os.sysconf("SC_PAGE_SIZE")
            total += rss
            members.append(dict(pid=int(directory.name), rss_bytes=rss))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return total, members


def verify_plan(plan, topic, available_cpus):
    """Reject unbound sources and a production plan lacking a passing gate."""
    if plan.get("phase") not in ("prerequisite", "convergence", "diagnostic"):
        raise ValueError("Declare prerequisite, diagnostic, or convergence phase")
    cpus = plan["cpus"]
    if not cpus or len(cpus) != len(set(cpus)) or not set(cpus) <= set(available_cpus):
        raise ValueError("Distinct available CPU assignments are required")
    tags = [job["tag"] for job in plan["jobs"]]
    if not tags or len(tags) != len(set(tags)):
        raise ValueError("Specify a nonempty set of unique job tags")
    if not plan.get("source_sha256") or plan["driver"] not in plan["source_sha256"]:
        raise ValueError("Bind the driver and its imported numerical sources")
    for path, expected in plan["source_sha256"].items():
        if digest(topic / path) != expected:
            raise ValueError(f"Frozen source hash differs: {path}")
    prerequisites = plan.get("prerequisites", [])
    if plan["phase"] == "convergence" and not prerequisites:
        raise ValueError("The long campaign requires a passing prerequisite receipt")
    for item in prerequisites:
        path = topic / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError("Prerequisite receipt hash differs")
        data = json.loads(path.read_text())
        if data.get("approved_for_long_campaign") is not True:
            raise ValueError("The prerequisite checks did not approve the long campaign")
    for job in plan["jobs"]:
        if not 1 <= job["ranks"] <= len(cpus) or job["timeout_seconds"] <= 0:
            raise ValueError("Each job needs a positive timeout and admitted rank count")
        if not job["tag"].replace("_", "").isalnum():
            raise ValueError("Job tags must contain only letters, digits, and underscores")
    if plan["memory_budget_gib"] <= 0 or plan["minimum_available_gib"] <= 0:
        raise ValueError("Declare positive process-memory and host-headroom budgets")
    return cpus


def stop_owned_group(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def verify_output(output, data, plan, assigned, topic):
    if data["provenance"]["driver_sha256"] != plan["source_sha256"][plan["driver"]]:
        raise ValueError("Output driver hash does not match the admitted source")
    recorded = data["provenance"]["source_sha256"]
    for path, expected in plan["source_sha256"].items():
        if recorded.get(str((topic / path).resolve())) != expected:
            raise ValueError(f"Output does not bind the admitted numerical source: {path}")
    if [rank["cpu_affinity"] for rank in data["mpi_ranks"]] != [[cpu] for cpu in assigned]:
        raise ValueError("Actual MPI affinity differs from the admitted ranks")
    parts = output.parent / data["partial_directory"]
    if parts.resolve().parent != output.parent.resolve():
        raise ValueError("Partial directory is outside the output directory")
    if not data["checkpoint_artifacts"]:
        raise ValueError("No incremental measurement artifacts were recorded")
    for item in data["checkpoint_artifacts"]:
        path = parts / item["path"]
        if path.resolve().parent != parts.resolve() or digest(path) != item["sha256"]:
            raise ValueError("A checkpoint path or hash differs")
        partial = json.loads(path.read_text())
        if partial["artifact"] != item["artifact"]:
            raise ValueError("The partial artifact descriptor differs from the final receipt")
        if item["artifact"] is not None:
            artifact = parts / item["artifact"]["path"]
            if artifact.resolve().parent != parts.resolve() or digest(artifact) != item["artifact"]["sha256"]:
                raise ValueError("A checkpoint array artifact path or hash differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    cpus = verify_plan(plan, TOPIC, os.sched_getaffinity(0))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = args.output_dir / "manifest.json"
    state = dict(status="running", started_utc=timestamp(), plan=plan,
                 plan_sha256=digest(args.plan), runner_sha256=digest(__file__),
                 runner_pid=os.getpid(), environment=str(args.environment),
                 completed=[], current=None)

    def checkpoint():
        temporary = manifest.with_suffix(".next")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(state, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, manifest)

    def interrupted(signum, frame):
        raise InterruptedError(f"Launcher received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    checkpoint()
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    memory_limit = plan["memory_budget_gib"] * 1024**3
    reserve = plan["minimum_available_gib"] * 1024**3
    for job in plan["jobs"]:
        assigned = cpus[:job["ranks"]]
        binding = ",".join(map(str, assigned))
        output = args.output_dir / (job["tag"] + ".json")
        command = ["taskset", "-c", binding, str(args.environment / "bin/mpiexec"),
                   "-launcher", "fork", "-n", str(job["ranks"]), "-bind-to", "user:" + binding,
                   str(args.environment / "bin/python"), "-B", "-m", "mpi4py",
                   str(TOPIC / plan["driver"]), *job_arguments(job["arguments"]),
                   "--output", str(output.resolve())]
        row = dict(tag=job["tag"], started_utc=timestamp(), command=command, cpus=assigned,
                   load_average=os.getloadavg(), available_memory_before_bytes=memory_available_bytes())
        state["current"] = row
        checkpoint()
        process = None
        start = time.perf_counter()
        peak_rss = 0
        minimum_available = row["available_memory_before_bytes"]
        try:
            verify_plan(plan, TOPIC, os.sched_getaffinity(0))
            if minimum_available < reserve + memory_limit:
                raise RuntimeError("Insufficient measured headroom to admit the next case")
            with (args.output_dir / (job["tag"] + ".log")).open("x") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                row["owned_process_group"] = process.pid
                checkpoint()
                last_receipt = 0.
                while process.poll() is None:
                    elapsed = time.perf_counter() - start
                    rss, members = group_memory_bytes(process.pid)
                    available = memory_available_bytes()
                    peak_rss = max(peak_rss, rss)
                    minimum_available = min(minimum_available, available)
                    if elapsed > job["timeout_seconds"]:
                        raise TimeoutError("Owned case exceeded its declared wall-time budget")
                    if rss > memory_limit:
                        raise MemoryError("Owned MPI group exceeded its declared RSS budget")
                    if available < reserve:
                        raise MemoryError("Workstation memory headroom fell below the declared reserve")
                    if elapsed - last_receipt >= 30:
                        row.update(elapsed_seconds=elapsed, sampled_peak_group_rss_bytes=peak_rss,
                                   minimum_available_memory_bytes=minimum_available,
                                   latest_owned_group_members=members, progress_utc=timestamp())
                        checkpoint()
                        last_receipt = elapsed
                    time.sleep(2)
                row["returncode"] = process.returncode
            if process.returncode != 0:
                raise RuntimeError(f"MPI case exited {process.returncode}; log and partials retained")
            data = json.loads(output.read_text())
            verify_output(output, data, plan, assigned, TOPIC)
            row.update(output_sha256=digest(output), source_binding_artifact_verified=True)
        except (Exception, KeyboardInterrupt) as error:
            row["error"] = repr(error)
            if process is not None:
                stop_owned_group(process)
                row["returncode"] = process.returncode
        row.update(wall_seconds=time.perf_counter() - start, finished_utc=timestamp(),
                   sampled_peak_group_rss_bytes=peak_rss,
                   minimum_available_memory_bytes=minimum_available)
        state["completed"].append(row)
        state["current"] = None
        checkpoint()
        print(json.dumps(row), flush=True)
        if row.get("returncode") != 0 or "error" in row:
            break
    state["status"] = "complete" if len(state["completed"]) == len(plan["jobs"]) and all(
        row.get("returncode") == 0 and "error" not in row for row in state["completed"]
    ) else "stopped_with_evidence_retained"
    state["finished_utc"] = timestamp()
    checkpoint()
    return 0 if state["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
