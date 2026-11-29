"""Run one explicitly pinned MPI diffraction case at a time from a saved plan."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

TOPIC = Path(__file__).resolve().parents[1]
ROOT = TOPIC.parents[1]


def job_arguments(job):
    """Keep negative scientific-notation scalars attached to their options."""
    arguments = []
    for key, value in job.items():
        if key in ("tag", "ranks"):
            continue
        option = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                arguments.append(option)
        elif isinstance(value, list):
            arguments.append(option)
            arguments.extend(str(item) for item in value)
        else:
            arguments.append(f"{option}={value}")
    return arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--cpus", default="0,4,8,12,16,20,24,28")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    cpus = [int(x) for x in args.cpus.split(",")]
    if len(cpus) != len(set(cpus)) or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("Select distinct available physical CPU slots.")
    for job in plan["jobs"]:
        if not 1 <= job["ranks"] <= len(cpus):
            raise ValueError("Each job needs a positive rank count within the assigned CPU pool.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = args.output_dir/"manifest.json"
    driver = TOPIC/plan["driver"]
    driver_hash = hashlib.sha256(driver.read_bytes()).hexdigest()
    state = dict(status="running", plan=plan, driver_sha256=driver_hash,
                 plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
                 runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 started_utc=datetime.now(timezone.utc).isoformat(), cpus=cpus,
                 environment=str(args.environment), completed=[])

    def checkpoint():
        temporary = manifest.with_suffix(".next")
        with temporary.open("x") as stream:
            stream.write(json.dumps(state, indent=2, allow_nan=False)+"\n")
        os.replace(temporary, manifest)

    checkpoint()
    env = dict(os.environ, PYTHONPATH=str(ROOT/"src"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    for job in plan["jobs"]:
        assigned = cpus[:job["ranks"]]
        binding = ",".join(map(str, assigned))
        output = args.output_dir/(job["tag"]+".json")
        log = args.output_dir/(job["tag"]+".log")
        command = ["taskset", "-c", binding, str(args.environment/"bin/mpiexec"),
                   "-launcher", "fork", "-n", str(job["ranks"]), "-bind-to", "user:"+binding,
                   str(args.environment/"bin/python"), "-B", "-m", "mpi4py", str(driver)]
        command.extend(job_arguments(job))
        command.extend(["--output", str(output.resolve())])
        row = dict(tag=job["tag"], command=command, cpus=assigned,
                   started_utc=datetime.now(timezone.utc).isoformat(), load_average=os.getloadavg())
        start = time.perf_counter()
        try:
            if hashlib.sha256(driver.read_bytes()).hexdigest() != driver_hash:
                raise RuntimeError("Frozen driver changed before launch.")
            with log.open("x") as stream:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                row["owned_process_group"] = process.pid
                try:
                    row["returncode"] = process.wait(timeout=plan.get("timeout_seconds", 3600))
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise
            if row["returncode"] == 0:
                data = json.loads(output.read_text())
                if data["provenance"]["driver_sha256"] != driver_hash:
                    raise RuntimeError("Result source differs from the frozen source.")
                if [rank["cpu_affinity"] for rank in data["mpi_ranks"]] != [[cpu] for cpu in assigned]:
                    raise RuntimeError("Actual MPI CPU binding differs from the assigned cores.")
                row["source_and_binding_verified"] = True
                row["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        except Exception as error:
            row["error"] = repr(error)
        row["wall_seconds"] = time.perf_counter()-start
        state["completed"].append(row)
        checkpoint()
        print(json.dumps(row), flush=True)
        if row.get("returncode") != 0 or row.get("error"):
            break
    state["status"] = "complete" if len(state["completed"]) == len(plan["jobs"]) and all(
        row.get("returncode") == 0 and not row.get("error") for row in state["completed"]) else "failed_jobs_retained"
    state["finished_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint()
    return 0 if state["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
