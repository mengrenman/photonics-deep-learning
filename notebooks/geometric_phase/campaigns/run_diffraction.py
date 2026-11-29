"""Execute a saved bounded diffraction plan, preserving each job and failure."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

TOPIC = Path(__file__).resolve().parents[1]
ROOT = TOPIC.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--cpus", default="8,12")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    driver = TOPIC/plan["driver"]
    source_hash = hashlib.sha256(driver.read_bytes()).hexdigest()
    cpus = [int(x) for x in args.cpus.split(",")]
    if len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("Assign distinct available CPU IDs.")
    tags = [row["tag"] for row in plan["jobs"]]
    if len(set(tags)) != len(tags) or any(Path(tag).name != tag for tag in tags):
        raise ValueError("Job tags must be distinct simple filenames.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = args.output_dir/"manifest.json"
    state = dict(status="running", plan=plan, source_sha256=source_hash,
                 plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
                 runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 started_utc=datetime.now(timezone.utc).isoformat(), cpus=cpus,
                 environment=dict(python=str(args.python), blas_threads=1, load_average=os.getloadavg()),
                 completed=[])

    def checkpoint():
        temporary = manifest.with_suffix(".next")
        with temporary.open("x") as stream:
            stream.write(json.dumps(state, indent=2, allow_nan=False)+"\n")
        os.replace(temporary, manifest)

    checkpoint()
    available = queue.Queue()
    for cpu in cpus:
        available.put(cpu)
    env = dict(os.environ, PYTHONPATH=str(ROOT/"src"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def execute(job):
        cpu = available.get()
        output = args.output_dir/(job["tag"]+".json")
        log = args.output_dir/(job["tag"]+".log")
        command = ["taskset", "-c", str(cpu), str(args.python), "-B", str(driver)]
        for key, value in job.items():
            if key == "tag":
                continue
            if isinstance(value, bool):
                if value:
                    command.append("--"+key.replace("_", "-"))
            else:
                command.append("--"+key.replace("_", "-"))
                command.extend(str(x) for x in (value if isinstance(value, list) else [value]))
        command.extend(["--output", str(output.resolve())])
        start = time.perf_counter()
        row = dict(tag=job["tag"], command=command, cpu=cpu, started_utc=datetime.now(timezone.utc).isoformat())
        try:
            if hashlib.sha256(driver.read_bytes()).hexdigest() != source_hash:
                raise RuntimeError("Frozen driver changed before job launch.")
            with log.open("x") as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=plan.get("timeout_seconds", 2400))
            row["returncode"] = result.returncode
            if result.returncode == 0:
                data = json.loads(output.read_text())
                if data["provenance"]["driver_sha256"] != source_hash:
                    raise RuntimeError("Numerical output has a different source hash.")
                row["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
                row["source_verified"] = True
        except Exception as error:
            row["error"] = repr(error)
        finally:
            row["wall_seconds"] = time.perf_counter()-start
            available.put(cpu)
        return row

    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        futures = [pool.submit(execute, job) for job in plan["jobs"]]
        for future in as_completed(futures):
            row = future.result()
            state["completed"].append(row)
            checkpoint()
            print(json.dumps(row), flush=True)
    state["status"] = "complete" if all(row.get("returncode") == 0 and not row.get("error")
                                        for row in state["completed"]) else "failed_jobs_retained"
    state["finished_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint()
    return 0 if state["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
