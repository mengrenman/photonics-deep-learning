"""Run a bounded, checkpointed 3D FDTD comparison on explicitly assigned CPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

TOPIC = Path(__file__).resolve().parents[1]
ROOT = TOPIC.parents[1]


def planned_jobs():
    jobs = []
    for name, angle in (("fin", 30), ("pair", 0), ("twisted", 0)):
        for resolution in (60, 80):
            jobs.append(dict(tag=f"{name}_a{angle}_r{resolution}", device=name, angle=angle,
                             resolution=resolution))
    jobs.append(dict(tag="fin_a90_r60", device="fin", angle=90, resolution=60))
    for tag, options in (
        ("pml", dict(pml=1.2)), ("duration", dict(after_sources=80)),
        ("padding", dict(padding=0.8)), ("courant", dict(courant=0.25)),
        ("shift", dict(shift_x=0.0075, shift_y=0.0075)),
        ("bandwidth", dict(frequency_width=0.3)),
    ):
        jobs.append(dict(tag=f"fin_a30_r60_{tag}", device="fin", angle=30, resolution=60, **options))
    for name in ("pair", "twisted"):
        for tag, options in (("duration", dict(after_sources=80)), ("pml", dict(pml=1.2))):
            jobs.append(dict(tag=f"{name}_a0_r60_{tag}", device=name, angle=0, resolution=60, **options))
    jobs.append(dict(tag="vacuum_r40", device="vacuum", resolution=40))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--cpus", default="0,4,12,16,20,24,28")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    cpus = [int(c) for c in args.cpus.split(",")]
    if len(cpus) != len(set(cpus)) or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("Select distinct available CPU IDs.")
    folder = TOPIC / "results" / "fdtd"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "campaign.json"
    if manifest.exists():
        raise FileExistsError("Preserve the prior campaign manifest; use a separate follow-up runner.")
    jobs = planned_jobs()
    state = dict(status="planned", started_singapore=datetime.now(ZoneInfo("Asia/Singapore")).isoformat(),
                 cpus=cpus, python=str(args.python), driver_sha256=hashlib.sha256((TOPIC / "fdtd.py").read_bytes()).hexdigest(),
                 driver_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 load_average=os.getloadavg(),
                 host_available_bytes=int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                               if line.startswith("MemAvailable:"))) * 1024,
                 targets=dict(max_complex_entry_change=0.002, converted_phase_change_rad=0.01,
                              phase_minimum_power=0.001, boundary_time_change_target=0.0002,
                              note="Targets are tested, never inferred from energy balance."),
                 jobs=jobs, completed=[])
    manifest.write_text(json.dumps(state, indent=2) + "\n")
    if not args.run:
        return
    available = queue.Queue()
    for cpu in cpus:
        available.put(cpu)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def execute(job):
        cpu = available.get()
        output = folder / (job["tag"] + ".json")
        log = folder / (job["tag"] + ".log")
        command = ["taskset", "-c", str(cpu), str(args.python), "-B", str(TOPIC / "fdtd.py")]
        for key, value in job.items():
            if key != "tag":
                command.extend(["--" + key.replace("_", "-"), str(value)])
        command.extend(["--output", str(output)])
        start = time.perf_counter()
        try:
            if output.exists() or log.exists():
                raise FileExistsError(f"Existing evidence at {output} or {log}")
            with log.open("x") as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=1800)
            return dict(tag=job["tag"], cpu=cpu, command=command, returncode=result.returncode,
                        seconds=time.perf_counter() - start, output=output.name, log=log.name)
        except Exception as exc:
            return dict(tag=job["tag"], cpu=cpu, error=str(exc), seconds=time.perf_counter() - start)
        finally:
            available.put(cpu)

    from concurrent.futures import as_completed
    state["status"] = "running"
    manifest.write_text(json.dumps(state, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        futures = [pool.submit(execute, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            state["completed"].append(result)
            manifest.write_text(json.dumps(state, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    state["status"] = "complete" if all(r.get("returncode") == 0 for r in state["completed"]) else "failed_jobs_retained"
    state["finished_singapore"] = datetime.now(ZoneInfo("Asia/Singapore")).isoformat()
    manifest.write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
