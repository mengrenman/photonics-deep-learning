"""Sequential FDTD retries with a validated one-dimensional empty reference."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

TOPIC = Path(__file__).resolve().parents[1]
ROOT = TOPIC.parents[1]
DRIVER = TOPIC / "fdtd_reduced_reference.py"
FOLDER = TOPIC / "results/fdtd_retry"
JOBS = [
    dict(tag="fin_a30_r80", device="fin", angle=30, resolution=80),
    dict(tag="pair_a0_r80", device="pair", resolution=80),
    dict(tag="pair_a0_r60_padding_duration", device="pair", resolution=60,
         padding=0.8, after_sources=80),
]


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    manifest = FOLDER / "manifest.json"
    if manifest.exists():
        raise FileExistsError("Keep prior retry evidence; use a separate follow-up manifest.")
    source_hash = hashlib.sha256(DRIVER.read_bytes()).hexdigest()
    state = dict(status="running", reason="Two original jobs reached 1800-second limits under concurrent load.",
                 method="Full 3D device runs; independently validated exact 1D vacuum reference.",
                 driver_sha256=source_hash, driver="fdtd_reduced_reference.py", cpu=8,
                 python=sys.executable, started_singapore=datetime.now(ZoneInfo("Asia/Singapore")).isoformat(),
                 jobs=JOBS, completed=[],
                 additional_control="For the pair, increase outer air padding at the longer recording window; keep source and monitor positions fixed.")
    manifest.write_text(json.dumps(state, indent=2) + "\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for job in JOBS:
        output, log = FOLDER / (job["tag"] + ".json"), FOLDER / (job["tag"] + ".log")
        if output.exists() or log.exists():
            raise FileExistsError(f"Preserve {job['tag']} evidence")
        if hashlib.sha256(DRIVER.read_bytes()).hexdigest() != source_hash:
            raise RuntimeError("The numerical driver changed during this retry sequence.")
        command = ["taskset", "-c", "8", sys.executable, "-B", str(DRIVER)]
        for key, value in job.items():
            if key != "tag":
                command.extend(["--" + key.replace("_", "-"), str(value)])
        command.extend(["--output", str(output)])
        start = time.perf_counter()
        try:
            with log.open("x") as stream:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                         stderr=subprocess.STDOUT, timeout=3600)
            row = dict(tag=job["tag"], command=command, returncode=process.returncode,
                       seconds=time.perf_counter() - start, output=output.name, log=log.name)
            if process.returncode == 0:
                data = json.loads(output.read_text())
                row["source_verified"] = data["provenance"]["source_sha256"] == source_hash
                if not row["source_verified"]:
                    raise RuntimeError("Retry output source hash mismatch")
        except Exception as exc:
            row = dict(tag=job["tag"], command=command, error=str(exc), seconds=time.perf_counter() - start)
        state["completed"].append(row)
        manifest.write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    state["status"] = "complete" if all(x.get("returncode") == 0 for x in state["completed"]) else "failed_jobs_retained"
    state["finished_singapore"] = datetime.now(ZoneInfo("Asia/Singapore")).isoformat()
    manifest.write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
