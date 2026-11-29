"""Run only the frozen FMM study and its validator in an owned service."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


LAUNCH = Path(__file__).resolve().parent
TOPIC = LAUNCH.parent.parent
OUTPUT = TOPIC / "results/convergence_aligned_fmm_v1"
REQUEST = LAUNCH / "launch_requested.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    requested = json.loads(REQUEST.read_text())
    began = time.perf_counter()
    terminal = dict(started_utc=now(), launch_request_sha256=digest(REQUEST),
                    wrapper_sha256=digest(__file__), producer_returncode=None,
                    validator_returncode=None, scientific_targets_met=None,
                    status="not_started")
    try:
        if digest(__file__) != requested["wrapper_sha256"]:
            raise RuntimeError("The launch wrapper changed")
        for relative, expected in requested["input_sha256"].items():
            if digest(TOPIC / relative) != expected:
                raise RuntimeError(f"A frozen input changed: {relative}")
        if OUTPUT.exists() or sorted(os.sched_getaffinity(0)) != [127]:
            raise RuntimeError("A fresh output and exact CPU127 affinity are required")
        cgroup_name = next(line.split("::", 1)[1] for line in
                           Path("/proc/self/cgroup").read_text().splitlines()
                           if line.startswith("0::"))
        cgroup = Path("/sys/fs/cgroup") / cgroup_name.lstrip("/")
        if cgroup.name != requested["unit"]:
            raise RuntimeError("The service cgroup differs from the admitted unit")
        if int((cgroup / "memory.max").read_text()) != 24 * 2**30:
            raise RuntimeError("The service must enforce exactly24GiB")
        if int((cgroup / "memory.swap.max").read_text()) != 0:
            raise RuntimeError("Service swap must be disabled")
        for key, value in requested["environment"].items():
            if os.environ.get(key) != value:
                raise RuntimeError(f"The environment differs: {key}")
        write_new(LAUNCH / "service_started.json", dict(
            timestamp_utc=now(), pid=os.getpid(), invocation_id=os.environ.get("INVOCATION_ID"),
            cgroup=cgroup_name, affinity=sorted(os.sched_getaffinity(0)),
            memory_max_bytes=int((cgroup / "memory.max").read_text()),
            memory_swap_max_bytes=int((cgroup / "memory.swap.max").read_text()),
            python=sys.version, executable=sys.executable,
            input_sha256=requested["input_sha256"],
            wrapper_sha256=digest(__file__), environment=requested["environment"]))
        terminal["status"] = "producer_running"
        with (LAUNCH / "producer.stdout.log").open("x") as stdout, \
                (LAUNCH / "producer.stderr.log").open("x") as stderr:
            result = subprocess.run(requested["producer_command"],
                                    stdout=stdout, stderr=stderr, check=False)
        terminal["producer_returncode"] = result.returncode
        if (OUTPUT / "manifest.json").is_file():
            with (LAUNCH / "validator.stdout.log").open("x") as stdout, \
                    (LAUNCH / "validator.stderr.log").open("x") as stderr:
                result = subprocess.run(requested["validator_command"],
                                        stdout=stdout, stderr=stderr, check=False)
            terminal["validator_returncode"] = result.returncode
        else:
            terminal["validator_skipped_reason"] = "Producer saved no terminal manifest"
        validation = OUTPUT / "validation.json"
        if validation.is_file():
            result = json.loads(validation.read_text())
            terminal["scientific_targets_met"] = result["scientific_targets_met"]
            terminal["artifact_checks_passed"] = result["artifact_checks_passed"]
        if terminal["producer_returncode"] != 0 or terminal["validator_returncode"] not in (0, 2):
            terminal["status"] = "technical_failure"
        elif terminal["validator_returncode"] == 2:
            terminal["status"] = "processes_complete_scientific_targets_unresolved"
        else:
            terminal["status"] = "processes_complete_scientific_targets_passed"
        terminal["source_hashes_unchanged"] = all(
            digest(TOPIC / path) == value for path, value in requested["input_sha256"].items())
        if not terminal["source_hashes_unchanged"]:
            terminal["status"] = "technical_failure"
        terminal["service_memory_peak_bytes"] = int((cgroup / "memory.peak").read_text())
        terminal["service_memory_events"] = (cgroup / "memory.events").read_text()
    except Exception as error:
        terminal["status"] = "technical_failure"
        terminal["error"] = repr(error)
    finally:
        terminal.update(finished_utc=now(), elapsed_seconds=time.perf_counter() - began)
        terminal["artifact_sha256"] = {
            str(path.relative_to(TOPIC)): digest(path)
            for directory in (OUTPUT, LAUNCH) if directory.exists()
            for path in sorted(directory.iterdir()) if path.is_file()
            and path.name not in ("terminal.json", "service.log")}
        write_new(LAUNCH / "terminal.json", terminal)
        print(json.dumps({key: terminal[key] for key in (
            "status", "producer_returncode", "validator_returncode", "scientific_targets_met")}), flush=True)
    return 1 if terminal["status"] == "technical_failure" else 2 if terminal["validator_returncode"] == 2 else 0


if __name__ == "__main__":
    raise SystemExit(main())
