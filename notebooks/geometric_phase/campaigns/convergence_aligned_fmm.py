"""Preserved, bounded FMM truncation campaign for the aligned primitive fin.

No cases run on import. The parent requires a frozen plan, a new output
directory, and an explicit CPU allocation. Each child has one BLAS thread,
an address-space limit, a CPU limit, and a parent-enforced wall-time limit.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


TOPIC = next(p for p in Path(__file__).resolve().parents
             if (p/"campaigns/patterned_fmm_reference.py").is_file())
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
GEOMETRY = dict(period_x=.55, period_y=.55, width_x=.28, width_y=.18,
                depth=.43, eps_in=6.25, eps_out=1., eps_cover=1.,
                eps_substrate=1., wavelength=1., theta=0., phi=0., rule="li")
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    """Publish finite JSON exclusively; never replace a prior receipt."""
    serialized = json.dumps(value, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(serialized+"\n")


def read_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan.get("schema_version") != 1 or plan.get("geometry") != GEOMETRY:
        raise ValueError("The plan must specify the fixed aligned primitive geometry")
    cases = plan.get("cases", [])
    if not cases or len({row.get("id") for row in cases}) != len(cases):
        raise ValueError("Distinct planned cases are required")
    for row in cases:
        if (row.get("kind") not in ("vacuum", "slab", "fin")
                or any(type(row.get(k)) is not int or not 1 <= row[k] <= 32 for k in ("Mx", "My"))
                or row["id"] != f"{row['kind']}_Mx{row['Mx']}_My{row['My']}"):
            raise ValueError("Invalid planned case")
    if [row["kind"] for row in cases[:2]] != ["vacuum", "slab"]:
        raise ValueError("Vacuum and slab controls must precede fin cases")
    limits = plan["resource_policy"]
    for name in ("address_space_limit_bytes", "case_wall_seconds", "host_reserve_bytes"):
        if type(limits[name]) not in (float, int) or not math.isfinite(limits[name]) or limits[name] <= 0:
            raise ValueError("Finite positive resource bounds are required")
    if limits["concurrent_children"] != 1 or limits["blas_threads"] != 1:
        raise ValueError("This campaign requires sequential single-threaded cases")
    for value in plan["thresholds"].values():
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError("Finite positive scientific thresholds are required")
    identifiers = {row["id"] for row in cases if row["kind"] == "fin"}
    if plan["selected_reference_id"] not in identifiers:
        raise ValueError("The proposed reference must be a planned fin case")
    for comparison in plan["comparisons"]:
        if (comparison["left"] not in identifiers or comparison["right"] not in identifiers
                or comparison["left"] == comparison["right"] or type(comparison["required"]) is not bool):
            raise ValueError("Comparisons must connect distinct planned fin cases")
    if not plan.get("source_sha256") or not plan.get("historical_input"):
        raise ValueError("Source and historical input hashes must be frozen")
    for name, expected in plan["source_sha256"].items():
        if digest(TOPIC/name) != expected:
            raise ValueError(f"A planned source changed: {name}")
    if plan["source_sha256"]["campaigns/convergence_aligned_fmm.py"] != SOURCE_HASH:
        raise ValueError("The executed runner differs from the planned runner")
    history = plan["historical_input"]
    if digest(TOPIC/history["path"]) != history["sha256"]:
        raise ValueError("The historical input changed")
    return plan


def complex_json(array):
    return [[[float(z.real), float(z.imag)] for z in row] for row in array]


def solve_case(row, plan):
    """Run one dense solve after installing bounds and before importing NumPy."""
    limits = plan["resource_policy"]
    memory_limit = int(limits["address_space_limit_bytes"])
    resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
    cpu_seconds = math.ceil(limits["case_wall_seconds"])
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    if any(os.environ.get(key) != "1" for key in THREAD_VARIABLES):
        raise ValueError("The worker must be started with one numerical thread")
    import numpy as np

    sys.path.insert(0, str(TOPIC.parent/"fourier_modal"))
    import crossed
    import fmm
    expected = plan["source_sha256"]
    if (digest(crossed.__file__) != expected["../fourier_modal/crossed.py"]
            or digest(fmm.__file__) != expected["../fourier_modal/fmm.py"]):
        raise ValueError("The imported numerical modules differ from the frozen sources")
    geometry = dict(plan["geometry"])
    if row["kind"] == "vacuum":
        geometry["eps_in"] = geometry["eps_out"]
    elif row["kind"] == "slab":
        geometry.update(width_x=geometry["period_x"], width_y=geometry["period_y"])
    cell = crossed.Cell(geometry["period_x"], geometry["period_y"],
                        geometry["width_x"], geometry["width_y"], geometry["eps_in"], geometry["eps_out"])
    k0 = 2*np.pi/geometry["wavelength"]
    began = time.perf_counter()
    result = crossed.solve(cell, geometry["depth"], 1., 1., 0., 0., "p",
                           row["Mx"], row["My"], rule=geometry["rule"], k0=k0)
    elapsed = time.perf_counter()-began
    order_count = (2*row["Mx"]+1)*(2*row["My"]+1)
    zero = order_count//2
    indices = [zero, order_count+zero]
    propagating = np.flatnonzero(k0*k0-result["KX"]**2-result["KY"]**2 > 0)
    if propagating.tolist() != [zero]:
        raise ValueError("Only the zero vacuum diffraction order may propagate")
    reflection = result["S"][0][np.ix_(indices, indices)]
    transmission = result["S"][2][np.ix_(indices, indices)]
    if not np.isfinite(reflection).all() or not np.isfinite(transmission).all():
        raise ValueError("The scattering matrices contain nonfinite entries")
    control = None
    if row["kind"] != "fin":
        n = np.sqrt(geometry["eps_in"])
        rho, propagation = (1-n)/(1+n), np.exp(1j*k0*n*geometry["depth"])
        denominator = 1-rho*rho*propagation*propagation
        exact_r = rho*(1-propagation*propagation)/denominator
        exact_t = (1-rho*rho)*propagation/denominator
        error = max(np.max(abs(reflection-exact_r*np.eye(2))), np.max(abs(transmission-exact_t*np.eye(2))))
        control = dict(exact_R=complex_json(exact_r*np.eye(2)), exact_T=complex_json(exact_t*np.eye(2)),
                       max_complex_error=float(error), target=plan["thresholds"]["analytic_control"],
                       passed=bool(error <= plan["thresholds"]["analytic_control"]))
    cplus = np.array([1, 1j])/np.sqrt(2)
    circular = np.column_stack((cplus, cplus.conj()))
    flux_defect = np.linalg.norm(reflection.conj().T@reflection+transmission.conj().T@transmission-np.eye(2), 2)
    output = dict(**row, physical_geometry=geometry, fourier_orders=order_count,
        eigenproblem_dimension=2*order_count, largest_interface_linear_system_dimension=4*order_count,
        zero_order_indices=indices, propagating_order_count=1,
        R_lab=complex_json(reflection), T_lab=complex_json(transmission),
        R_outgoing=complex_json(np.diag([1., -1.])@reflection), T_outgoing=complex_json(transmission),
        T_circular=complex_json(circular.conj().T@transmission@circular),
        reflected_power_per_linear_input=np.sum(abs(reflection)**2, axis=0).tolist(),
        transmitted_power_per_linear_input=np.sum(abs(transmission)**2, axis=0).tolist(),
        flux_operator_defect=float(flux_defect),
        solver_x_input_efficiency_crosscheck=float(max(abs(result["R"].sum()-np.sum(abs(reflection[:, 0])**2)),
            abs(result["T"].sum()-np.sum(abs(transmission[:, 0])**2)))),
        analytic_control=control, solve_seconds=elapsed,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        affinity=sorted(os.sched_getaffinity(0)), numpy=np.__version__, python=sys.version,
        source_sha256=expected, thread_environment={key: os.environ[key] for key in THREAD_VARIABLES})
    if any(digest(TOPIC/name) != value for name, value in expected.items()):
        raise RuntimeError("A source changed during the solve")
    return output


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])*1024
    raise RuntimeError("Linux MemAvailable is required for resource admission")


def run(plan_path, output, cpus):
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    plan = read_plan(plan_path)
    if not cpus or len(set(cpus)) != len(cpus) or len(cpus) > 4 or not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("Select one to four distinct CPUs within the inherited allocation")
    os.sched_setaffinity(0, set(cpus))
    output.mkdir(parents=True, exist_ok=False)
    write_new(output/"plan.json", plan)
    plan_hash = digest(plan_path)
    start = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), plan_path=str(plan_path), plan_sha256=plan_hash,
                 source_sha256=plan["source_sha256"], affinity=sorted(os.sched_getaffinity(0)),
                 host_mem_available_bytes=available_memory(), resource_policy=plan["resource_policy"])
    write_new(output/"start.json", start)
    environment = os.environ.copy()
    environment.update({key: "1" for key in THREAD_VARIABLES})
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed, failure = [], None
    for row in plan["cases"]:
        identifier = row["id"]
        memory = available_memory()
        needed = plan["resource_policy"]["address_space_limit_bytes"]+plan["resource_policy"]["host_reserve_bytes"]
        if memory < needed:
            failure = dict(id=identifier, reason="insufficient_host_memory", available_bytes=memory, required_bytes=needed)
            write_new(output/(identifier+".failure.json"), failure)
            break
        destination = output/(identifier+".json")
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--plan", str(plan_path),
                   "--case-id", identifier, "--case-output", str(destination)]
        began = time.perf_counter()
        status, error = None, None
        with (output/(identifier+".stdout.log")).open("x") as stdout, (output/(identifier+".stderr.log")).open("x") as stderr:
            try:
                process = subprocess.run(command, env=environment, stdout=stdout, stderr=stderr,
                    timeout=plan["resource_policy"]["case_wall_seconds"], check=False)
                status = process.returncode
            except subprocess.TimeoutExpired:
                error = "wall_time_limit"
        execution = dict(id=identifier, command=command, returncode=status, error=error,
                         wall_seconds=time.perf_counter()-began, admitted_mem_available_bytes=memory)
        write_new(output/(identifier+".execution.json"), execution)
        if status != 0 or error is not None or not destination.is_file():
            failure = dict(id=identifier, reason="worker_failed", execution=execution)
            break
        result = json.loads(destination.read_text())
        if (any(result[key] != row[key] for key in ("id", "kind", "Mx", "My"))
                or result["source_sha256"] != plan["source_sha256"]):
            failure = dict(id=identifier, reason="worker_identity_or_source_mismatch")
            break
        completed.append(dict(id=identifier, file=destination.name, sha256=digest(destination),
                              execution_sha256=digest(output/(identifier+".execution.json"))))
        print(f"{identifier}: {result['solve_seconds']:.3f}s, {result['peak_rss_bytes']/2**30:.3f}GiB RSS", flush=True)
        if row["kind"] != "fin" and not result["analytic_control"]["passed"]:
            failure = dict(id=identifier, reason="analytic_control_failed")
            break
    unchanged = digest(plan_path) == plan_hash and all(digest(TOPIC/k) == v for k, v in plan["source_sha256"].items())
    manifest = dict(schema_version=1, status="processes_complete" if failure is None and unchanged else "stopped",
        completed=completed, failure=failure, source_hashes_unchanged=unchanged, start_sha256=digest(output/"start.json"),
        plan_sha256=digest(output/"plan.json"), note="Process completion is separate from scientific convergence; run the independent validator.")
    write_new(output/"manifest.json", manifest)
    if manifest["status"] != "processes_complete":
        raise RuntimeError("FMM campaign stopped; preserved logs and receipts identify the cause")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cpus", type=int, nargs="+")
    parser.add_argument("--case-id")
    parser.add_argument("--case-output", type=Path)
    args = parser.parse_args()
    if args.case_id:
        plan = read_plan(args.plan)
        matches = [row for row in plan["cases"] if row["id"] == args.case_id]
        if len(matches) != 1 or args.case_output is None or args.case_output.exists():
            raise ValueError("Select one planned case and a new case-output path")
        write_new(args.case_output, solve_case(matches[0], plan))
    else:
        if args.output_dir is None or args.cpus is None:
            parser.error("The campaign requires --output-dir and --cpus")
        run(args.plan, args.output_dir, args.cpus)


if __name__ == "__main__":
    main()
