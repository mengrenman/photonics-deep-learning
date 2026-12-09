"""Bounded solver-only performance control of the saved p4 vacuum calculation.

No installed package or production driver is changed. The immutable physics source
is copied into a dedicated snapshot, changing only inverse selection and a BLAS
thread hook around the solve. MKL is an existing workstation library, loaded through
the installed NGSolve adapter's own three function pointers. This adapter currently
requires pip metadata to discover MKL automatically; explicit binding avoids an
installation or a global environment change.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "campaigns/fem3d/source_snapshots/ec4b075ef8c9123da8d1d9d3e638458fada19bdacb5bed6036c5c7362321cdb1"
SNAPSHOT = ROOT / "campaigns/fem3d/performance_snapshot_v2"
OUT = ROOT / "results/fem3d_performance"
MKL = Path("/home/mengren/anaconda3/lib/libmkl_rt.so")
OPENBLAS = Path("/home/mengren/.venvs/photonics-fem3d/lib/python3.12/site-packages/ngsolve_openblas/libopenblasp-r0.3.33.so")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_snapshot(task_manager):
    source = (BASE / "fem3d.py").read_text()
    replacements = {
        "inverse='umfpack'": "inverse=BENCHMARK_SOLVER,flags=BENCHMARK_FLAGS",
        "    magnetic=ng.GridFunction(fes)": "    BENCHMARK_BLAS_HOOK(BENCHMARK_BLAS_THREADS)\n    magnetic=ng.GridFunction(fes)",
        "    solve_seconds=time.perf_counter()-started": "    solve_seconds=time.perf_counter()-started\n    BENCHMARK_BLAS_HOOK(1)",
    }
    assert source.count("inverse='umfpack'") == 2
    for old, new in replacements.items():
        assert old in source
        source = source.replace(old, new)
    begin = source.index("    if spec['condense']:\n", source.index("    magnetic=ng.GridFunction(fes)"))
    end = source.index("    solve_seconds=time.perf_counter()-started", begin)
    block = source[begin:end]
    probe = "    BENCHMARK_ACTIVE_THREADS.append(BENCHMARK_THREAD_QUERY())\n"
    if task_manager:
        block = "    with ng.TaskManager():\n" + "".join("    " + line for line in (probe + block).splitlines(keepends=True))
    else:
        block = probe + block
    source = source[:begin] + block + source[end:]
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    for name, contents in (("fem3d.py", source), ("materials.py", (BASE / "materials.py").read_text())):
        target = SNAPSHOT / name
        if target.exists():
            if target.read_text() != contents:
                raise RuntimeError(f"Preserve the existing different snapshot: {target}")
        else:
            target.write_text(contents)
    return replacements


def bind_existing_mkl():
    import ngsolve.solvers.mkl_pardiso as adapter
    library = ctypes.CDLL(str(MKL))
    adapter._mkl_free_buffers = library.mkl_free_buffers
    adapter._mkl_free_buffers.restype = None
    adapter._mkl_free_buffers.argtypes = []
    adapter._pardiso = library.pardiso
    adapter._pardiso.restype = None
    adapter._mkl_set_num_threads_local = library.MKL_Set_Num_Threads_Local
    adapter._mkl_set_num_threads_local.restype = ctypes.c_int
    adapter._mkl_set_num_threads_local.argtypes = [ctypes.c_int]
    return library, adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("umfpack", "pardiso"))
    parser.add_argument("--blas-threads", type=int, choices=(1, 4), default=1)
    parser.add_argument("--task-manager", action="store_true")
    args = parser.parse_args()
    affinity = sorted(os.sched_getaffinity(0))
    if affinity != [100, 101, 102, 103]:
        raise RuntimeError(f"Expected allocated CPUs 100–103, found {affinity}")
    resource.setrlimit(resource.RLIMIT_AS, (16 * 2**30, 16 * 2**30))
    import numpy as np
    import ngsolve as ng
    from pyngcore import GetNumThreads
    ng.SetNumThreads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    global SNAPSHOT
    if args.task_manager:
        SNAPSHOT = SNAPSHOT.with_name(SNAPSHOT.name + "_taskmanager")
    prefix = OUT / (f"p4_curve5_{args.backend}_blas{args.blas_threads}_threads4"
                    + ("_taskmanager" if args.task_manager else "_v2"))
    if prefix.with_suffix(".json").exists() or prefix.with_suffix(".npz").exists():
        raise RuntimeError("Preserve existing benchmark outputs")
    replacements = prepare_snapshot(args.task_manager)
    blas = ctypes.CDLL(str(OPENBLAS))
    blas.openblas_set_num_threads.argtypes = [ctypes.c_int]
    blas.openblas_get_num_threads.restype = ctypes.c_int
    blas.openblas_get_config.restype = ctypes.c_char_p
    blas.openblas_set_num_threads(1)
    library = adapter = None
    if args.backend == "pardiso":
        library, adapter = bind_existing_mkl()
    sys.path.insert(0, str(SNAPSHOT))
    module_spec = importlib.util.spec_from_file_location("fem3d_performance_snapshot", SNAPSHOT / "fem3d.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.BENCHMARK_SOLVER = args.backend
    module.BENCHMARK_FLAGS = {"ordering": "metis"} if args.backend == "pardiso" else {}
    module.BENCHMARK_BLAS_HOOK = blas.openblas_set_num_threads
    module.BENCHMARK_BLAS_THREADS = args.blas_threads
    module.BENCHMARK_ACTIVE_THREADS = []
    module.BENCHMARK_THREAD_QUERY = GetNumThreads
    case_path = ROOT / "campaigns/fem3d/vacuum_p4_curve5.json"
    spec = {**module.default_spec(), **json.loads(case_path.read_text())}
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    result, arrays = module.run_case(spec)
    wall_seconds = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_SELF)
    cpu_seconds = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    baseline_path = ROOT / "results/fem3d_vacuum_p4_curve5"
    baseline = json.loads(baseline_path.with_suffix(".json").read_text())
    with np.load(baseline_path.with_suffix(".npz")) as stored:
        field_difference = {}
        coordinate_difference = {}
        for name in ("circle_E", "circle_H", "sphere_E", "sphere_H", "surface_E", "surface_H"):
            if arrays[name].shape != stored[name].shape:
                raise RuntimeError(f"Incompatible reference sampling: {name}")
            field_difference[name] = float(np.linalg.norm(arrays[name] - stored[name]) / np.linalg.norm(stored[name]))
        for name in ("circle_points", "sphere_points", "surface_points"):
            coordinate_difference[name] = float(np.max(abs(arrays[name] - stored[name])))
    power_difference = {
        key: abs(result[key] - baseline[key]) / max(abs(baseline[key]), 1e-300)
        for key in ("source_work", "radiation", "end_face_power")
    }
    result["performance_control"] = {
        "backend": args.backend, "inverse_flags": module.BENCHMARK_FLAGS,
        "ngsolve_threads": 4, "blas_solve_threads": args.blas_threads,
        "task_manager_during_solve": args.task_manager,
        "active_ngsolve_threads_before_inverse": module.BENCHMARK_ACTIVE_THREADS,
        "cpu_affinity": affinity, "memory_limit_gib": 16,
        "wall_seconds": wall_seconds, "cpu_seconds": cpu_seconds,
        "average_cpu_cores": cpu_seconds / wall_seconds,
        "baseline_solve_seconds": baseline["solve_seconds"],
        "baseline_total_seconds": baseline["total_seconds"],
        "baseline_peak_rss_gib": baseline["peak_rss_gib"],
        "solve_speedup_against_saved": baseline["solve_seconds"] / result["solve_seconds"],
        "relative_complex_field_difference": field_difference,
        "coordinate_difference": coordinate_difference,
        "relative_power_difference": power_difference,
        "same_ndof": baseline["ndof"] == result["ndof"],
        "same_elements": baseline["elements"] == result["elements"],
        "agreement_gate": max(field_difference.values()) < 1e-8 and max(power_difference.values()) < 1e-8,
        "openblas_configuration": blas.openblas_get_config().decode(),
        "openblas_after_solve_threads": blas.openblas_get_num_threads(),
        "mkl_library": str(MKL) if library else None,
        "mkl_adapter_sha256": digest(adapter.__file__) if adapter else None,
        "source_transformations": replacements,
        "original_source_sha256": {name: digest(BASE / name) for name in ("fem3d.py", "materials.py")},
        "benchmark_driver_sha256": digest(__file__),
        "baseline_receipt_sha256": digest(baseline_path.with_suffix(".json")),
        "baseline_fields_sha256": digest(baseline_path.with_suffix(".npz")),
        "case_spec_sha256": digest(case_path),
        "environment": {key: os.environ.get(key) for key in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "MKL_DYNAMIC", "NGS_NUM_THREADS")},
        "interpretation": "One shared-workstation timing per backend; not a repeatability or high-order scaling study.",
    }
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(prefix.with_suffix(".npz"), **arrays)
    print(json.dumps({key: result[key] for key in ("ndof", "solve_seconds", "total_seconds", "peak_rss_gib", "performance_control")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
