"""Bounded CPU/RSS probe for the existing supported crossed-grating geometry.

This is a resource microbenchmark, not a converged optical study. Each case runs in
a fresh process so its peak RSS includes that process's imports and numerical work.
The parent enforces one BLAS thread and a 30-second timeout for each small case.
Run under taskset; child processes inherit the parent's CPU affinity.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


CASE = dict(period_x=0.55, period_y=0.63, width_x=0.28, width_y=0.17,
            eps_in=6.25, eps_out=1.0, depth=0.43,
            eps_cover=1.0, eps_substrate=1.0, wavelength=1.0,
            theta=0.0, phi=0.0, polarization="p", rule="li")


def measure_case(mx, my):
    import resource
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fourier_modal"))
    import crossed

    cell = crossed.Cell(CASE["period_x"], CASE["period_y"], CASE["width_x"],
                        CASE["width_y"], CASE["eps_in"], CASE["eps_out"])
    start = time.perf_counter()
    response = crossed.solve(cell, CASE["depth"], CASE["eps_cover"], CASE["eps_substrate"],
                             CASE["theta"], CASE["phi"], CASE["polarization"], mx, my,
                             CASE["rule"], k0=2 * np.pi / CASE["wavelength"])
    elapsed = time.perf_counter() - start
    orders = (2 * mx + 1) * (2 * my + 1)
    indices = [orders // 2, orders + orders // 2]
    reflection = response["S"][0][np.ix_(indices, indices)]
    transmission = response["S"][2][np.ix_(indices, indices)]
    # Both exterior media are vacuum and only the zero order propagates here.
    flux_defect = np.linalg.norm(reflection.conj().T @ reflection
                                 + transmission.conj().T @ transmission - np.eye(2), ord=2)
    serial_complex = lambda matrix: [[[float(v.real), float(v.imag)] for v in row] for row in matrix]
    return dict(Mx=mx, My=my, fourier_orders=orders, eigenproblem_dimension=2 * orders,
                solve_wall_seconds=elapsed, peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                numpy_version=np.__version__, affinity=sorted(os.sched_getaffinity(0)),
                lossless_flux_defect=float(flux_defect),
                zero_order_reflection=serial_complex(reflection),
                zero_order_transmission=serial_complex(transmission))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, type=int)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results" / "crossed_small_benchmark.json")
    args = parser.parse_args()
    if args.case:
        print(json.dumps(measure_case(*args.case)))
        return
    environment = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            memory[key + "_bytes"] = int(value.split()[0]) * 1024
    record = dict(purpose="Resource microbenchmark; optical values are not convergence-certified.",
                  timestamp_singapore=datetime.now(ZoneInfo("Asia/Singapore")).isoformat(),
                  python=sys.executable, host_memory_before=memory,
                  load_average_before=list(os.getloadavg()), hardware_threads=os.cpu_count(),
                  environment={key: environment[key] for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                  geometry=CASE, cases=[])
    for mx, my in ((2, 2), (3, 3), (4, 4), (4, 2), (2, 4)):
        start = time.perf_counter()
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--case", str(mx), str(my)],
                                env=environment, capture_output=True, text=True, check=True, timeout=30)
        measured = json.loads(result.stdout)
        measured["process_wall_seconds"] = time.perf_counter() - start
        record["cases"].append(measured)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for case in record["cases"]:
        print(f"({case['Mx']},{case['My']}): solve {case['solve_wall_seconds']:.4f} s; "
              f"peak process RSS {case['peak_process_rss_bytes']/2**20:.1f} MiB")
    print(args.output)


if __name__ == "__main__":
    main()
