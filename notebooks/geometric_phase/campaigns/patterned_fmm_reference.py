"""Bounded Fourier-modal reference for an aligned rectangular dielectric fin.

Run from the repository root with the project Python and a caller-selected CPU
affinity. Each truncation runs in a fresh, single-BLAS-thread process with a 2 GiB
address-space limit and a 120-second wall-time limit. Only the centered,
axis-aligned geometry supported by crossed.py is used. The output reports finite
truncation comparisons; passing flux balance does not establish convergence.
"""

import argparse
import cmath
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
MODAL = TOPIC.parent / "fourier_modal"
GEOMETRY = dict(period_x=0.55, period_y=0.55, width_x=0.28, width_y=0.18,
                depth=0.43, eps_in=6.25, eps_out=1.0, eps_cover=1.0,
                eps_substrate=1.0, wavelength=1.0, theta=0.0, phi=0.0,
                rule="li")
TRUNCATIONS = ((3, 3), (5, 5), (7, 7), (9, 9), (9, 5), (5, 9),
               (11, 11), (13, 13), (13, 9), (9, 13))
ADDRESS_SPACE_LIMIT = 2 * 1024**3
CASE_TIMEOUT_SECONDS = 120
AMPLITUDE_COMPARISON_TARGET = 0.002
PHASE_COMPARISON_TARGET = 0.01
PHASE_MINIMUM_POWER = 0.001


def serialize_complex(array):
    return [[[float(z.real), float(z.imag)] for z in row] for row in array]


def solve_case(mx, my, homogeneous=False):
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE_LIMIT, ADDRESS_SPACE_LIMIT))
    import numpy as np

    sys.path.insert(0, str(MODAL))
    import crossed

    geometry = dict(GEOMETRY)
    if homogeneous:
        geometry.update(width_x=geometry["period_x"], width_y=geometry["period_y"])
    cell = crossed.Cell(geometry["period_x"], geometry["period_y"],
                        geometry["width_x"], geometry["width_y"],
                        geometry["eps_in"], geometry["eps_out"])
    k0 = 2 * np.pi / geometry["wavelength"]
    start = time.perf_counter()
    result = crossed.solve(cell, geometry["depth"], 1.0, 1.0, 0.0, 0.0, "p",
                           mx, my, rule=geometry["rule"], k0=k0)
    elapsed = time.perf_counter() - start
    orders = (2 * mx + 1) * (2 * my + 1)
    indices = [orders // 2, orders + orders // 2]
    # Unlike the slab Berreman basis, these exterior coefficients are already
    # tangential electric fields in fixed laboratory Ex,Ey coordinates.
    reflection = result["S"][0][np.ix_(indices, indices)]
    transmission = result["S"][2][np.ix_(indices, indices)]
    propagating = np.flatnonzero(k0**2 - result["KX"]**2 - result["KY"]**2 > 0)
    if propagating.tolist() != [orders // 2]:
        raise ValueError("This reference requires only the zero exterior order to propagate")
    flux_defect = np.linalg.norm(reflection.conj().T @ reflection
                                 + transmission.conj().T @ transmission - np.eye(2), 2)
    c_plus = np.array([1, 1j]) / np.sqrt(2)
    c_minus = c_plus.conj()
    output = transmission @ c_plus
    co, cross = np.vdot(c_plus, output), np.vdot(c_minus, output)
    record = dict(
        kind="homogeneous_control" if homogeneous else "rectangular_fin",
        Mx=mx, My=my, fourier_orders=orders, eigenproblem_dimension=2 * orders,
        solve_wall_seconds=elapsed,
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        affinity=sorted(os.sched_getaffinity(0)), numpy_version=np.__version__,
        zero_order_indices=indices, propagating_order_count_per_exterior=len(propagating),
        zero_order_reflection=serialize_complex(reflection),
        zero_order_transmission=serialize_complex(transmission),
        reflected_power_per_incident_linear=np.sum(abs(reflection)**2, axis=0).tolist(),
        transmitted_power_per_incident_linear=np.sum(abs(transmission)**2, axis=0).tolist(),
        lossless_flux_defect=float(flux_defect),
        cross_linear_amplitude_max=float(max(abs(reflection[0, 1]), abs(reflection[1, 0]),
                                             abs(transmission[0, 1]), abs(transmission[1, 0]))),
        circular_input_sigma=1,
        circular_co_amplitude=[float(co.real), float(co.imag)],
        circular_cross_amplitude=[float(cross.real), float(cross.imag)],
        circular_co_power=float(abs(co)**2), circular_cross_power=float(abs(cross)**2),
        x_input_efficiency_crosscheck=float(max(
            abs(result["R"].sum() - np.sum(abs(reflection[:, 0])**2)),
            abs(result["T"].sum() - np.sum(abs(transmission[:, 0])**2)))),
    )
    if homogeneous:
        n = np.sqrt(geometry["eps_in"])
        rho = (1 - n) / (1 + n)
        propagation = np.exp(1j * k0 * n * geometry["depth"])
        denominator = 1 - rho**2 * propagation**2
        exact_r = rho * (1 - propagation**2) / denominator
        exact_t = (1 - rho**2) * propagation / denominator
        control_error = max(np.max(abs(reflection - exact_r*np.eye(2))),
                            np.max(abs(transmission - exact_t*np.eye(2))))
        record["homogeneous_control"] = dict(
            geometry=geometry, exact_reflection=serialize_complex(exact_r*np.eye(2)),
            exact_transmission=serialize_complex(exact_t*np.eye(2)),
            max_absolute_matrix_error=float(control_error), tolerance=2e-11,
            passed=bool(control_error < 2e-11))
    return record


def compare_cases(left, right):
    """Maximum entrywise matrix changes and directly measured channel changes."""
    errors = {}
    for name in ("zero_order_reflection", "zero_order_transmission"):
        a, b = left[name], right[name]
        errors[name + "_max_absolute_change"] = max(
            abs(complex(*a[i][j]) - complex(*b[i][j]))
            for i in range(2) for j in range(2))
    channels = {}
    for channel in ("co", "cross"):
        a = complex(*left[f"circular_{channel}_amplitude"])
        b = complex(*right[f"circular_{channel}_amplitude"])
        observable = min(abs(a)**2, abs(b)**2) >= PHASE_MINIMUM_POWER
        channels[channel] = dict(
            absolute_amplitude_change=abs(b-a),
            phase_comparison_observable=observable,
            wrapped_phase_change_rad=abs(cmath.phase(b/a)) if observable else None,
        )
    return dict(from_truncation=[left["Mx"], left["My"]],
                to_truncation=[right["Mx"], right["My"]], **errors,
                maximum_change=max(errors.values()), circular_channels=channels)


def convergence_record(cases):
    index = {(x["Mx"], x["My"]): x for x in cases}
    square_pairs = [((3, 3), (5, 5)), ((5, 5), (7, 7)), ((7, 7), (9, 9)),
                    ((9, 9), (11, 11)), ((11, 11), (13, 13))]
    axis_pairs = [((5, 5), (9, 5)), ((5, 5), (5, 9)),
                  ((9, 5), (9, 9)), ((5, 9), (9, 9)),
                  ((9, 9), (13, 9)), ((9, 9), (9, 13)),
                  ((13, 9), (13, 13)), ((9, 13), (13, 13))]
    def comparisons(pairs):
        return [compare_cases(index[a], index[b]) for a, b in pairs if a in index and b in index]
    square, axis = comparisons(square_pairs), comparisons(axis_pairs)
    complete = all(key in index for key in TRUNCATIONS)
    final = square[-1:] + axis[-2:] if complete else []
    target_met = bool(complete and all(x["maximum_change"] < AMPLITUDE_COMPARISON_TARGET for x in final))
    phase_met = bool(complete and all(
        x["circular_channels"]["cross"]["phase_comparison_observable"]
        and x["circular_channels"]["cross"]["wrapped_phase_change_rad"] < PHASE_COMPARISON_TARGET
        for x in final))
    return dict(
        square_successive_changes=square, independent_axis_changes=axis,
        matrix_difference_metric="maximum absolute entry among the complex R and T differences; not a Frobenius norm",
        proposed_absolute_amplitude_target=AMPLITUDE_COMPARISON_TARGET,
        proposed_converted_phase_target_rad=PHASE_COMPARISON_TARGET,
        minimum_channel_power_for_phase_comparison=PHASE_MINIMUM_POWER,
        requested_truncations_complete=complete,
        final_comparisons_meet_proposed_target=target_met,
        final_converted_phase_comparisons_meet_proposed_target=phase_met,
        status="finite_truncation_comparison_not_continuum_certification",
        interpretation=("The selected finite truncations agree within the proposed target; "
                        "higher-order stability and an independent solver remain required."
                        if target_met else
                        "The requested truncations do not yet establish the proposed complex-amplitude "
                        "target. Refine both axes further before treating the largest case as a "
                        "converged reference."),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, type=int)
    parser.add_argument("--homogeneous", action="store_true")
    parser.add_argument("--append", action="store_true",
                        help="Preserve stored rows and run only missing truncations after checking compatibility")
    parser.add_argument("--output", type=Path,
                        default=TOPIC / "results/patterned_fmm_reference.json")
    args = parser.parse_args()
    if args.case:
        print(json.dumps(solve_case(*args.case, homogeneous=args.homogeneous)))
        return
    environment = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[key] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            memory[key + "_bytes"] = int(value.split()[0]) * 1024
    source_files = {"campaigns/patterned_fmm_reference.py": Path(__file__).resolve(),
                    "../fourier_modal/crossed.py": MODAL / "crossed.py",
                    "../fourier_modal/fmm.py": MODAL / "fmm.py"}
    record = dict(
        purpose="Complex Jones amplitudes for a bounded aligned-fin FMM/FDTD comparison",
        timestamp_singapore=datetime.now(ZoneInfo("Asia/Singapore")).isoformat(),
        source_hashes={name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for name, path in source_files.items()},
        python=sys.executable, python_version=sys.version,
        conventions=dict(time="exp(-i omega t)", basis="laboratory Ex,Ey electric amplitudes",
                         reference_planes="physical layer entrance z=0 and exit z=depth",
                         circular="C_sigma=(1,i sigma)/sqrt(2)",
                         power="squared amplitudes; equal vacuum exteriors, zero propagating order only"),
        geometry=GEOMETRY, host_memory_before=memory, load_average_before=list(os.getloadavg()),
        resource_policy=dict(concurrent_cases=1, address_space_limit_bytes=ADDRESS_SPACE_LIMIT,
                             case_wall_timeout_seconds=CASE_TIMEOUT_SECONDS,
                             affinity=sorted(os.sched_getaffinity(0)),
                             environment={key: environment[key] for key in
                                          ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}),
        controls=[], cases=[], failures=[], status="running")
    if args.append:
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous["geometry"] != GEOMETRY:
            raise ValueError("Cannot append: stored physical geometry differs")
        for name in ("../fourier_modal/crossed.py", "../fourier_modal/fmm.py"):
            if previous["source_hashes"][name] != record["source_hashes"][name]:
                raise ValueError(f"Cannot append: numerical solver source changed: {name}")
        if previous["resource_policy"] != record["resource_policy"]:
            raise ValueError("Cannot append: resource settings differ")
        if not all(x["homogeneous_control"]["passed"] for x in previous["controls"]):
            raise ValueError("Cannot append: an earlier homogeneous control failed")
        batches = previous.get("run_batches", [{
            "timestamp_singapore": previous["timestamp_singapore"],
            "source_hashes": previous["source_hashes"],
            "host_memory_before": previous["host_memory_before"],
            "load_average_before": previous["load_average_before"],
            "case_indices": list(range(len(previous["cases"]))),
            "control_indices": list(range(len(previous["controls"]))),
            "status": previous["status"], "convergence_at_end": previous["convergence"],
        }])
        for name in ("controls", "cases", "failures"):
            record[name] = previous[name]
        record["run_batches"] = batches
        record["source_provenance_note"] = (
            "Top-level source hashes describe the latest runner. Each run batch preserves "
            "its own hashes and raw-row indices; earlier row values are retained unchanged.")
    else:
        record["run_batches"] = []
    batch = dict(timestamp_singapore=record["timestamp_singapore"],
                 source_hashes=record["source_hashes"],
                 host_memory_before=memory, load_average_before=record["load_average_before"],
                 case_indices=[], control_indices=[], status="running")
    record["run_batches"].append(batch)

    def save():
        record["convergence"] = convergence_record(record["cases"])
        batch["status"] = record["status"]
        batch["convergence_at_end"] = record["convergence"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    save()
    completed = {(row["Mx"], row["My"]) for row in record["cases"]}
    pending = ([] if record["controls"] else [(3, 3, True)])
    pending += [(a, b, False) for a, b in TRUNCATIONS if (a, b) not in completed]
    for mx, my, control in pending:
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--case", str(mx), str(my)]
        if control:
            command.append("--homogeneous")
        start = time.perf_counter()
        try:
            process = subprocess.run(command, env=environment, text=True, capture_output=True,
                                     timeout=CASE_TIMEOUT_SECONDS, check=True)
            result = json.loads(process.stdout)
        except (subprocess.SubprocessError, json.JSONDecodeError) as error:
            record["failures"].append(dict(Mx=mx, My=my, homogeneous=control,
                                           error=str(error), stderr=getattr(error, "stderr", None)))
            record["status"] = "stopped_after_failure"
            save()
            raise
        result["process_wall_seconds"] = time.perf_counter() - start
        result["stderr"] = process.stderr
        record["controls" if control else "cases"].append(result)
        batch["control_indices" if control else "case_indices"].append(
            len(record["controls" if control else "cases"]) - 1)
        save()
        print(f"{'control' if control else 'fin'} ({mx},{my}): "
              f"solve {result['solve_wall_seconds']:.3f} s; "
              f"RSS {result['peak_process_rss_bytes']/2**20:.1f} MiB; "
              f"flux defect {result['lossless_flux_defect']:.3g}", flush=True)
        if control and not result["homogeneous_control"]["passed"]:
            record["status"] = "stopped_after_control_failure"
            save()
            raise RuntimeError("Homogeneous control failed; fin cases were not launched")
    record["status"] = "completed_requested_truncations"
    save()
    print(record["convergence"]["interpretation"])
    print(args.output)


if __name__ == "__main__":
    main()
