"""Bounded order-resolved lamellar FMM reference for notebook 05.

The geometry is exactly invariant along y. The scalar s/p reductions therefore
solve the same Maxwell problem as a three-dimensional periodic calculation, but
do not validate arbitrary three-dimensional patterned geometries. Every child
has one BLAS thread, a 2 GiB address-space limit, and a 120-second timeout.
Output files are created exclusively and JSON never permits nonfinite numbers.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


TOPIC = Path(__file__).resolve().parents[1]
MODAL = TOPIC.parent / "fourier_modal"
GEOMETRY = dict(period_x=2.2, period_y=0.55, width_x=0.7, width_y=0.55,
                depth=0.2, eps_in=2.25, eps_out=1.0, eps_cover=1.0,
                eps_substrate=1.0, wavelength=1.0, incidence_kx=0.0,
                incidence_ky=0.0, ridge_center_x=0.0)
MEMORY_LIMIT = 2 * 1024**3
TIMEOUT = 120
AMPLITUDE_TARGET = 2e-5
ALTERNATE_FORMULATION_TARGET = 2e-4
EVEN = (8, 16, 24, 32, 48, 64)
ODD = (9, 17, 25, 33, 49, 65)
ALTERNATE = (32, 64, 96, 128)
SOURCE_FILES = {"campaigns/diffraction_fmm_reference.py": Path(__file__).resolve(),
                "../fourier_modal/fmm.py": MODAL / "fmm.py",
                "../fourier_modal/crossed.py": MODAL / "crossed.py"}


def source_hashes():
    return {name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in SOURCE_FILES.items()}


def pack(array):
    import numpy as np
    value = np.asarray(array, complex)
    return np.stack((value.real, value.imag), axis=-1).tolist()


def solve_case(family, truncation, y_truncation=0, control="none"):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    import numpy as np
    sys.path.insert(0, str(MODAL))
    import fmm
    import crossed

    hashes = source_hashes()
    k0 = 2 * np.pi / GEOMETRY["wavelength"]
    height = GEOMETRY["depth"]
    eps_ridge = 1.0 if control == "vacuum" else GEOMETRY["eps_in"]
    eps_groove = eps_ridge if control != "none" else GEOMETRY["eps_out"]
    mx = np.arange(-2, 3)
    kx = 2 * np.pi * mx / GEOMETRY["period_x"]
    kz = np.sqrt(k0**2 - kx**2)
    fields = {port: {name: np.zeros((5, 3, 2), complex) for name in ("E", "H")}
              for port in ("reflection", "transmission")}
    start = time.perf_counter()
    unused_y_amplitude = 0.0
    if family == "crossed":
        cell = crossed.Cell(GEOMETRY["period_x"], GEOMETRY["period_y"],
                            GEOMETRY["width_x"], GEOMETRY["width_y"],
                            eps_ridge, eps_groove)
        KX, KY = crossed.wavevectors(cell, 0.0, 0.0, truncation, y_truncation, k0)
        n = len(KX)
        exterior = crossed.uniform_modes(1.0, KX, KY, k0)
        layer, _ = crossed.grating_modes(cell, KX, KY, truncation, y_truncation,
                                        rule="li", k0=k0)
        scattering = fmm.block_S(exterior, [(layer, height)], exterior)
        incoming = np.eye(2*n)[:, [n//2, n+n//2]]
        keep = y_truncation * (2*truncation+1) + (mx+truncation)
        for port, block, modes in (("reflection", scattering[0], exterior.Fm),
                                   ("transmission", scattering[2], exterior.Fp)):
            state = modes @ block @ incoming
            ex, ey, hx, hy = np.split(state, 4, axis=0)
            ez = (KY[:, None]*hx - KX[:, None]*hy) / k0
            hz = (KX[:, None]*ey - KY[:, None]*ex) / k0
            fields[port]["E"] = np.stack((ex[keep], ey[keep], ez[keep]), axis=1)
            fields[port]["H"] = np.stack((hx[keep], hy[keep], hz[keep]), axis=1)
            off_y = np.abs(KY) > 1e-12
            if off_y.any():
                unused_y_amplitude = max(unused_y_amplitude,
                                        float(np.max(abs(state.reshape(4, n, 2)[:, off_y]))))
    else:
        full_kx = fmm.kx_orders(0.0, GEOMETRY["period_x"], truncation, k0)
        keep = mx + truncation
        for column, pol in ((0, "p"), (1, "s")):
            exterior = fmm.homogeneous_modes(1.0, full_kx, pol, k0)
            layer, _ = fmm.fmm_modes(eps_ridge, eps_groove,
                GEOMETRY["width_x"] / GEOMETRY["period_x"], GEOMETRY["period_x"],
                0.0, truncation, pol, family, k0)
            scattering = fmm.block_S(exterior, [(layer, height)], exterior)
            for port, block, direction in (("reflection", scattering[0], -1),
                                            ("transmission", scattering[2], 1)):
                amplitude = block[keep, truncation]
                e, h = fields[port]["E"], fields[port]["H"]
                if pol == "p":
                    # u=Hy. At normal incidence in vacuum incoming Ex=Hy=1.
                    e[:, 0, column] = direction * kz / k0 * amplitude
                    e[:, 2, column] = -kx / k0 * amplitude
                    h[:, 1, column] = amplitude
                else:
                    e[:, 1, column] = amplitude
                    h[:, 0, column] = -direction * kz / k0 * amplitude
                    h[:, 2, column] = kx / k0 * amplitude
    elapsed = time.perf_counter() - start
    power_grams = {}
    field_relations = []
    for port, direction in (("reflection", -1), ("transmission", 1)):
        e, h = fields[port]["E"], fields[port]["H"]
        gram = np.einsum("mi,mj->mij", e[:, 0].conj(), h[:, 1])
        gram -= np.einsum("mi,mj->mij", e[:, 1].conj(), h[:, 0])
        power_grams[port] = direction * (gram + gram.conj().swapaxes(-1, -2))/2
        wavevector = np.stack((kx, np.zeros(5), direction*kz), axis=-1)
        predicted_h = np.cross(wavevector[:, :, None], e, axis=1) / k0
        field_relations.append(float(np.max(abs(predicted_h-h))))
        field_relations.append(float(np.max(abs(np.einsum("mi,mij->mj", wavevector, e)))))
    total_gram = sum(power_grams.values()).sum(axis=0)
    row = dict(
        id=f"{control}_{family}_M{truncation}_My{y_truncation}", family=family,
        Mx=truncation, My=y_truncation, control=control,
        scalar_fourier_orders=2*truncation+1,
        source_hashes=hashes, numpy_version=np.__version__, python=sys.executable,
        python_version=sys.version, cpu_affinity=sorted(os.sched_getaffinity(0)),
        solve_wall_seconds=elapsed,
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        geometry={**GEOMETRY, "eps_in": eps_ridge, "eps_out": eps_groove},
        orders=[[int(m), 0] for m in mx], kx=kx.tolist(), ky=[0.0]*5, kz=kz.tolist(),
        fields={port: {name: pack(array) for name, array in values.items()}
                for port, values in fields.items()},
        reflection=pack(fields["reflection"]["E"][:, :2]),
        transmission=pack(fields["transmission"]["E"][:, :2]),
        power_grams={port: pack(value) for port, value in power_grams.items()},
        power_per_incident={port: value.diagonal(axis1=-2, axis2=-1).real.tolist()
                            for port, value in power_grams.items()},
        total_reflected_power=np.diag(power_grams["reflection"].sum(axis=0)).real.tolist(),
        total_transmitted_power=np.diag(power_grams["transmission"].sum(axis=0)).real.tolist(),
        lossless_power_operator_defect=float(np.linalg.norm(total_gram-np.eye(2), 2)),
        exterior_maxwell_relation_error=max(field_relations),
        nonzero_y_order_field_max=unused_y_amplitude,
    )
    if control != "none":
        index = np.sqrt(eps_ridge)
        rho = (1-index)/(1+index)
        prop = np.exp(1j*k0*index*height)
        exact_r = rho*(1-prop**2)/(1-rho**2*prop**2)
        exact_t = (1-rho**2)*prop/(1-rho**2*prop**2)
        r, t = np.zeros((5, 2, 2), complex), np.zeros((5, 2, 2), complex)
        r[2], t[2] = exact_r*np.eye(2), exact_t*np.eye(2)
        error = max(np.max(abs(fields["reflection"]["E"][:, :2]-r)),
                    np.max(abs(fields["transmission"]["E"][:, :2]-t)))
        row["analytic_control"] = dict(reflection=pack(r), transmission=pack(t),
            maximum_tangential_amplitude_error=float(error), target=2e-11,
            passed=bool(error < 2e-11))
    if hashes != source_hashes():
        raise RuntimeError("Source changed while this case was running")
    return row


def complex_values(value):
    if len(value) == 2 and all(isinstance(x, (int, float)) for x in value):
        return [complex(*value)]
    return [z for sub in value for z in complex_values(sub)]


def compare(left, right, target):
    changes = {name: max(abs(a-b) for a, b in zip(complex_values(left[name]),
                                                complex_values(right[name])))
               for name in ("reflection", "transmission")}
    error = max(changes.values())
    power_error = max(abs(a-b) for port in ("reflection", "transmission")
                      for aa, bb in zip(left["power_per_incident"][port],
                                        right["power_per_incident"][port])
                      for a, b in zip(aa, bb))
    return dict(left=left["id"], right=right["id"],
                maximum_tangential_amplitude_change=error,
                maximum_order_power_change=power_error,
                port_amplitude_changes=changes, amplitude_target=target,
                passed=error < target)


def write_exclusive(path, value):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=3, metavar=("FAMILY", "MX", "MY"))
    parser.add_argument("--control", choices=("none", "vacuum", "slab"), default="none")
    parser.add_argument("--output-dir", type=Path,
                        default=TOPIC/"results/diffraction_reference")
    args = parser.parse_args()
    if args.case:
        family, mx, my = args.case
        print(json.dumps(solve_case(family, int(mx), int(my), args.control), allow_nan=False))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir/"reference.json"
    if destination.exists():
        raise FileExistsError(destination)
    hashes = source_hashes()
    environment = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[key] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    jobs = [(family, 4, my, control) for family, my in (("II", 0), ("crossed", 1))
            for control in ("vacuum", "slab")]
    jobs += [("II", m, 0, "none") for m in (*EVEN, *ODD)]
    jobs += [("LI", m, 0, "none") for m in ALTERNATE]
    jobs += [("crossed", 8, my, "none") for my in (0, 1, 2)]
    record = dict(
        schema_version=1, timestamp_utc=datetime.now(timezone.utc).isoformat(),
        purpose="Order-resolved independent FMM control for the invariant-y binary grating",
        geometry=GEOMETRY, source_hashes=hashes,
        conventions=dict(time="exp(-i omega t)", source="unit incident electric Ex or Ey, propagation +z",
            reference_planes="entrance z=0; transmission exit z=depth",
            fourier="field=sum_m coefficient_m exp(+i 2 pi m x/period_x)",
            exterior="vacuum, H multiplied by vacuum impedance",
            matrix_axes="order, tangential output Ex/Ey, incident Ex/Ey, real/imag",
            field_axes="order, Cartesian x/y/z, incident Ex/Ey, real/imag",
            power="outward real(E cross H*)_z divided by unit incident flux; common 1/2 cancels",
            power_grams="Hermitian 2x2 matrices: a^dagger G_m a is order power for incident Jones a"),
        resource_policy=dict(address_space_limit_bytes=MEMORY_LIMIT,
            case_wall_timeout_seconds=TIMEOUT, concurrent_children=1,
            cpu_affinity=sorted(os.sched_getaffinity(0)), blas_threads=1),
        limits=["Finite truncation stability is not a proof of continuum accuracy.",
                "The scalar reduction is exact only for this invariant-y geometry.",
                "Crossed and scalar solvers share scattering algebra and are not fully independent implementations.",
                "Lossless power balance alone does not establish Fourier convergence."],
        cases=[], controls=[], failures=[], status="running")
    start = time.perf_counter()
    for family, mx, my, control in jobs:
        identifier = f"{control}_{family}_M{mx}_My{my}"
        command = [sys.executable, str(Path(__file__).resolve()), "--case", family,
                   str(mx), str(my), "--control", control]
        try:
            result = subprocess.run(command, env=environment, capture_output=True,
                                    text=True, timeout=TIMEOUT, check=True)
            row = json.loads(result.stdout)
            write_exclusive(args.output_dir/(identifier+".json"), row)
            record["controls" if control != "none" else "cases"].append(row)
            if control != "none" and not row["analytic_control"]["passed"]:
                raise RuntimeError("Analytic control failed")
            print(f"{identifier}: {row['solve_wall_seconds']:.3f}s, power defect "
                  f"{row['lossless_power_operator_defect']:.3g}", flush=True)
        except Exception as error:
            failure = dict(id=identifier, exception=repr(error),
                           stdout=getattr(error, "stdout", ""), stderr=getattr(error, "stderr", ""))
            for key in ("stdout", "stderr"):
                if isinstance(failure[key], bytes):
                    failure[key] = failure[key].decode(errors="replace")
            record["failures"].append(failure)
            break
    index = {row["id"]: row for row in record["cases"]}
    def comparison(fa, ma, ya, fb, mb, yb, target=AMPLITUDE_TARGET):
        a, b = f"none_{fa}_M{ma}_My{ya}", f"none_{fb}_M{mb}_My{yb}"
        return compare(index[a], index[b], target) if a in index and b in index else None
    convergence = dict(even_ladder=[], odd_ladder=[], alternate_ladder=[],
                       final_family_comparisons=[], crossed_reduction_checks=[])
    for name, family, ladder in (("even_ladder", "II", EVEN),
                                 ("odd_ladder", "II", ODD),
                                 ("alternate_ladder", "LI", ALTERNATE)):
        for a, b in zip(ladder[:-1], ladder[1:]):
            value = comparison(family, a, 0, family, b, 0)
            if value is not None:
                convergence[name].append(value)
    for fa, ma, fb, mb, target in (("II", 64, "II", 65, AMPLITUDE_TARGET),
                                  ("II", 65, "LI", 128, ALTERNATE_FORMULATION_TARGET)):
        value = comparison(fa, ma, 0, fb, mb, 0, target)
        if value is not None:
            convergence["final_family_comparisons"].append(value)
    for my in (0, 1, 2):
        value = comparison("II", 8, 0, "crossed", 8, my, 2e-11)
        if value is not None:
            convergence["crossed_reduction_checks"].append(value)
    convergence["metric"] = "maximum absolute complex tangential E entry across all five propagating orders and both R/T ports"
    convergence["target"] = AMPLITUDE_TARGET
    convergence["alternate_formulation_target"] = ALTERNATE_FORMULATION_TARGET
    record["convergence"] = convergence
    record["selected_reference_id"] = "none_II_M65_My0" if "none_II_M65_My0" in index else None
    record["wall_seconds"] = time.perf_counter()-start
    record["source_hashes_unchanged"] = source_hashes() == hashes
    record["status"] = "complete" if not record["failures"] and record["source_hashes_unchanged"] else "failed_attempts_retained"
    write_exclusive(destination, record)
    print(json.dumps({"status": record["status"], "output": str(destination),
                      "cases": len(record["cases"]), "controls": len(record["controls"]),
                      "wall_seconds": record["wall_seconds"]}), flush=True)
    if record["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
