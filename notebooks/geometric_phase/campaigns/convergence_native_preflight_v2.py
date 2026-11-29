"""Exact production-settings native preflight at the two validation resolutions.

Candidate primitive offsets are declared before any scattering data. All nine
inverse-permittivity entries are compared on owned native points, using seven
finite longitudinal planes and every transverse point. No fields advance.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
DRIVER = BASE / "campaigns/snapshots/convergence_v2/fdtd_convergence_v2.py"
DRIVER_HASH = "d5bf5ef89f4151e26fa78dfcff30063703e97eeca7075655aacd37f935df9078"
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
RESOLUTIONS = (40, 60)
SIGNS = {"minus": -1e-9, "plus": 1e-9}
MEMORY = 2 * 1024**3
COORD_TOL = MATERIAL_TOL = 1e-12
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def candidate_offset(resolution):
    cells = round(.55 * resolution)
    if abs(cells - .55 * resolution) > 1e-10:
        raise ValueError("The declared pitch must contain an integer number of cells")
    return .5 / resolution if cells % 2 else 0.


def sample(tag, folder):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    import numpy as np
    import meep as mp
    if digest(DRIVER) != DRIVER_HASH:
        raise RuntimeError("Frozen native initialization driver changed")
    module_spec = importlib.util.spec_from_file_location("native_extension_driver", DRIVER)
    driver = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(driver)
    if mp.count_processors() != 1 or mp.is_single_precision():
        raise RuntimeError("Use serial double-precision Meep")
    mp.verbosity(0)
    r, sign, kind = tag.split("_")
    resolution = int(r[1:])
    shift = SIGNS[sign] + (candidate_offset(resolution) if kind == "primitive" else 0.)
    spec = driver.device("primitive" if kind == "primitive" else "aligned", shift_x=shift)
    settings = dict(driver.DEFAULTS, resolution=resolution, pml=2., padding=.6,
                    pml_reflection=1e-30, frequency_width=.05)
    began = time.perf_counter()
    metadata, arrays = driver.initialize_material(spec, settings, 1.)
    for label in ("ex", "ey", "ez"):
        if not np.isfinite(arrays[label+"_inverse_epsilon"]).all():
            raise RuntimeError("Nonfinite native material")
        for axis in "xyz":
            arrays[label+"_"+axis] = arrays[label+"_i"+axis]/(2*resolution)
    artifact = folder/(tag+".npz")
    with artifact.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    api_paths = (Path(mp.__file__), Path(mp.__file__).parent/"simulation.py",
                 Path(sys.prefix)/"include/meep.hpp", Path(sys.prefix)/"include/meep/vec.hpp")
    record = dict(tag=tag, resolution=resolution, family=sign, kind=kind,
        translation_x=SIGNS[sign], candidate_primitive_offset=candidate_offset(resolution),
        primitive_center_x=shift if kind == "primitive" else None,
        device=spec, settings=settings, layout=driver.layout(spec, settings, 1.),
        native_grid=metadata, source_sha256=SOURCE_HASH,
        dependency_sha256=driver.SOURCE_HASHES,
        api_sha256={str(path): digest(path) for path in api_paths},
        artifact=dict(path=artifact.name, sha256=digest(artifact)),
        elapsed_seconds=time.perf_counter()-began,
        environment=dict(cpu_affinity=sorted(os.sched_getaffinity(0)), meep=mp.__version__,
            numpy=np.__version__, python=sys.version, executable=sys.executable,
            thread_environment={key: os.environ.get(key) for key in THREADS},
            address_space_limit_bytes=MEMORY,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    if metadata["time_steps"] != 0 or digest(DRIVER) != DRIVER_HASH or digest(__file__) != SOURCE_HASH:
        raise RuntimeError("Initialization/source invariant failed")
    write_new(folder/(tag+".json"), record)


def compare(sr, pr, folder):
    import numpy as np
    results = []
    with np.load(folder/sr["artifact"]["path"], allow_pickle=False) as a, \
            np.load(folder/pr["artifact"]["path"], allow_pickle=False) as b:
        lx, pitch = sr["device"]["period"][0], pr["device"]["period"][0]
        for fi, fin in enumerate(sr["device"]["blocks"]):
            rows = []
            for label in ("ex", "ey", "ez"):
                relative = (a[label+"_x"]-fin["center"][0]+lx/2)%lx-lx/2
                allowed = np.flatnonzero((relative >= -pitch/2-COORD_TOL) & (relative < pitch/2-COORD_TOL))
                sx = (relative+pitch/2)%pitch-pitch/2
                px = (b[label+"_x"]-pr["primitive_center_x"]+pitch/2)%pitch-pitch/2
                pairs, distances = [], []
                for pi, x in enumerate(px):
                    distance = abs(sx-x)
                    distance = np.minimum(distance, pitch-distance)
                    si = int(allowed[np.argmin(distance[allowed])])
                    distances.append(float(distance[si]))
                    if distance[si] <= COORD_TOL:
                        pairs.append((pi, si))
                yz = max(float(np.max(abs(a[label+"_"+axis]-b[label+"_"+axis]))) for axis in "yz")
                deltas, count = [], 0
                for pi, si in pairs:
                    mask = a[label+"_owned"][si] & b[label+"_owned"][pi]
                    if np.any(mask):
                        deltas.append(abs(a[label+"_inverse_epsilon"][si]-b[label+"_inverse_epsilon"][pi])[mask])
                        count += int(mask.sum())
                delta = np.concatenate(deltas) if deltas else np.empty((0, 3))
                rows.append(dict(component=label, matched_x_points=len(pairs), primitive_x_points=len(px),
                    unique_supercell_matches=len({si for _, si in pairs}),
                    maximum_coordinate_difference=max([yz, *distances]), compared_owned_points=count,
                    coordinate_passed=(len(pairs) == len(px) == len({si for _, si in pairs}) and yz <= COORD_TOL),
                    maximum_inverse_epsilon_difference_by_column=np.max(delta, axis=0).tolist() if len(delta) else None))
            coord = all(row["coordinate_passed"] for row in rows)
            material = max((max(row["maximum_inverse_epsilon_difference_by_column"]) for row in rows
                if row["maximum_inverse_epsilon_difference_by_column"] is not None), default=None)
            results.append(dict(resolution=sr["resolution"], family=sr["family"], fin_index=fi,
                supercell_tag=sr["tag"], primitive_tag=pr["tag"], rows=rows,
                coordinate_passed=coord, maximum_material_difference=material,
                passed=bool(coord and all(row["compared_owned_points"] > 0 for row in rows)
                            and material is not None and material <= MATERIAL_TOL)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--output-dir", type=Path, default=BASE/"results/convergence_registration_preflight_v2")
    args = parser.parse_args()
    if sorted(os.sched_getaffinity(0)) != [62] or any(os.environ.get(key) != "1" for key in THREADS):
        raise RuntimeError("Use CPU62 and one thread in each numerical library")
    tags = [f"r{r}_{sign}_{kind}" for r in RESOLUTIONS for sign in SIGNS for kind in ("super", "primitive")]
    if args.case:
        if args.case not in tags:
            raise ValueError("Undeclared native case")
        sample(args.case, args.output_dir)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    receipt = dict(started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=SOURCE_HASH,
        driver_sha256=DRIVER_HASH, cases={}, executions=[], comparisons=[], declared_cases=tags,
        coordinate_tolerance=COORD_TOL, material_tolerance=MATERIAL_TOL,
        resource_policy=dict(cpu=62, concurrent_children=1, address_space_bytes=MEMORY,
                             case_wall_seconds=600, minimum_host_reserve_bytes=64*1024**3),
        scope="Zero-step serial native coordinate/material registration on seven finite planes per electric row.",
        limitations=["No scattering, full-volume, or MPI equivalence is certified.",
            "Both translation signs are predeclared; placement is not selected by scattering agreement.",
            "Frozen production driver uses PML thickness 2, R_asymptotic 1e-30, and pulse width .05; no fields advance.",
            "Physical axes follow the native integer mapping verified by the frozen initialization API."])
    write_new(args.output_dir/"start.json", receipt)
    for tag in tags:
        free = next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:"))
        if free < MEMORY+64*1024**3:
            receipt["failure"] = dict(tag=tag, reason="host_memory_reserve", available_bytes=free)
            break
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--case="+tag,
                   "--output-dir="+str(args.output_dir)]
        execution = dict(tag=tag, command=command, started_utc=datetime.now(timezone.utc).isoformat())
        began = time.perf_counter()
        try:
            with (args.output_dir/(tag+".log")).open("x") as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
            execution["returncode"] = process.returncode
            if process.returncode:
                raise RuntimeError("Native child failed; log preserved")
            record = json.loads((args.output_dir/(tag+".json")).read_text())
            if digest(args.output_dir/record["artifact"]["path"]) != record["artifact"]["sha256"]:
                raise RuntimeError("Native artifact hash mismatch")
            receipt["cases"][tag] = record
            if tag.endswith("_primitive"):
                receipt["comparisons"].extend(compare(receipt["cases"][tag.replace("_primitive", "_super")], record, args.output_dir))
        except Exception as error:
            execution["error"] = repr(error)
        execution["wall_seconds"] = time.perf_counter()-began
        write_new(args.output_dir/(tag+".execution.json"), execution)
        receipt["executions"].append(execution)
        print(json.dumps(execution), flush=True)
        if "error" in execution:
            break
    receipt["status"] = "complete" if len(receipt["cases"]) == len(tags) else "incomplete_preserved"
    receipt["sources_unchanged"] = digest(__file__) == SOURCE_HASH and digest(DRIVER) == DRIVER_HASH
    receipt["all_native_pairs_passed"] = bool(receipt["status"] == "complete" and receipt["sources_unchanged"]
                                             and all(row["passed"] for row in receipt["comparisons"]))
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_new(args.output_dir/"receipt.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "all_native_pairs_passed")}))
    if receipt["status"] != "complete" or not receipt["sources_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
