"""Compare primitive and repeated aligned-fin native material registration.

This bounded diagnostic initializes Meep but takes no field time steps. Every
electric row is sampled at its own native Yee points; only owned matching
points enter tensor comparisons. The proposed primitive offsets are tested,
not assumed to match a supercell grid.
"""
from datetime import datetime, timezone
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
FROZEN = BASE / "campaigns/snapshots/diffraction_v3"
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CASES = {f"r{r}_{kind}": (r, kind) for r in (40, 60)
         for kind in ("super", "primitive_zero", "primitive_minus_half", "primitive_plus_half")}
MATCH_TOL = 2e-12
MATERIAL_TOL = 1e-12


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sample(tag, folder):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    import meep as mp
    import numpy as np
    sys.path.insert(0, str(FROZEN))
    import fdtd_diffraction as frozen
    if sorted(os.sched_getaffinity(0)) != [63] or mp.count_processors() != 1 or mp.is_single_precision():
        raise RuntimeError("Use serial double-precision Meep pinned to CPU 63.")
    mp.verbosity(0)
    resolution, kind = CASES[tag]
    spec = copy.deepcopy(frozen.device("aligned"))
    shift = 0.
    if kind != "super":
        shift = {"primitive_zero": 0., "primitive_minus_half": -.5 / resolution,
                 "primitive_plus_half": .5 / resolution}[kind]
        block = copy.deepcopy(spec["blocks"][0])
        block["center"] = [shift, 0., 0.]
        spec.update(name=kind, period=[.55, .55], blocks=[block])
    settings = dict(frozen.DEFAULTS, resolution=resolution, gap=1., padding=.6,
                    frequency_width=.2)
    length, monitors, source_z = frozen.layout(spec, settings)
    start = time.perf_counter()
    sim = mp.Simulation(cell_size=mp.Vector3(*spec["period"], length), dimensions=3,
        resolution=resolution, Courant=settings["courant"], k_point=mp.Vector3(),
        geometry=frozen.geometry(spec), eps_averaging=True,
        boundary_layers=[mp.PML(settings["pml"], direction=mp.Z)],
        sources=[mp.Source(mp.GaussianSource(1., fwidth=.2), component=mp.Ex,
            center=mp.Vector3(z=source_z), size=mp.Vector3(*spec["period"]))])
    sim.init_sim()
    gv = sim.fields.gv
    vec = lambda x: np.array([x.x(), x.y(), x.z()])
    origin = vec(gv.get_origin())
    origin_integer = vec(gv.round_vec(gv.get_origin())).astype(int)
    nx, ny = [round(v * resolution) for v in spec["period"]]
    arrays, rows = {}, []
    for component in (mp.Ex, mp.Ey, mp.Ez):
        label = mp.component_name(component)
        stagger = vec(gv.iyee_shift(component)).astype(int)
        first = origin_integer + stagger
        ix = first[0] + 2 * np.arange(nx)
        iy = first[1] + 2 * np.arange(ny)
        zindices = {round(-first[2] / 2)}
        for face in (-spec["height"] / 2, spec["height"] / 2):
            nearest = round((face - first[2] / (2 * resolution)) * resolution)
            zindices.update([nearest - 1, nearest, nearest + 1])
        iz = first[2] + 2 * np.array(sorted(zindices), int)
        coordinates, mapping_errors = [], []
        for axis, indices in enumerate((ix, iy, iz)):
            points = []
            for value in indices:
                position = [int(ix[0]), int(iy[0]), int(iz[0])]
                position[axis] = int(value)
                integer = mp.ivec(*position)
                index = gv.index(component, integer)
                physical = vec(gv.loc(component, index))
                if not np.array_equal(vec(gv.iloc(component, index)), position):
                    raise RuntimeError("Integer-native location round trip failed.")
                mapping_errors.append(float(np.max(abs(physical - np.array(position)/(2*resolution)))))
                points.append(float(physical[axis]))
            coordinates.append(np.array(points))
        if max(mapping_errors) > 1e-13:
            raise RuntimeError("Native integer/physical coordinates disagree.")
        values = np.empty((nx, ny, len(iz), 3), complex)
        owned = np.empty(values.shape[:-1], bool)
        for i, x in enumerate(ix):
            for j, y in enumerate(iy):
                for k, z in enumerate(iz):
                    point = mp.ivec(int(x), int(y), int(z))
                    owned[i, j, k] = gv.owns(point)
                    values[i, j, k] = [sim.structure.get_chi1inv(component, axis, point)
                                      for axis in (mp.X, mp.Y, mp.Z)]
        arrays[label + "_inverse_epsilon"] = values
        arrays[label + "_owned"] = owned
        for axis, indices, physical in zip("xyz", (ix, iy, iz), coordinates):
            arrays[label + "_i" + axis] = indices
            arrays[label + "_" + axis] = physical
        rows.append(dict(component=label, integer_stagger=stagger.tolist(),
            physical_stagger=vec(gv.yee_shift(component)).tolist(),
            coordinate_mapping_max_error=max(mapping_errors),
            shape=list(values.shape), owned_points=int(owned.sum()),
            excluded_points=int(owned.size-owned.sum())))
    assert sim.fields.t == 0 and sim.meep_time() == 0.
    artifact = folder / (tag + ".npz")
    with artifact.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    record = dict(tag=tag, resolution=resolution, kind=kind, primitive_center_x=shift,
        device=spec, settings=settings, layout_gap=1., monitor_gaps=[.6, .8, 1.],
        nominal_cell=[*spec["period"], length], source_z=source_z,
        outer_monitor_z=monitors, grid_origin=origin.tolist(),
        grid_origin_integer=origin_integer.tolist(), geometry_center=list(sim.geometry_center),
        rows=rows, time_steps=int(sim.fields.t), simulation_time=sim.meep_time(),
        artifact=dict(path=artifact.name, sha256=digest(artifact)),
        source_sha256=SOURCE_HASH,
        dependency_sha256={str(path.relative_to(BASE)): digest(path) for path in
            (FROZEN / "fdtd_diffraction.py", FROZEN / "diffraction.py")},
        api_sha256={str(path): digest(path) for path in
            (Path(mp.__file__), Path(mp.__file__).parent / "simulation.py",
             Path(sys.prefix) / "include/meep.hpp", Path(sys.prefix) / "include/meep/vec.hpp")},
        environment=dict(meep=mp.__version__, numpy=np.__version__, python=sys.version,
            executable=sys.executable, cpu_affinity=sorted(os.sched_getaffinity(0)),
            address_space_limit_bytes=2*1024**3,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        elapsed_seconds=time.perf_counter()-start,
        sampling="Full transverse finite grid, seven native planes near center and faces per electric row; native ownership retained.")
    sim.reset_meep()
    write_json(folder / (tag + ".json"), record)


def compare(records, folder):
    import numpy as np
    results = []
    for resolution in (40, 60):
        super_record = records[f"r{resolution}_super"]
        with np.load(folder / super_record["artifact"]["path"], allow_pickle=False) as super_arrays:
            for kind in ("primitive_zero", "primitive_minus_half", "primitive_plus_half"):
                primitive = records[f"r{resolution}_{kind}"]
                with np.load(folder / primitive["artifact"]["path"], allow_pickle=False) as primitive_arrays:
                    for fin_index, fin in enumerate(super_record["device"]["blocks"]):
                        tensor_rows = []
                        for row in super_record["rows"]:
                            name = row["component"]
                            sx = super_arrays[name+"_x"] - fin["center"][0]
                            px = primitive_arrays[name+"_x"] - primitive["primitive_center_x"]
                            # Compare corresponding points relative to the fin, with x reduced
                            # periodically into its primitive tile; preserve all owned samples.
                            sx = (sx + .275) % .55 - .275
                            px = (px + .275) % .55 - .275
                            # Restrict supercell indices to this fin's own tile. An unmatched
                            # native phase is reported instead of interpolating material.
                            raw_relative = super_arrays[name+"_x"] - fin["center"][0]
                            in_tile = (raw_relative >= -.275-MATCH_TOL) & (raw_relative < .275-MATCH_TOL)
                            matches = []
                            distances = []
                            for pi, x in enumerate(px):
                                distance = abs(sx-x)
                                distance = np.minimum(distance, .55-distance)
                                allowed = np.flatnonzero(in_tile)
                                if len(allowed) == 0:
                                    continue
                                si = int(allowed[np.argmin(distance[allowed])])
                                distances.append(float(distance[si]))
                                if distance[si] <= MATCH_TOL:
                                    matches.append((pi, si))
                            sy, py = super_arrays[name+"_y"], primitive_arrays[name+"_y"]
                            sz, pz = super_arrays[name+"_z"], primitive_arrays[name+"_z"]
                            if sy.shape != py.shape or sz.shape != pz.shape:
                                raise RuntimeError("Unexpected transverse or longitudinal sample shape.")
                            other_error = max(float(np.max(abs(sy-py))), float(np.max(abs(sz-pz))))
                            differences, compared_count = [], 0
                            for pi, si in matches:
                                mask = primitive_arrays[name+"_owned"][pi] & super_arrays[name+"_owned"][si]
                                delta = abs(primitive_arrays[name+"_inverse_epsilon"][pi]
                                            - super_arrays[name+"_inverse_epsilon"][si])
                                if np.any(mask):
                                    differences.append(delta[mask])
                                    compared_count += int(mask.sum())
                            delta = np.concatenate(differences) if differences else np.empty((0, 3))
                            max_difference = np.max(delta, axis=0).tolist() if len(delta) else None
                            tensor_rows.append(dict(component=name, primitive_x_points=len(px),
                                matched_x_points=len(matches), maximum_nearest_x_distance=max(distances),
                                yz_coordinate_error=other_error, compared_owned_points=compared_count,
                                maximum_inverse_epsilon_difference_by_column=max_difference,
                                entries_above_material_tolerance_by_column=(
                                    np.count_nonzero(delta>MATERIAL_TOL, axis=0).tolist() if len(delta) else None),
                                complete_coordinate_match=len(matches)==len(px) and other_error<=MATCH_TOL))
                        coord_pass = all(row["complete_coordinate_match"] for row in tensor_rows)
                        material_max = max((max(row["maximum_inverse_epsilon_difference_by_column"])
                            for row in tensor_rows if row["maximum_inverse_epsilon_difference_by_column"] is not None),
                            default=None)
                        results.append(dict(resolution=resolution, primitive_kind=kind, supercell_fin_index=fin_index,
                            supercell_fin_center=fin["center"], primitive_fin_center=primitive["device"]["blocks"][0]["center"],
                            rows=tensor_rows, complete_coordinate_match=coord_pass,
                            maximum_material_difference=material_max,
                            matched_material_pass=bool(coord_pass and material_max is not None and material_max<=MATERIAL_TOL)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--output-dir", type=Path, default=BASE/"results/convergence_registration_probe")
    args = parser.parse_args()
    if sorted(os.sched_getaffinity(0)) != [63]:
        raise RuntimeError("Run the bounded probe on CPU 63.")
    if args.case:
        sample(args.case, args.output_dir)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    receipt = dict(started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=SOURCE_HASH,
        command=sys.argv, coordinate_match_tolerance=MATCH_TOL, material_match_tolerance=MATERIAL_TOL,
        cases={}, executions=[], scope="Zero-step serial native material/coordinate comparison only.",
        limitations=["No fields, scattering, MPI-partition validation, or full-volume certificate.",
            "Each electric row uses its own staggered native positions; comparisons never interpolate unmatched material.",
            "Only pairs owned in both volumes enter material differences; unowned query values are not physical evidence.",
            "A primitive can agree with one repeated fin but cannot reproduce every fin if the supercell material itself loses primitive periodicity.",
            "Candidate half-cell geometry offsets are hypotheses; actual native coordinates determine whether registration matches."])
    for tag in CASES:
        command=[sys.executable,"-B",str(Path(__file__).resolve()),"--case="+tag,"--output-dir="+str(args.output_dir)]
        execution=dict(tag=tag,command=command)
        started=time.perf_counter()
        try:
            with (args.output_dir/(tag+".log")).open("x") as stream:
                process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=120)
            execution["returncode"]=process.returncode
            if process.returncode:
                raise RuntimeError("Probe failed; preserved log describes the failure.")
            receipt["cases"][tag]=json.loads((args.output_dir/(tag+".json")).read_text())
        except Exception as error:
            execution["error"]=repr(error)
        execution["wall_seconds"]=time.perf_counter()-started
        receipt["executions"].append(execution)
        print(json.dumps(execution),flush=True)
        if "error" in execution:
            break
    if len(receipt["cases"])==len(CASES):
        receipt["comparisons"]=compare(receipt["cases"],args.output_dir)
        receipt["status"]="complete"
    else:
        receipt["status"]="failed_probe_retained"
    receipt["source_hash_unchanged"]=digest(Path(__file__).resolve())==SOURCE_HASH
    write_json(args.output_dir/"receipt.json",receipt)
    if receipt["status"]!="complete" or not receipt["source_hash_unchanged"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()

