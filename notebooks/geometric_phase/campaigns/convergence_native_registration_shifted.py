"""Preserved tiny-translation extension of the native registration probe.

Each sign translates every fin equally before zero-step initialization. At r40
the primitive center is zero; at r60 it is +1/120 before the common translation.
These choices precede field results and are based on measured native coordinates.
"""
from datetime import datetime, timezone
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
SAMPLER = BASE / "campaigns/convergence_native_registration.py"
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SAMPLER_HASH = hashlib.sha256(SAMPLER.read_bytes()).hexdigest()
SHIFTS = {"minus": -1e-9, "plus": 1e-9}
TAGS = ("r40_super", "r40_primitive_zero", "r60_super", "r60_primitive_plus_half")
COORD_TOL, MATERIAL_TOL = 2e-12, 1e-12


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sample(sign, tag, folder):
    spec = importlib.util.spec_from_file_location("registration_probe", SAMPLER)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    if probe.SOURCE_HASH != SAMPLER_HASH:
        raise RuntimeError("Native sampler changed.")
    sys.path.insert(0, str(probe.FROZEN))
    import fdtd_diffraction as frozen
    original = frozen.geometry
    geometries, records = [], []
    def geometry(device):
        shifted = copy.deepcopy(device)
        for block in shifted["blocks"]:
            block["center"][0] += SHIFTS[sign]
        geometries.append(shifted)
        return original(shifted)
    frozen.geometry = geometry
    probe.write_json = lambda path, record: records.append((path, record))
    try:
        probe.sample(tag, folder)
    finally:
        frozen.geometry = original
    assert len(records) == len(geometries) == 1
    path, record = records[0]
    record["untranslated_device"] = record["device"]
    record["device"] = geometries[0]
    record["translation_x"] = SHIFTS[sign]
    if record["kind"] != "super":
        record["primitive_center_x"] = record["device"]["blocks"][0]["center"][0]
    record["sampler_source_sha256"] = record.pop("source_sha256")
    record["source_sha256"] = SOURCE_HASH
    record["input_sha256"] = {"results/convergence_registration_probe/receipt.json":
                               digest(BASE/"results/convergence_registration_probe/receipt.json")}
    assert record["time_steps"] == 0 and record["simulation_time"] == 0
    assert digest(SAMPLER) == SAMPLER_HASH
    write_json(path, record)


def compare(records, folder):
    import numpy as np
    comparisons = []
    for sign in SHIFTS:
        for resolution, primitive_kind in ((40, "primitive_zero"), (60, "primitive_plus_half")):
            super_record = records[f"{sign}/r{resolution}_super"]
            primitive = records[f"{sign}/r{resolution}_{primitive_kind}"]
            with np.load(folder/sign/super_record["artifact"]["path"], allow_pickle=False) as a, \
                    np.load(folder/sign/primitive["artifact"]["path"], allow_pickle=False) as b:
                for fi, fin in enumerate(super_record["device"]["blocks"]):
                    rows = []
                    for row in super_record["rows"]:
                        name = row["component"]
                        raw_sx = a[name+"_x"]-fin["center"][0]
                        sx = (raw_sx+.275) % .55-.275
                        px = (b[name+"_x"]-primitive["primitive_center_x"]+.275) % .55-.275
                        allowed = np.flatnonzero((raw_sx>=-.275-COORD_TOL)&(raw_sx<.275-COORD_TOL))
                        pairs, distances = [], []
                        for pi, x in enumerate(px):
                            distance = abs(sx-x)
                            distance = np.minimum(distance,.55-distance)
                            si = int(allowed[np.argmin(distance[allowed])])
                            distances.append(float(distance[si]))
                            if distance[si]<=COORD_TOL:
                                pairs.append((pi,si))
                        yz=max(float(np.max(abs(a[name+"_"+axis]-b[name+"_"+axis]))) for axis in "yz")
                        differences, count = [], 0
                        for pi,si in pairs:
                            owned=a[name+"_owned"][si]&b[name+"_owned"][pi]
                            delta=abs(a[name+"_inverse_epsilon"][si]-b[name+"_inverse_epsilon"][pi])
                            if np.any(owned):
                                differences.append(delta[owned]);count+=int(owned.sum())
                        delta=np.concatenate(differences) if differences else np.empty((0,3))
                        rows.append(dict(component=name, matched_x_points=len(pairs),
                            primitive_x_points=len(px), maximum_nearest_x_distance=max(distances),
                            yz_coordinate_error=yz, compared_owned_points=count,
                            complete_coordinate_match=len(pairs)==len(px) and yz<=COORD_TOL,
                            maximum_inverse_epsilon_difference_by_column=np.max(delta,axis=0).tolist() if len(delta) else None))
                    coord=all(row["complete_coordinate_match"] for row in rows)
                    material=max((max(row["maximum_inverse_epsilon_difference_by_column"]) for row in rows
                        if row["maximum_inverse_epsilon_difference_by_column"] is not None),default=None)
                    comparisons.append(dict(sign=sign,translation_x=SHIFTS[sign],resolution=resolution,
                        primitive_kind=primitive_kind,supercell_fin_index=fi,rows=rows,
                        complete_coordinate_match=coord,maximum_material_difference=material,
                        matched_material_pass=bool(coord and material is not None and material<=MATERIAL_TOL)))
    return comparisons


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sign",choices=SHIFTS)
    parser.add_argument("--case",choices=TAGS)
    parser.add_argument("--output-dir",type=Path,default=BASE/"results/convergence_registration_shifted")
    args=parser.parse_args()
    if sorted(os.sched_getaffinity(0))!=[63]:
        raise RuntimeError("Use CPU63.")
    if args.case:
        if args.sign is None:raise ValueError("A child case requires a sign.")
        sample(args.sign,args.case,args.output_dir/args.sign);return
    args.output_dir.mkdir(parents=True,exist_ok=False)
    receipt=dict(started_utc=datetime.now(timezone.utc).isoformat(),source_sha256=SOURCE_HASH,
        sampler_source_sha256=SAMPLER_HASH,command=sys.argv,cases={},executions=[],
        coordinate_match_tolerance=COORD_TOL,material_match_tolerance=MATERIAL_TOL,
        input_sha256={"results/convergence_registration_probe/receipt.json":
            digest(BASE/"results/convergence_registration_probe/receipt.json")},
        scope="Serial native registration check with both declared uniform tiny-translation signs; no field time steps.",
        limitations=["Finite owned planes, not every voxel or MPI partition.",
            "Matching a native material sample does not establish scattering equivalence.",
            "Both translation signs are retained; neither is selected by agreement with a scattering reference.",
            "The r60 primitive uses +half a grid cell before the common tiny translation, selected from prior coordinate probes."])
    for sign in SHIFTS:
        (args.output_dir/sign).mkdir()
        for tag in TAGS:
            command=[sys.executable,"-B",str(Path(__file__).resolve()),"--sign="+sign,"--case="+tag,
                     "--output-dir="+str(args.output_dir)]
            execution=dict(sign=sign,tag=tag,command=command);start=time.perf_counter()
            try:
                with (args.output_dir/sign/(tag+".log")).open("x") as stream:
                    child=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=120)
                execution["returncode"]=child.returncode
                if child.returncode:raise RuntimeError("Zero-step child failed; log preserved.")
                receipt["cases"][sign+"/"+tag]=json.loads((args.output_dir/sign/(tag+".json")).read_text())
            except Exception as error:
                execution["error"]=repr(error)
            execution["wall_seconds"]=time.perf_counter()-start
            receipt["executions"].append(execution);print(json.dumps(execution),flush=True)
            if "error" in execution:break
        if "error" in execution:break
    if len(receipt["cases"])==len(SHIFTS)*len(TAGS):
        receipt["comparisons"]=compare(receipt["cases"],args.output_dir)
        receipt["all_declared_coordinate_material_pairs_passed"]=all(row["matched_material_pass"] for row in receipt["comparisons"])
        receipt["status"]="complete"
    else:receipt["status"]="failed_probe_retained"
    receipt["sources_unchanged"]=digest(Path(__file__).resolve())==SOURCE_HASH and digest(SAMPLER)==SAMPLER_HASH
    write_json(args.output_dir/"receipt.json",receipt)
    if receipt["status"]!="complete" or not receipt["sources_unchanged"]:raise SystemExit(1)


if __name__=="__main__":
    main()

