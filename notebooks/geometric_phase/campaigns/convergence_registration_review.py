"""Independently verify saved native registration samples with periodic tiles.

The initial shifted comparison used unwrapped global x for tile membership.
For a positive translation the last tile crosses the periodic boundary; this
review wraps by the full supercell first, preserving the original receipt and
all sampled arrays. No simulation or material interpolation is performed.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]
COORD_TOL, MATERIAL_TOL = 1e-12, 1e-12


def main():
    inputs, checks, comparisons = {}, [], []
    def digest(path):
        path = Path(path)
        path = path if path.is_absolute() else BASE/path
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs[str(path.relative_to(BASE)) if path.is_relative_to(BASE) else str(path)] = value
        return value
    def read(path):
        digest(path)
        return json.loads((BASE/path).read_text())
    def check(name, value, tolerance=0.):
        error=float(np.max(abs(np.asarray(value))))
        checks.append(dict(name=name,error=error,tolerance=tolerance,passed=error<=tolerance))
    folders = ("convergence_registration_probe", "convergence_registration_shifted")
    records = {}
    for folder in folders:
        receipt = read(f"results/{folder}/receipt.json")
        check(folder+" completed",int(receipt["status"]!="complete"))
        for key, row in receipt["cases"].items():
            prefix = Path("results")/folder/Path(key).parent
            individual = read(str(prefix/(Path(key).name+".json")))
            check(folder+"/"+key+" receipt agrees",int(individual!=row))
            source = ("campaigns/convergence_native_registration.py" if folder.endswith("probe")
                      else "campaigns/convergence_native_registration_shifted.py")
            check(folder+"/"+key+" source",int(digest(source)!=row["source_sha256"]))
            for path,value in row["dependency_sha256"].items():
                check(folder+"/"+key+" dependency "+path,int(digest(path)!=value))
            artifact = prefix/row["artifact"]["path"]
            check(folder+"/"+key+" artifact",int(digest(artifact)!=row["artifact"]["sha256"]))
            check(folder+"/"+key+" zero field steps",row["time_steps"])
            with np.load(BASE/artifact,allow_pickle=False) as archive:
                arrays={key:archive[key] for key in archive.files}
            for label in ("ex","ey","ez"):
                for axis in "xyz":
                    check(folder+"/"+key+" physical/native "+label+axis,
                          arrays[label+"_"+axis]-arrays[label+"_i"+axis]/(2*row["resolution"]),1e-13)
            records[(folder,key)]=(row,arrays)
    families=[]
    for r in (40,60):
        for kind in ("primitive_zero","primitive_minus_half","primitive_plus_half"):
            families.append(("convergence_registration_probe",f"r{r}_super",f"r{r}_{kind}","unshifted"))
        for sign in ("minus","plus"):
            kind="primitive_zero" if r==40 else "primitive_plus_half"
            families.append(("convergence_registration_shifted",f"{sign}/r{r}_super",f"{sign}/r{r}_{kind}",sign))
    for folder, skey, pkey, family in families:
        sr,a=records[(folder,skey)]
        pr,b=records[(folder,pkey)]
        lx,pitch=sr["device"]["period"][0],pr["device"]["period"][0]
        for fin_index,fin in enumerate(sr["device"]["blocks"]):
            rows=[]
            for label in ("ex","ey","ez"):
                raw=a[label+"_x"]-fin["center"][0]
                # A tile crossing the cell edge is represented by its periodic image.
                relative=(raw+lx/2)%lx-lx/2
                candidates=np.flatnonzero((relative>=-pitch/2-COORD_TOL)&(relative<pitch/2-COORD_TOL))
                sx=(relative+pitch/2)%pitch-pitch/2
                px=(b[label+"_x"]-pr["primitive_center_x"]+pitch/2)%pitch-pitch/2
                pairs,distances=[],[]
                for pi,x in enumerate(px):
                    distance=abs(sx-x)
                    distance=np.minimum(distance,pitch-distance)
                    si=int(candidates[np.argmin(distance[candidates])])
                    distances.append(float(distance[si]))
                    if distance[si]<=COORD_TOL:pairs.append((pi,si))
                yz=max(float(np.max(abs(a[label+"_"+axis]-b[label+"_"+axis]))) for axis in "yz")
                deltas=[];owned_count=0
                for pi,si in pairs:
                    mask=a[label+"_owned"][si]&b[label+"_owned"][pi]
                    if np.any(mask):
                        deltas.append(abs(a[label+"_inverse_epsilon"][si]-b[label+"_inverse_epsilon"][pi])[mask])
                        owned_count+=int(mask.sum())
                delta=np.concatenate(deltas) if deltas else np.empty((0,3))
                rows.append(dict(component=label,primitive_x_points=len(px),matched_x_points=len(pairs),
                    maximum_nearest_coordinate_distance=max(distances),yz_coordinate_difference=yz,
                    compared_owned_points=owned_count,
                    full_coordinate_match=len(pairs)==len(px) and yz<=COORD_TOL,
                    maximum_tensor_difference_by_column=np.max(delta,axis=0).tolist() if len(delta) else None))
            coord=all(row["full_coordinate_match"] for row in rows)
            material=max((max(row["maximum_tensor_difference_by_column"]) for row in rows
                          if row["maximum_tensor_difference_by_column"] is not None),default=None)
            comparisons.append(dict(folder=folder,family=family,resolution=sr["resolution"],
                supercell_key=skey,primitive_key=pkey,supercell_fin_index=fin_index,rows=rows,
                coordinate_match=coord,maximum_material_difference=material,
                native_pair_passed=bool(coord and material is not None and material<=MATERIAL_TOL)))
    shifted=[row for row in comparisons if row["family"]!="unshifted"]
    receipt=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256=inputs,checks=checks,comparisons=comparisons,
        status="complete" if all(row["passed"] for row in checks) else "integrity_failure",
        all_declared_shifted_native_pairs_passed=all(row["native_pair_passed"] for row in shifted),
        coordinate_tolerance=COORD_TOL,material_tolerance=MATERIAL_TOL,
        correction="Original shifted comparison omitted full-supercell periodic unwrapping for tile membership. Two positive-shift last-fin comparisons therefore reported an unmatched boundary row. This analysis wraps the tile correctly and leaves both original receipts and raw data unchanged.",
        scope="Coordinates and all nine native inverse-permittivity entries on the saved finite owned planes, before any field steps.",
        limitations=["No field/scattering or MPI equivalence is certified.",
            "Negative-control coordinate/material mismatches are preserved and do not count as artifact-integrity failures.",
            "A row with no matched native coordinates has no material comparison, rather than an interpolated or zero-valued error.",
            "Unowned periodic-edge points are excluded from material comparisons even when their coordinates match."])
    destination=BASE/"results/convergence_registration_shifted/review.json"
    with destination.open("x",encoding="utf-8") as stream:
        json.dump(receipt,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps(dict(path=str(destination),checks=len(checks),
        failed_checks=sum(not row["passed"] for row in checks),
        all_declared_shifted_native_pairs_passed=receipt["all_declared_shifted_native_pairs_passed"],
        shifted_maximum_material_difference=max(row["maximum_material_difference"] for row in shifted))))
    if receipt["status"]!="complete":raise SystemExit(1)


if __name__=="__main__":
    main()

