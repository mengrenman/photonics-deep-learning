"""Validate production-settings prerequisites with independent Yee phase calibration.

The original artifact validator and gate definitions remain unchanged. A
separate amplitude view applies only after each raw record has passed the
original Fourier and continuum-face reconstruction. No saved input is mutated.
Independent vacuum-order calibration is additionally required for admission.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_PATH = ROOT/"campaigns/validate_convergence_preflight_v2.py"
HELPER_PATH = ROOT/"yee_exterior.py"


def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


original=load_module("_unchanged_convergence_prerequisites",ORIGINAL_PATH)
yee=load_module("_calibrated_yee_exterior",HELPER_PATH)


class AmplitudeView:
    """Keep raw-record verification raw; expose corrected amplitudes afterward."""
    def __init__(self, raw_matrices):
        self.raw_matrices=raw_matrices
        self.context={}
        self.records=[]

    def register(self, record, review, label):
        for cp in record["checkpoints"]:
            steps=[row["dt"] for row in cp["time_records"]]
            review.check(label+" equal actual time steps",np.asarray(steps)-steps[0],0)
            review.check(label+" expected Yee time step",steps[0]-record["settings"]["courant"]/record["settings"]["resolution"])
            for plane in cp["planes"]:
                # Holding the plane object here also prevents reuse of its Python id.
                self.context[id(plane)]=(plane,record["orders"],record["settings"]["resolution"],steps[0])
                old=self.raw_matrices(plane)
                new=self(plane)
                for side,(a,b) in enumerate(zip(old,new)):
                    review.check(label+f" phase-only power invariance side{side}",
                        np.einsum("mai,maj->ij",a.conj(),a)-np.einsum("mai,maj->ij",b.conj(),b))
        self.records.append(record)

    def __call__(self, plane):
        raw=self.raw_matrices(plane)
        context=self.context.get(id(plane))
        if context is None:
            return raw
        _,orders,resolution,dt=context
        return yee.correct_face_amplitudes(*raw,orders,resolution,dt,plane["gap"])


def reevaluate(acceptance, plan, manifest, slab_reference):
    """Reuse the immutable v1 gate definitions and raw identity checks."""
    raw_matrices=original.matrices
    view=AmplitudeView(raw_matrices)

    class CalibratedReview(original.Review):
        def record(self, path, expected_sources, *, slab=False):
            # New planes are not registered yet, so all inherited raw checks
            # still compare the saved original continuum amplitudes.
            record,parts=super().record(path,expected_sources,slab=slab)
            view.register(record,self,str(path))
            return record,parts

    review=CalibratedReview()
    original.matrices=view
    try:
        original.run(review,acceptance,plan,manifest,slab_reference)
    finally:
        original.matrices=raw_matrices
    return review,view


def validate_vacuum(review, plan_path, manifest_path, acceptance_path):
    """Independently reconstruct six-component raw fields and prescribed phases."""
    plan, manifest, criteria = map(review.read, (plan_path, manifest_path, acceptance_path))
    review.same("vacuum manifest complete", manifest["status"], "complete")
    review.same("vacuum manifest plan", manifest["plan"], plan)
    review.same("vacuum plan hash", manifest["plan_sha256"], review.digest(plan_path))
    review.same("vacuum criteria hash", plan["acceptance"]["sha256"], review.digest(acceptance_path))
    review.validate_sources(plan["source_sha256"])
    jobs = {job["tag"]: job for job in plan["jobs"]}
    finished = {row["tag"]: row for row in manifest["completed"]}
    review.same("vacuum job coverage", set(finished), set(jobs))
    review.same("vacuum unique results", len(finished), len(manifest["completed"]))
    required = {(r, m) for r in criteria["required_resolutions"] for m in criteria["required_source_orders"]}
    actual_coverage, summaries = set(), []
    for tag, job in jobs.items():
        path = Path(manifest_path).parent/(tag+".json")
        review.same(tag+" return code", finished[tag]["returncode"], 0)
        review.same(tag+" dispatcher verification", finished[tag]["source_binding_artifact_verified"], True)
        review.same(tag+" output hash", review.digest(path), finished[tag]["output_sha256"])
        record = review.read(path)
        review.validate_sources(record["provenance"]["source_sha256"])
        for source, value in plan["source_sha256"].items():
            review.same(tag+" admitted source "+source,
                record["provenance"]["source_sha256"].get(str((ROOT/source).resolve())), value)
        review.same(tag+" double precision", record["provenance"]["single_precision"], False)
        arguments = job["arguments"]
        resolution, order_m = record["settings"]["resolution"], record["source_order"]
        role = (resolution, order_m)
        review.check(tag+" unique calibration role", int(role in actual_coverage), 0)
        actual_coverage.add(role)
        review.same(tag+" source order", order_m, arguments["order"])
        review.same(tag+" physical reference height", record["device"]["height"], arguments["height"])
        review.same(tag+" empty geometry", record["device"]["blocks"], [])
        review.same(tag+" period", record["device"]["period"], [2.2, .55])
        review.same(tag+" component axes", record["component_order"], ["Ex", "Ey", "Hx", "Hy", "Ez", "Hz"])
        review.same(tag+" windows", record["recording_windows"], criteria["required_windows"])
        review.same(tag+" planned windows", record["recording_windows"], arguments["windows"])
        review.same(tag+" planned monitor gaps", record["monitor_gaps"], arguments["gaps"])
        review.same(tag+" fixed layout gap", record["layout"]["layout_gap"], arguments["layout_gap"])
        for key, value in record["settings"].items():
            review.same(tag+" numerical setting "+key, value, arguments.get(key, 1. if key=="wavelength" else None))
        for key in ("relative_complex_transfer", "relative_complex_window_change", "undesired_coefficient_norm_ratio",
                    "relative_component_amplitude", "absolute_channel_amplitude"):
            review.same(tag+" frozen threshold "+key, record["thresholds"][key], criteria[key])
        partials, folder = {}, path.parent/record["partial_directory"]
        for link in record["checkpoint_artifacts"]:
            part_path = folder/link["path"]
            review.same(tag+" checkpoint hash "+link["path"], review.digest(part_path), link["sha256"])
            part = review.read(part_path)
            review.same(tag+" raw descriptor "+link["path"], part["artifact"], link["artifact"])
            review.same(tag+" partial component axes", part["component_order"], record["component_order"])
            for key in ("device", "settings", "layout", "monitor_gaps", "orders"):
                review.same(tag+" partial "+key, part[key], record[key])
            array_path = folder/part["artifact"]["path"]
            review.same(tag+" raw hash "+str(array_path), review.digest(array_path), part["artifact"]["sha256"])
            with np.load(array_path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            for key, description in part["artifact"]["arrays"].items():
                review.same(tag+" array shape "+key, list(arrays[key].shape), description["shape"])
                review.same(tag+" array dtype "+key, str(arrays[key].dtype), description["dtype"])
                review.check(tag+" finite raw "+key, int(not np.isfinite(arrays[key]).all()), 0)
            reconstructed = []
            for i in range(2*len(record["monitor_gaps"])):
                prefix = f"plane{i}"
                fields, weights = arrays[prefix+"_fields"], arrays[prefix+"_w"]
                x, y = arrays[prefix+"_x"], arrays[prefix+"_y"]
                gap = record["monitor_gaps"][i//2]
                requested = (-1 if i%2==0 else 1)*(record["device"]["height"]/2+gap)
                review.check(tag+" actual vacuum plane "+str(i), arrays[prefix+"_z"]-requested)
                values = []
                for order in record["orders"]:
                    phase = np.exp(-1j*(order["kx"]*x[:, None]+order["ky"]*y[None, :]))
                    values.append(np.einsum("xyc,xy,xy->c", fields, weights, phase)/weights.sum())
                reconstructed.append(values)
            reconstructed = np.asarray(reconstructed).reshape(len(record["monitor_gaps"]), 2, len(record["orders"]), 6)
            review.check(tag+" six-component raw projection "+link["path"], reconstructed-original.decode(part["full_coefficients"]))
            review.check(tag+" tangential projection "+link["path"], reconstructed[..., :4]-original.decode(part["coefficients"]))
            key = (part["input"], part["after_sources"])
            review.check(tag+" unique vacuum partial", int(key in partials), 0)
            partials[key] = part
        expected_parts = {(j,w) for j in criteria["required_inputs"] for w in criteria["required_windows"]}
        review.same(tag+" complete source/window partials", set(partials), expected_parts)
        desired = [i for i,o in enumerate(record["orders"]) if abs(o["mx"])==order_m and o["my"]==0]
        review.same(tag+" both desired signs", sorted(record["orders"][i]["mx"] for i in desired), [-order_m, order_m])
        other = [i for i in range(len(record["orders"])) if i not in desired]
        case_rows = []
        for cp in record["checkpoints"]:
            window = cp["after_sources"]
            values = original.decode(cp["coefficients"])
            full = original.decode(cp["full_coefficients"])
            assembled = np.stack([original.decode(partials[(j,window)]["full_coefficients"]) for j in (0,1)], axis=-1)
            review.check(tag+" final full coefficient assembly "+str(window), full-assembled)
            review.check(tag+" final tangential assembly "+str(window), values-full[..., :4, :])
            z = np.asarray(cp["actual_z"])
            review.check(tag+" all planes above source", int(not np.all(z>record["layout"]["source_z"])), 0)
            dt = cp["time_records"][0]["dt"]
            review.check(tag+" equal source time steps", cp["time_records"][1]["dt"]-dt, 0)
            for j in criteria["required_inputs"]:
                column = values[..., j]
                wanted = np.sqrt(np.sum(abs(np.take(column,desired,axis=2))**2,axis=(2,3)))
                unwanted = np.sqrt(np.sum(abs(np.take(column,other,axis=2))**2,axis=(2,3)))
                review.check(tag+" resolved desired source", int(np.any(wanted<=criteria["absolute_channel_amplitude"])), 0)
                leakage = float(np.max(unwanted/wanted))
                saved_leak = next(row for row in cp["analysis"]["undesired_orders"] if row["input"]==j)
                review.check(tag+" leakage identity", leakage-saved_leak["max_undesired_coefficient_norm_ratio"])
                if window == criteria["required_windows"][-1]:
                    review.gate(f"vacuum leakage/{tag}/input{j}", leakage, criteria["undesired_coefficient_norm_ratio"], "vacuum_order")
                for oi in desired:
                    order = record["orders"][oi]
                    kappa = float(yee.vacuum_kz(order["k0"],order["kx"],order["ky"],1/resolution,dt))
                    channel = values[:, :, oi, :, j]
                    groups = {"all_planes": (channel.reshape(-1,4),z.ravel()),
                              "front_planes": (channel[:,0],z[:,0]), "back_planes": (channel[:,1],z[:,1])}
                    stored = next(row for row in cp["analysis"]["transfer_predictions"]
                                  if row["input"]==j and row["order"]["mx"]==order["mx"])
                    for group in criteria["required_groups"]:
                        amplitude, locations = groups[group]
                        sort = np.argsort(locations)
                        amplitude, locations = amplitude[sort], locations[sort]
                        anchor = amplitude[0]
                        denominator = float(np.linalg.norm(anchor))
                        review.check(tag+" nonzero transfer anchor", int(denominator<=criteria["absolute_channel_amplitude"]), 0)
                        dz = locations-locations[0]
                        predicted = np.exp(1j*kappa*dz)[:,None]*anchor
                        error = float(np.max(np.linalg.norm(amplitude-predicted,axis=1)/denominator))
                        saved = stored["groups"][group]
                        review.check(tag+" independently derived Yee kappa", kappa-saved["predicted_discrete_kz"])
                        review.check(tag+" independent transfer identity", error-saved["max_discrete_relative_vector_error"])
                        case_rows.append(dict(window=window,input=j,mx=order["mx"],group=group,
                            derived_kappa=kappa,relative_complex_error=error,
                            continuum_error=saved["max_continuum_relative_vector_error"],
                            prescribed_k_fit=saved["fixed_k_forward_backward_fit"]))
                        if window == criteria["required_windows"][-1]:
                            review.gate(f"vacuum transfer/{tag}/input{j}/m{order['mx']}/{group}",error,
                                criteria["relative_complex_transfer"],"vacuum_order")
        early,late=record["checkpoints"][-2:]
        review.same(tag+" final window pair",[early["after_sources"],late["after_sources"]],criteria["required_windows"][-2:])
        first,last=original.decode(early["coefficients"]),original.decode(late["coefficients"])
        for j in criteria["required_inputs"]:
            for oi in desired:
                denominator=np.linalg.norm(last[:,:,oi,:,j],axis=-1)
                change=float(np.max(np.linalg.norm(first[:,:,oi,:,j]-last[:,:,oi,:,j],axis=-1)/denominator))
                order=record["orders"][oi]
                review.gate(f"vacuum final window/{tag}/input{j}/m{order['mx']}",change,
                    criteria["relative_complex_window_change"],"vacuum_order")
        summaries.append(dict(tag=tag,resolution=resolution,source_order=order_m,settings=record["settings"],
            transfer_measurements=case_rows,native_flux_diagnostics=[cp["analysis"]["native_flux"] for cp in record["checkpoints"]],
            interpretation="Phase transfer and temporal/source purity are calibrated; no continuum impedance or modal-power correction is imposed."))
    review.same("all declared resolution/order calibration roles",actual_coverage,required)
    review.diagnostics["independent_vacuum_calibration"]=summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance",type=Path,default=ROOT/"campaigns/convergence_production_acceptance.json")
    parser.add_argument("--plan",type=Path,default=ROOT/"campaigns/convergence_production_preflight_plan.json")
    parser.add_argument("--manifest",type=Path,default=ROOT/"results/convergence_production_preflight_v2/manifest.json")
    parser.add_argument("--slab-reference",type=Path,default=ROOT/"results/convergence_slab_reference_v2/receipt.json")
    parser.add_argument("--continuum-validation",type=Path,default=ROOT/"results/convergence_production_preflight_v2/continuum_validation.json")
    parser.add_argument("--vacuum-plan",type=Path,default=ROOT/"campaigns/convergence_vacuum_plan_v2.json")
    parser.add_argument("--vacuum-acceptance",type=Path,default=ROOT/"campaigns/convergence_vacuum_acceptance_v2.json")
    parser.add_argument("--vacuum-manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    for name,value in vars(args).items():
        if isinstance(value,Path):setattr(args,name,value.resolve())
    if args.output.exists():raise FileExistsError("Preserve previous calibrated validation attempts.")
    review,error=None,None
    try:
        review,view=reevaluate(args.acceptance,args.plan,args.manifest,args.slab_reference)
        prior=review.read(args.continuum_validation)
        review.same("prior continuum validation complete",prior["status"],"complete")
        review.same("unchanged original validator source",review.digest(ORIGINAL_PATH),prior["source_sha256"])
        review.same("prior raw identities passed",all(row["passed"] for row in prior["checks"]),True)
        for path,value in prior["input_sha256"].items():review.same("unchanged raw prerequisite input "+path,review.digest(path),value)
        review.same("same original gate names and targets",[(g["name"],g["target"]) for g in review.gates],
                    [(g["name"],g["target"]) for g in prior["numerical_gates"]])
        review.diagnostics["continuum_failures_retained"]=[row for row in prior["numerical_gates"] if not row["passed"]]
        review.diagnostics["corrected_original_gate_count"]=len(review.gates)
        review.diagnostics["corrected_original_failed_gates"]=[row for row in review.gates if not row["passed"]]
        review.digest(HELPER_PATH)
        validate_vacuum(review,args.vacuum_plan,args.vacuum_manifest,args.vacuum_acceptance)
        preflight_plan = review.read(args.plan)
        vacuum_plan = review.read(args.vacuum_plan)
        expected = review.read(args.acceptance)["production_settings"]
        for plan_name, physics_plan in (("production", preflight_plan), ("vacuum", vacuum_plan)):
            for job in physics_plan["jobs"]:
                for key, value in expected.items():
                    review.same(plan_name+" shared calibration setting "+job["tag"]+"/"+key,
                                job["arguments"].get(key, 1. if key == "wavelength" else None), value)

    except Exception as exception:
        error=f"{type(exception).__name__}: {exception}"
    if review is None:review=original.Review()
    approved=error is None and original.approval(review.checks,review.gates)
    record=dict(created_utc=datetime.now(timezone.utc).isoformat(),status="complete" if error is None else "validation_incomplete",
        error=error,approved_for_long_campaign=approved,device_continuum_convergence_verified=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_source_sha256=hashlib.sha256(HELPER_PATH.read_bytes()).hexdigest(),
        continuum_validator_source_sha256=hashlib.sha256(ORIGINAL_PATH.read_bytes()).hexdigest(),
        input_sha256=review.inputs,checks=review.checks,numerical_gates=review.gates,
        check_summary=dict(total=len(review.checks),passed=sum(r["passed"] for r in review.checks)),
        gate_summary=dict(total=len(review.gates),passed=sum(r["passed"] for r in review.gates),failed=sum(not r["passed"] for r in review.gates)),
        diagnostics=review.diagnostics,
        phase_transport="Analytic Yee vacuum kappa with actual dt; only exterior gap phase changes. Common exp(i*k0*height), electric/flux basis, powers, and raw simulation records are unchanged.",
        scope="Measurement/reduction admission only, conditional on every original criterion and all independent vacuum-order criteria.",
        limitations=["No fin continuum convergence or interior numerical-dispersion correction is claimed.",
            "E/H interpolation and native-flux diagnostics are retained; the phase-only operation does not calibrate impedance.",
            "Original continuum failures and all unsuccessful vacuum-calibration attempts remain evidence.",
            "A prescribed-k backward-wave fit is diagnostic and cannot substitute for failed mandatory single-wave transfer gates."])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(record,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps(dict(path=str(args.output),approved_for_long_campaign=approved,error=error,
        checks=record["check_summary"],gates=record["gate_summary"])))
    if not approved:raise SystemExit(1)


if __name__=="__main__":
    main()

