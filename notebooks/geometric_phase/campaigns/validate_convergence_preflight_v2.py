"""Production-settings prerequisite checks with criteria-bound time windows.

This analysis reads stored measurements only. Passing these prerequisites
validates the measurement/reduction workflow; it does not certify fin
continuum convergence. Failed historical controls remain in the evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CIRCULAR = np.array([[1., 1.], [1j, -1j]]) / np.sqrt(2)


def decode(value):
    value = np.asarray(value, float)
    return value[..., 0] + 1j * value[..., 1]


def difference(left, right):
    return float(max(np.max(abs(a-b)) for a, b in zip(left, right)))


def phase_difference(left, right, minimum_power):
    values, count = [], 0
    for a, b in zip(left, right):
        a, b = CIRCULAR.conj().T @ a @ CIRCULAR, CIRCULAR.conj().T @ b @ CIRCULAR
        mask = (abs(a)**2 >= minimum_power) & (abs(b)**2 >= minimum_power)
        values.extend(abs(np.angle(a[mask]*b[mask].conj())).tolist())
        count += int(mask.sum())
    return (max(values) if values else None), count


def matrices(plane):
    return tuple(decode(plane[key]) for key in ("reflection", "transmission"))


def zero_index(record):
    return next(i for i, order in enumerate(record["orders"]) if order["mx"] == order["my"] == 0)


def fresnel(epsilon, height, wavelength):
    n = np.sqrt(epsilon)
    rho = (1-n)/(1+n)
    p = np.exp(2j*np.pi*n*height/wavelength)
    denominator = 1-rho*rho*p*p
    return rho*(1-p*p)/denominator*np.diag([1., -1.]), (1-rho*rho)*p/denominator*np.eye(2)


def approval(checks, gates):
    return bool(checks and gates and all(row["passed"] for row in checks+gates))


class Review:
    def __init__(self):
        self.inputs, self.checks, self.gates, self.diagnostics = {}, [], [], {}

    def digest(self, path):
        path = Path(path)
        path = path if path.is_absolute() else ROOT/path
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        label = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        self.inputs[label] = value
        return value

    def read(self, path):
        path = Path(path)
        path = path if path.is_absolute() else ROOT/path
        self.digest(path)
        return json.loads(path.read_text())

    def check(self, name, error, tolerance=2e-12):
        value = float(np.max(abs(np.asarray(error))))
        self.checks.append(dict(name=name, value=value, target=tolerance,
                               passed=bool(np.isfinite(value) and value <= tolerance)))
        if not self.checks[-1]["passed"]:
            raise ValueError("Artifact/identity check failed: "+name)

    def same(self, name, left, right):
        self.check(name, int(left != right), 0)

    def gate(self, name, value, target, category, **details):
        valid = value is not None and np.isfinite(value)
        self.gates.append(dict(name=name, value=float(value) if valid else None,
            target=target, passed=bool(valid and value <= target), category=category, **details))

    def validate_sources(self, sources):
        for path, expected in sources.items():
            self.same("numerical source "+path, self.digest(path), expected)

    def record(self, path, expected_sources, *, slab=False):
        path = Path(path)
        record = self.read(path)
        self.validate_sources(record["provenance"]["source_sha256"])
        if not slab:
            self.same("double-precision fields "+str(path), record["provenance"]["single_precision"], False)
        for source, value in expected_sources.items():
            self.same("record binds admitted source "+source,
                record["provenance"]["source_sha256"].get(str((ROOT/source).resolve())), value)
        folder = path.parent/record["partial_directory"]
        parts = {}
        for item in record["checkpoint_artifacts"]:
            partial_path = folder/item["path"]
            self.same("partial digest "+str(partial_path), self.digest(partial_path), item["sha256"])
            part = self.read(partial_path)
            self.same("partial descriptor "+str(partial_path), part["artifact"], item["artifact"])
            arrays = {}
            if part["artifact"]:
                artifact = folder/part["artifact"]["path"]
                self.same("partial raw digest "+str(artifact), self.digest(artifact), part["artifact"]["sha256"])
                with np.load(artifact, allow_pickle=False) as archive:
                    arrays = {key: archive[key] for key in archive.files}
                for key, meta in part["artifact"]["arrays"].items():
                    self.same("array shape "+str(artifact)+key, list(arrays[key].shape), meta["shape"])
                    self.same("array dtype "+str(artifact)+key, str(arrays[key].dtype), meta["dtype"])
                    self.check("finite array "+str(artifact)+key, int(not np.isfinite(arrays[key]).all()), 0)
            self.same("partial geometry "+str(partial_path), part["device"], record["device"])
            self.same("partial settings "+str(partial_path), part["settings"], record["settings"])
            self.same("partial fixed layout "+str(partial_path), part["layout"], record["layout"])
            key = (part["kind"], part["input"], part["after_sources"])
            if key in parts:
                raise ValueError("Duplicated input/window partial")
            parts[key] = (part, arrays)
            ng = len(record["monitor_gaps"])
            projected = []
            for i in range(2*ng):
                prefix = f"plane{i}"
                values, weights = arrays[prefix+"_fields"], arrays[prefix+"_w"]
                actual_z = arrays[prefix+"_z"]
                gap = record["monitor_gaps"][i//2]
                z = (-1 if i%2 == 0 else 1)*(record["device"]["height"]/2+gap)
                self.check("actual monitor z "+str(partial_path)+prefix, actual_z-z)
                if part["kind"] in ("reference", "homogeneous_1d"):
                    average = np.sum(values*weights[..., None], axis=tuple(range(values.ndim-1)))/weights.sum()
                    projected.append(average)
                else:
                    x, y = arrays[prefix+"_x"], arrays[prefix+"_y"]
                    result = []
                    for order in record["orders"]:
                        wave = np.exp(-1j*(order["kx"]*x[:, None]+order["ky"]*y[None, :]))
                        result.append(np.einsum("xyc,xy,xy->c", values, weights, wave)/weights.sum())
                    projected.append(result)
            projected = np.asarray(projected)
            if part["kind"] in ("reference", "homogeneous_1d"):
                projected = projected.reshape(ng, 2, 4)
                projected = np.stack((projected, projected[:, :, [1, 0, 3, 2]]*[-1, 1, -1, 1]), axis=-1)
            else:
                projected = projected.reshape(ng, 2, len(record["orders"]), 4)
            self.check("independent raw projection "+str(partial_path), projected-decode(part["fields"]))
        expected = {("reference", None, w) for w in record["recording_windows"]}
        expected |= ({("homogeneous_1d", None, w) for w in record["recording_windows"]} if slab else
                     {("input", j, w) for j in (0, 1) for w in record["recording_windows"]})
        self.same("complete partial input/window coverage "+str(path), set(parts), expected)
        for checkpoint in record["checkpoints"]:
            w = checkpoint["after_sources"]
            reference = decode(parts[("reference", None, w)][0]["fields"])
            if slab:
                uniform = decode(parts[("homogeneous_1d", None, w)][0]["fields"])
                coefficients = np.zeros((len(record["monitor_gaps"]), 2, len(record["orders"]), 4, 2), complex)
                coefficients[:, :, zero_index(record)] = uniform
            else:
                coefficients = np.stack([decode(parts[("input", j, w)][0]["fields"]) for j in (0, 1)], axis=-1)
            for i, plane in enumerate(checkpoint["planes"]):
                gap = record["monitor_gaps"][i]
                self.same("checkpoint gap "+str(path), plane["gap"], gap)
                self.check("checkpoint coefficients "+str(path), coefficients[i]-decode(plane["coefficients"]))
                self.check("checkpoint reference "+str(path), reference[i]-decode(plane["reference_fields"]))
                recovered = []
                k0 = 2*np.pi/record["settings"]["wavelength"]
                kz = np.array([order["kz"] for order in record["orders"]])
                qz = kz/k0
                for side, direction in enumerate((-1, 1)):
                    e = coefficients[i, side, :, :2, :].copy()
                    if side == 0:
                        e[zero_index(record)] -= reference[i, 0, :2, :]
                    e /= np.array([reference[i, side, j, j] for j in (0, 1)])[None, None, :]
                    e[:, 0, :] /= np.sqrt(qz)[:, None]
                    e[:, 1, :] *= direction*np.sqrt(qz)[:, None]
                    factor = (np.exp(-1j*(kz+k0)*gap) if side == 0 else
                              np.exp(1j*k0*record["device"]["height"]+1j*(k0-kz)*gap))
                    recovered.append(e*factor[:, None, None])
                self.check("independent physical-face amplitude "+str(path), difference(recovered, matrices(plane)))
        return record, parts

    def time_planes(self, tag, record, target):
        self.same(tag+" selected windows", record["recording_windows"], self.required_windows)
        first, final = record["checkpoints"]
        for a, b in zip(first["planes"], final["planes"]):
            self.gate(f"{tag} time, gap{a['gap']}", difference(matrices(a), matrices(b)), target, "time")
        for a, b in itertools.combinations(final["planes"], 2):
            self.gate(f"{tag} planes{a['gap']}/{b['gap']}", difference(matrices(a), matrices(b)), target, "planes")


def run(review, acceptance_path, plan_path, manifest_path, slab_path):
    acceptance, plan, manifest = map(review.read, (acceptance_path, plan_path, manifest_path))
    targets = acceptance["targets"]
    review.required_windows = acceptance["required_windows"]
    review.same("two ordered selected windows", len(review.required_windows) == 2 and
                0 < review.required_windows[0] < review.required_windows[1], True)
    review.same("frozen acceptance binding", review.digest(acceptance_path), plan["acceptance"]["sha256"])
    review.same("manifest physics plan", manifest["plan"], plan)
    review.same("manifest plan digest", manifest["plan_sha256"], review.digest(plan_path))
    review.same("prerequisite manifest completed", manifest["status"], "complete")
    review.validate_sources(plan["source_sha256"])
    jobs = {job["tag"]: job for job in plan["jobs"]}
    expected_tags = {"vacuum_r40", "slab_r40", "grating_r40", "grating_r60", "aligned_r40_single_plus"}
    expected_tags |= {f"{device}_r{r}_{sign}" for device in ("aligned", "primitive") for r in (40, 60) for sign in ("minus", "plus")}
    review.same("all thirteen declared prerequisite roles", set(jobs), expected_tags)
    completed = {row["tag"]: row for row in manifest["completed"]}
    review.same("completed case coverage", set(completed), set(jobs))
    review.same("unique completed cases", len(completed), len(manifest["completed"]))
    records, parts = {}, {}
    for tag, job in jobs.items():
        finished = completed[tag]
        review.same(tag+" child return code", finished["returncode"], 0)
        review.same(tag+" dispatcher verified", finished["source_binding_artifact_verified"], True)
        path = Path(manifest_path).parent/(tag+".json")
        review.same(tag+" output digest", review.digest(path), finished["output_sha256"])
        record, raw = review.record(path, plan["source_sha256"])
        records[tag], parts[tag] = record, raw
        args = job["arguments"]
        for key in record["settings"]:
            review.same(tag+" setting "+key, record["settings"][key], args.get(key, 1. if key=="wavelength" else None))
        review.same(tag+" geometry name", record["device"]["name"], args["geometry"])
        review.same(tag+" monitor gaps", record["monitor_gaps"], args["gaps"])
        review.same(tag+" layout gap", record["layout"]["layout_gap"], args["layout_gap"])
        review.same(tag+" capture", record["raw_plane_fields_captured"], True)
        review.same(tag+" planned windows", record["recording_windows"], args["windows"])
        if args["geometry"] in ("vacuum", "slab", "grating"):
            review.same(tag+" calibration period", record["device"]["period"], [2.2, .55])
            review.same(tag+" calibration height", record["device"]["height"], .2)
            if args["geometry"] == "vacuum":
                review.same(tag+" no dielectric", record["device"]["blocks"], [])
            else:
                review.same(tag+" one calibration block", len(record["device"]["blocks"]), 1)
                block = record["device"]["blocks"][0]
                review.same(tag+" calibration permittivity", block["epsilon"], 2.25)
                review.same(tag+" calibration center", block["center"], [0., 0., 0.])
                review.same(tag+" calibration orientation", block["angle_deg"], 0.)
                review.same(tag+" calibration size", block["size"],
                    [.7, .55, .2] if args["geometry"] == "grating" else [2.2, .55, .2])
                review.same(tag+" infinite calibration direction", block.get(
                    "infinite_y" if args["geometry"] == "grating" else "infinite_xy"), True)
        review.time_planes(tag, record, targets["plane_and_time_change"])

    native = review.read(acceptance["native_receipt"]["path"])
    review.same("native receipt digest", review.digest(acceptance["native_receipt"]["path"]), acceptance["native_receipt"]["sha256"])
    review.same("native receipt complete", native["status"], "complete")
    review.same("native declared sources unchanged", native["sources_unchanged"], True)
    review.same("native sampler source", review.digest(acceptance["native_sampler_source"]), native["source_sha256"])
    expected_native = {(r, sign, fin) for r in (40, 60) for sign in ("minus", "plus") for fin in range(4)}
    actual_native = set()
    native_folder = (ROOT/acceptance["native_receipt"]["path"]).parent
    sampler_spec = __import__("importlib.util", fromlist=["spec_from_file_location"])
    spec = sampler_spec.spec_from_file_location("_native_preflight_readback", ROOT/acceptance["native_sampler_source"])
    sampler = sampler_spec.module_from_spec(spec)
    spec.loader.exec_module(sampler)
    comparisons = []
    for r in (40, 60):
        for sign in ("minus", "plus"):
            sr, pr = [native["cases"][f"r{r}_{sign}_{kind}"] for kind in ("super", "primitive")]
            comparisons.extend(sampler.compare(sr, pr, native_folder))
    review.same("native comparison reconstructed from raw arrays", comparisons, native["comparisons"])
    for row in comparisons:
        r, sign, fin = row["resolution"], row["family"], row["fin_index"]
        actual_native.add((r, sign, fin))
        review.gate(f"native material r{r}/{sign}/fin{fin}", row["maximum_material_difference"],
                    targets["native_material_difference"], "native")
        coordinate_error = max(x["maximum_coordinate_difference"] for x in row["rows"]) if row["coordinate_passed"] else None
        review.gate(f"native coordinates r{r}/{sign}/fin{fin}", coordinate_error,
                    targets["native_coordinate_difference"], "native")
    review.same("both signs and all four native fins", actual_native, expected_native)
    review.same("eight native cases", set(native["cases"]),
                {f"r{r}_{sign}_{kind}" for r in (40, 60) for sign in ("minus", "plus") for kind in ("super", "primitive")})
    for r in (40, 60):
        for sign in ("minus", "plus"):
            for device, native_kind in (("aligned", "super"), ("primitive", "primitive")):
                tag = f"{device}_r{r}_{sign}"
                key = f"r{r}_{sign}_{native_kind}"
                row = native["cases"][key]
                review.same(tag+" native individual record", review.read(native_folder/(key+".json")), row)
                review.same(tag+" native array hash", review.digest(native_folder/row["artifact"]["path"]), row["artifact"]["sha256"])
                review.same(tag+" native source", row["source_sha256"], native["source_sha256"])
                review.validate_sources(row["dependency_sha256"])
                review.validate_sources(row["api_sha256"])
                review.same(tag+" zero native time steps", row["native_grid"]["time_steps"], 0)
                review.same(tag+" zero native simulation time", row["native_grid"]["simulation_time"], 0.)
                review.same(tag+" native geometry binding", records[tag]["device"], row["device"])
                review.same(tag+" native settings binding", records[tag]["settings"], row["settings"])
                review.same(tag+" native fixed layout", records[tag]["layout"], row["layout"])
                for execution in records[tag]["execution"]:
                    for k in ("origin", "resolution", "dimensions", "rows", "native_grid_cells", "fin_center_offsets_in_grid_cells"):
                        review.same(tag+" actual field/native registration "+k, execution["native_grid"][k], row["native_grid"][k])
            a, b = records[f"aligned_r{r}_{sign}"], records[f"primitive_r{r}_{sign}"]
            for ac, bc in zip(a["checkpoints"], b["checkpoints"]):
                for ap, bp in zip(ac["planes"], bc["planes"]):
                    aligned = matrices(ap)
                    primitive = matrices(bp)
                    review.gate(f"primitive equivalence r{r}/{sign}/{ac['after_sources']}/{ap['gap']}",
                        difference([v[zero_index(a)] for v in aligned], [v[zero_index(b)] for v in primitive]),
                        targets["primitive_supercell_amplitude"], "primitive")
                    gram = sum(v.conj().T@v for port in aligned for i,v in enumerate(port) if i != zero_index(a))
                    review.gate(f"forbidden power r{r}/{sign}/{ac['after_sources']}/{ap['gap']}",
                        float(np.linalg.norm(gram, 2)), targets["forbidden_order_power"], "primitive")

    multi, single = records["aligned_r40_plus"], records["aligned_r40_single_plus"]
    for key in ("device", "settings", "layout", "orders", "recording_windows", "execution"):
        if key != "execution":
            review.same("monitor-list fixed "+key, multi[key], single[key])
    for j in (0, 1):
        review.same("monitor-list native grid "+str(j), multi["execution"][j]["native_grid"], single["execution"][j]["native_grid"])
    for mcp, scp in zip(multi["checkpoints"], single["checkpoints"]):
        a = next(p for p in mcp["planes"] if p["gap"] == .8)
        b = scp["planes"][0]
        error = difference([decode(a[k]) for k in ("reflection","transmission","coefficients","reference_fields")],
                           [decode(b[k]) for k in ("reflection","transmission","coefficients","reference_fields")])
        review.gate("monitor-list invariance "+str(mcp["after_sources"]), error, targets["monitor_list_invariance"], "measurement")

    vacuum = records["vacuum_r40"]
    exact_r = np.zeros((len(vacuum["orders"]), 2, 2), complex)
    exact_t = exact_r.copy()
    exact_t[zero_index(vacuum)] = np.exp(2j*np.pi*vacuum["device"]["height"]/vacuum["settings"]["wavelength"])*np.eye(2)
    for cp in vacuum["checkpoints"]:
        for plane in cp["planes"]:
            review.gate(f"vacuum identity/{cp['after_sources']}/{plane['gap']}",
                        difference(matrices(plane), [exact_r, exact_t]), targets["vacuum_identity"], "vacuum")

    fmm = review.read("results/diffraction_reference/reference.json")
    selected = next(row for row in fmm["cases"] if row["id"] == fmm["selected_reference_id"])
    for key, value in dict(period_x=2.2, period_y=.55, width_x=.7, width_y=.55,
                           depth=.2, eps_in=2.25, eps_out=1., eps_cover=1., eps_substrate=1.,
                           wavelength=1., incidence_kx=0., incidence_ky=0., ridge_center_x=0.).items():
        review.same("independent FMM geometry "+key, selected["geometry"][key], value)
    for path, value in fmm["source_hashes"].items():
        review.same("FMM source "+path, review.digest(path), value)
    calibration = []
    for r in (40, 60):
        record = records[f"grating_r{r}"]
        review.same("all five calibration orders", [[o["mx"],o["my"]] for o in record["orders"]],
                    [[m,0] for m in range(-2,3)])
        reference = []
        qz = np.array([o["kz"]/o["k0"] for o in record["orders"]])
        for port, sign in (("reflection",-1), ("transmission",1)):
            value = decode(selected[port]).copy()
            value[:,0,:] /= np.sqrt(qz)[:,None]
            value[:,1,:] *= sign*np.sqrt(qz)[:,None]
            reference.append(value)
        rows = []
        for plane in record["checkpoints"][-1]["planes"]:
            actual = matrices(plane)
            amplitude = difference(actual, reference)
            phase, count = phase_difference(actual, reference, targets["phase_minimum_power"])
            rows.append(dict(gap=plane["gap"],amplitude=amplitude,phase=phase,qualified_phase_channels=count))
            if r==60:
                review.gate("grating r60 amplitude/"+str(plane["gap"]),amplitude,targets["complex_amplitude"],"calibration")
                review.gate("grating r60 qualified phase/"+str(plane["gap"]),phase,targets["qualified_phase_rad"],"calibration")
        calibration.append(dict(resolution=r,planes=rows))
    for low, high in zip(calibration[0]["planes"], calibration[1]["planes"]):
        review.gate("grating amplitude improves/"+str(high["gap"]), high["amplitude"]-low["amplitude"],0.,"calibration")
        review.gate("grating phase improves/"+str(high["gap"]), high["phase"]-low["phase"],0.,"calibration")
    review.diagnostics["grating_reference"] = calibration

    slab_receipt = review.read(slab_path)
    review.same("slab reference complete",slab_receipt["status"],"complete")
    slab_records={}
    for row in slab_receipt["cases"]:
        r=row["settings"]["resolution"]
        path=Path(slab_path).parent/f"r{r}.json"
        actual,_=review.record(path,plan["source_sha256"],slab=True)
        review.same("slab receipt matches r"+str(r),actual,row)
        slab_records[r]=actual
        review.time_planes("one_d_slab_r"+str(r),actual,targets["plane_and_time_change"])
        exact=fresnel(2.25,.2,1.)
        for cp in actual["checkpoints"]:
            for plane in cp["planes"]:
                value=[v[zero_index(actual)] for v in matrices(plane)]
                error=difference(value,exact)
                phase,count=phase_difference(value,exact,targets["phase_minimum_power"])
                if r==80:
                    review.gate(f"slab r80 analytic amplitude/{cp['after_sources']}/{plane['gap']}",error,targets["complex_amplitude"],"slab")
                    review.gate(f"slab r80 analytic phase/{cp['after_sources']}/{plane['gap']}",phase,targets["qualified_phase_rad"],"slab")
    review.same("slab reference resolutions",set(slab_records),{40,80})
    a,b=slab_records[40],records["slab_r40"]
    for key in ("device","settings","layout","monitor_gaps","recording_windows","orders"):
        review.same("homogeneous reduction identical "+key,a[key],b[key])
    for ac,bc in zip(a["checkpoints"],b["checkpoints"]):
        for ap,bp in zip(ac["planes"],bc["planes"]):
            complex_keys=("reflection","transmission","coefficients","reference_fields")
            error=difference([decode(ap[k]) for k in complex_keys],[decode(bp[k]) for k in complex_keys])
            error=max(error,difference([np.asarray(ap[k]) for k in ("reference_flux","device_net_flux")],
                                       [np.asarray(bp[k]) for k in ("reference_flux","device_net_flux")]))
            review.gate(f"exact slab1D/3D/{ac['after_sources']}/{ap['gap']}",error,targets["slab_1d_3d_equivalence"],"slab")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance",type=Path,default=ROOT/"campaigns/convergence_production_acceptance.json")
    parser.add_argument("--plan",type=Path,default=ROOT/"campaigns/convergence_production_preflight_plan.json")
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--slab-reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    # User-supplied CLI paths are relative to the invocation directory. Paths
    # inside saved records remain relative to the topic root where documented.
    for name in ("acceptance", "plan", "manifest", "slab_reference", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError("Preserve the previous validation receipt.")
    review=Review()
    error=None
    try:
        run(review,args.acceptance,args.plan,args.manifest,args.slab_reference)
    except Exception as exception:
        error=f"{type(exception).__name__}: {exception}"
    approved=error is None and approval(review.checks,review.gates)
    record=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        status="complete" if error is None else "validation_incomplete",
        error=error,approved_for_long_campaign=approved,device_continuum_convergence_verified=False,
        scope="Measurement and primitive-reduction prerequisite admission only; existing fin continuum failures remain unresolved.",
        phase_transport="Frozen continuum physical-face convention; no fitted or numerical-wave-number correction.",
        input_sha256=review.inputs,checks=review.checks,numerical_gates=review.gates,
        check_summary=dict(total=len(review.checks),passed=sum(r["passed"] for r in review.checks)),
        gate_summary=dict(total=len(review.gates),passed=sum(r["passed"] for r in review.gates),
                          failed=sum(not r["passed"] for r in review.gates)),
        diagnostics=review.diagnostics,
        historical_negative_controls="Unshifted r60 native corner discrepancy and coarse calibration misses are preserved; they are not approval gates for the declared matched families.",
        limitations=["No fin continuum convergence is implied by prerequisite approval.",
            "The native comparison samples finite owned planes and is serial; field equivalence is measured separately.",
            "Long-campaign admission remains false if any required artifact is missing, any identity fails, or any numerical gate fails."])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(record,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps(dict(path=str(args.output),approved_for_long_campaign=approved,
                         error=error,checks=record["check_summary"],gates=record["gate_summary"])))
    if not approved:raise SystemExit(1)


if __name__=="__main__":
    main()

