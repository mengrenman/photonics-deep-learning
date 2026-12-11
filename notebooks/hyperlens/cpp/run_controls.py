"""Independent numerical refinements for the frozen physical FEM comparison."""

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import jv

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from fem import FEMResult, Region, build_solver, solve_fem
from layers import make_bilayer_stack
from materials import constituents

OUT = TOPIC/"results"/"nb08_fem_part_a"


def main():
    binary, build = build_solver()
    hashes = {str(p.relative_to(TOPIC)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (TOPIC/"fem.py", TOPIC/"cpp"/"annular_fem.cpp", Path(__file__), TOPIC/"materials.py")}
    edges, eps = make_bilayer_stack(.6, 1.4, 2, *constituents())
    cases = [
        dict(name="N4_delta+0.010_r32_a128", N=4, delta=.01, role="rotation_reference"),
        dict(name="rotation_N4_delta+0.010_alpha0.173", N=4, delta=.01, angle=.173, role="joint_rotation"),
        dict(name="quadrature20_N2_delta+0.020", N=2, delta=.02, quadrature=20, role="quadrature"),
        dict(name="dtn512_N2_delta+0.020", N=2, delta=.02, quadrature=20, cutoff=512, role="DtN_cutoff"),
        dict(name="buffers_N2_delta+0.020", N=2, delta=.02, inner=.52, outer=1.8, role="vacuum_circles"),
        dict(name="source48_N2_delta+0.020", N=2, delta=.02, source_cutoff=48, role="source_cutoff"),
    ]
    manifest = dict(schema="nb08-fem-controls-v1", cases=cases, source_hashes=hashes,
                    mesh=dict(radial_elements_per_layer=32, angular_elements=128, order=2),
                    target=1e-3, algebraic_target=1e-9, discrete_budget_target=1e-8,
                    resources=dict(processes=1, library_threads=1, timeout_per_case_seconds=180))
    (OUT/"manifest_controls.json").write_text(json.dumps(manifest, indent=2)+"\n")
    baseline = FEMResult.load(OUT/"N2_delta+0.020_r32_a128.npz")
    phi = np.linspace(.019, 2*np.pi+.019, 513, endpoint=False)
    rows = []
    for case in cases:
        filename = OUT/(case["name"]+".npz")
        receipt = OUT/(case["name"]+".json")
        if filename.exists():
            raise RuntimeError(f"Existing control must be preserved; inspect it before rerun: {filename}")
        mmax = case.get("source_cutoff", 40)
        orders = np.arange(-mmax, mmax+1)
        source = np.zeros((len(orders), 4), complex)
        source[orders == 3, 0] = 1
        for col, theta in enumerate((.13, .25, .45), 1):
            source[:, col] = 2*jv(abs(orders), 2*np.pi*.45)*np.cos(orders*theta)
        alpha = case.get("angle", 0.)
        source *= np.exp(-1j*orders*alpha)[:, None]
        start = time.perf_counter()
        result = solve_fem(edges, [Region(e, elements=32) for e in eps], orders, source,
                           inner_radius=case.get("inner", .5), outer_radius=case.get("outer", 1.6),
                           angular_elements=128, buffer_elements=(16, 64 if case.get("outer") else 32),
                           interface_amplitudes=np.full(len(edges), case["delta"]),
                           corrugation_order=case["N"], corrugation_angle=alpha,
                           quadrature=case.get("quadrature", 12), dtn_cutoff=case.get("cutoff"),
                           binary=binary)
        result.save(filename)
        reference = baseline
        if case["role"] == "joint_rotation":
            reference = FEMResult.load(OUT/"N4_delta+0.010_r32_a128.npz")
        elif case["role"] == "DtN_cutoff":
            reference = FEMResult.load(OUT/"quadrature20_N2_delta+0.020.npz")
        row = dict(**case, source_hashes=hashes, seconds=time.perf_counter()-start,
                   relative_residual=result.relative_residual.tolist(),
                   relative_power_residual=result.relative_power_residual.tolist(),
                   input_power=result.input_power.tolist(), output_power=result.output_power.tolist(),
                   absorbed_power=result.absorbed_power.tolist(), nodes=result.data["nodes"])
        if case["role"] != "rotation_reference":
            errors = []
            for col in range(4):
                actual = result.fields(1.9, phi, rhs=col)
                exact = reference.fields(1.9, phi-alpha, rhs=col)
                errors.append([float(np.max(abs(a-b))/max(np.max(abs(b)),1e-300))
                               for a,b in zip(actual,exact)])
            row["component_normalized_field_difference"] = errors
            row["relative_power_difference"] = {
                key: (abs(getattr(result,key)-getattr(reference,key))/np.maximum(abs(getattr(reference,key)),1e-300)).tolist()
                for key in ("input_power", "output_power", "absorbed_power")}
            row["passed"] = bool(np.max(errors) < 1e-3 and
                                 max(max(v) for v in row["relative_power_difference"].values()) < 1e-3 and
                                 np.max(result.relative_residual)<1e-9 and
                                 np.max(result.relative_power_residual)<1e-8)
        receipt.write_text(json.dumps(row, indent=2)+"\n")
        rows.append(row)
        (OUT/"summary_controls.json").write_text(json.dumps(dict(manifest=manifest,completed=rows), indent=2)+"\n")
        print(case["name"], "seconds", round(row["seconds"],2), "passed", row.get("passed"),
              "field", max(np.ravel(row.get("component_normalized_field_difference", [0]))), flush=True)
        if row.get("passed") is False:
            raise RuntimeError("Independent numerical control did not meet its declared gate")


if __name__ == "__main__":
    main()
