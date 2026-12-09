"""Finite, restartable NB08 Part A reference and angular-conversion campaign.

Run on an explicitly pinned CPU with one BLAS thread. The manifest is saved
before the cases; every completed case has its full fields, source vector,
mesh/DtN configuration, source hashes, and independently named power budget.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import hankel1, jv

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
from fem import FEMResult, Region, build_solver, solve_fem
from layers import make_bilayer_stack, solve_layered_mode
from materials import constituents, provenance

K0 = 2*np.pi
OUT = TOPIC / "results" / "nb08_fem_part_a"


def source_matrix():
    orders = np.arange(-40, 41)
    source = np.zeros((len(orders), 4), complex)
    source[orders == 3, 0] = 1
    for col, theta in enumerate((.13, .25, .45), 1):
        source[:, col] = 2*jv(abs(orders), K0*.45)*np.cos(orders*theta)
    return orders, source


def radial_reference(edges, eps, orders, source):
    trace = np.zeros_like(source)
    source_power, output_power, absorbed = (np.zeros(source.shape[1]) for _ in range(3))
    for row, m in enumerate(orders):
        mode = solve_layered_mode(int(m), K0, edges, eps, rtol=2e-12, atol=2e-14)
        c, _ = mode.source_coefficients(source[row])
        trace[row] = mode.profile(1.6)[0]*c
        for j, amplitude in enumerate(c):
            if amplitude != 0:
                budget = mode.power_balance(amplitude, quadrature_order=64)
                source_power[j] += budget["input_power"]
                output_power[j] += budget["output_power"]
                absorbed[j] += budget["absorbed_power"]
    return trace, source_power, output_power, absorbed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("baseline", "corrugation", "all"), default="all")
    args = parser.parse_args()
    binary, build = build_solver()
    OUT.mkdir(parents=True, exist_ok=True)
    orders, source = source_matrix()
    edges, eps = make_bilayer_stack(.6, 1.4, 2, *constituents())
    source_hashes = {str(path.relative_to(TOPIC)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in (TOPIC/"fem.py", TOPIC/"cpp"/"annular_fem.cpp", Path(__file__),
                                  TOPIC/"materials.py", TOPIC/"layers.py")}
    cases = []
    if args.stage in ("baseline", "all"):
        for nr, nt in ((8, 48), (16, 64), (24, 96), (32, 128)):
            cases.append({"name": f"circular_r{nr}_a{nt}", "nr": nr, "nt": nt,
                          "N": 0, "delta": 0.0})
    if args.stage in ("corrugation", "all"):
        for n in (2, 4):
            for delta in (-.02, -.01, -.005, .005, .01, .02):
                cases.append({"name": f"N{n}_delta{delta:+.3f}_r24_a96", "nr": 24,
                              "nt": 96, "N": n, "delta": delta})
        for n, delta in ((2, -.005), (2, .005), (2, .02), (4, -.005), (4, .005), (4, .02)):
            cases.append({"name": f"N{n}_delta{delta:+.3f}_r32_a128", "nr": 32,
                          "nt": 128, "N": n, "delta": delta})
    manifest = {"schema": "nb08-fem-part-a-v1", "stage": args.stage,
                "geometry": {"a": .6, "b": 1.4, "rho": .45, "inner_DtN": .5,
                             "outer_DtN": 1.6, "interfaces": edges.tolist(),
                             "corrugation": "all interfaces R_j + delta cos(N phi)"},
                "materials": provenance(), "source_orders": orders.tolist(),
                "source_columns": ["unit incident m=3", "pair half-angle .13",
                                   "pair half-angle .25", "pair half-angle .45"],
                "source_hashes": source_hashes, "build": build, "cases": cases,
                "targets": {"primary_complex_and_power": .001,
                            "algebraic_residual": 1e-9, "discrete_power_budget": 1e-8},
                "resource": {"processes": 1, "library_threads": 1,
                             "per_case_timeout_seconds": 180, "case_count": len(cases)}}
    (OUT/f"manifest_{args.stage}.json").write_text(json.dumps(manifest, indent=2)+"\n")
    reference = radial_reference(edges, eps, orders, source) if args.stage in ("baseline", "all") else None
    if reference is not None:
        np.savez_compressed(OUT/"radial_reference.npz", orders=orders, source_coefficients=source,
                            outer_coefficients=reference[0], input_power=reference[1],
                            output_power=reference[2], absorbed_power=reference[3])
    summaries = []
    for case in cases:
        path = OUT/(case["name"]+".npz")
        receipt = OUT/(case["name"]+".json")
        if path.exists() and receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved.get("source_hashes") == source_hashes:
                summaries.append(saved)
                print("REUSE", case["name"], flush=True)
                continue
            raise RuntimeError(f"Existing case has different source hashes: {case['name']}; preserve and use a new campaign directory")
        start = time.perf_counter()
        result = solve_fem(edges, [Region(e, elements=case["nr"]) for e in eps],
                           orders, source, inner_radius=.5, outer_radius=1.6,
                           angular_elements=case["nt"], order=2,
                           buffer_elements=(case["nr"]//2, case["nr"]),
                           interface_amplitudes=np.full(len(edges), case["delta"]),
                           corrugation_order=case["N"], quadrature=12, binary=binary)
        result.save(path)
        record = {**case, "source_hashes": source_hashes, "elapsed_seconds": time.perf_counter()-start,
                  "nodes": result.data["nodes"], "assembly_seconds": result.data["assembly_seconds"],
                  "solve_seconds": result.data["solve_seconds"],
                  "relative_residual": result.relative_residual.tolist(),
                  "relative_power_residual": result.relative_power_residual.tolist(),
                  "input_power": result.input_power.tolist(), "output_power": result.output_power.tolist(),
                  "absorbed_power": result.absorbed_power.tolist(), "file": path.name}
        if case["N"]:
            forbidden = (result.orders-3) % case["N"] != 0
            record["forbidden_to_max_field_ratio"] = float(np.max(abs(result.outer_coefficients[forbidden, 0]))/
                                                           np.max(abs(result.outer_coefficients[:, 0])))
        else:
            computed = result.outer_coefficients[orders+result.config["dtn_cutoff"]]
            record["complex_outer_coefficient_error"] = (np.max(abs(computed-reference[0]), axis=0)/
                                                         np.max(abs(reference[0]), axis=0)).tolist()
            record["input_power_error"] = (abs(result.input_power-reference[1])/reference[1]).tolist()
            record["output_power_error"] = (abs(result.output_power-reference[2])/reference[2]).tolist()
            record["absorption_error"] = (abs(result.absorbed_power-reference[3])/reference[3]).tolist()
        record["algebraic_and_discrete_budget_pass"] = bool(np.max(result.relative_residual)<1e-9
                                                           and np.max(result.relative_power_residual)<1e-8)
        receipt.write_text(json.dumps(record, indent=2)+"\n")
        summaries.append(record)
        (OUT/f"summary_{args.stage}.json").write_text(json.dumps({"manifest": manifest,
                                                                "completed": summaries}, indent=2)+"\n")
        print(case["name"], "nodes", record["nodes"], "seconds", round(record["elapsed_seconds"], 2),
              "reference", record.get("complex_outer_coefficient_error"), flush=True)
        if not record["algebraic_and_discrete_budget_pass"]:
            raise RuntimeError("Algebraic/budget gate failed; dependent campaign stopped")


if __name__ == "__main__":
    main()
