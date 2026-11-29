"""Bind the limited reuse of native material evidence across driver versions.

This performs no initialization or field stepping. A finer case remains
admissible only if its actual production geometry, layout, and native metadata
match the corresponding saved case and its four native fin comparisons pass.
"""
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]


def cached_compare(module, supercell, primitive, folder):
    """Cache each decompressed array; leave the frozen comparator unchanged."""
    original_load = np.load
    @contextmanager
    def eager_archive(*arguments, **keywords):
        with original_load(*arguments, **keywords) as archive:
            yield {key: archive[key] for key in archive.files}
    np.load = eager_archive
    try:
        return module.compare(supercell, primitive, folder)
    finally:
        np.load = original_load


def main():
    inputs, checks = {}, []
    def digest(path):
        path = Path(path)
        path = path if path.is_absolute() else BASE/path
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs[str(path.relative_to(BASE)) if path.is_relative_to(BASE) else str(path)] = value
        return value
    def read(path):
        digest(path)
        return json.loads((BASE/path).read_text())
    def check(name, condition):
        checks.append(dict(name=name, passed=bool(condition)))
    paths = [BASE/"campaigns/snapshots/convergence_v1/fdtd_convergence.py",
             BASE/"campaigns/snapshots/convergence_v2/fdtd_convergence_v2.py"]
    functions, trees = [], []
    for path in paths:
        digest(path)
        tree = ast.parse(path.read_text())
        trees.append(tree)
        functions.append({node.name: ast.dump(node) for node in tree.body
                          if isinstance(node, ast.FunctionDef)})
    equivalent = {}
    for name in ("device", "layout", "native_grid_metadata", "initialize_material"):
        equivalent[name] = functions[0][name] == functions[1][name]
        check("unchanged native construction "+name, equivalent[name])
    class MaskBoundaryArgument(ast.NodeTransformer):
        def visit_keyword(self, node):
            if node.arg == "boundary_layers":
                node.value = ast.Constant(value="explicit_pml_factory_change")
            return self.generic_visit(node)
    simulation_asts = [ast.dump(MaskBoundaryArgument().visit(next(node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_make_simulation"))) for tree in trees]
    check("simulation constructor differs only in boundary_layers argument", simulation_asts[0] == simulation_asts[1])
    inventories = []
    for folder, sampler, expected_count in (
        ("convergence_registration_preflight_v2", "convergence_native_preflight_v2.py", 8),
        ("convergence_registration_extension", "convergence_native_extension.py", 28)):
        receipt_path = Path("results")/folder/"receipt.json"
        receipt = read(receipt_path)
        check(folder+" complete", receipt["status"] == "complete")
        check(folder+" all native pairs", receipt["all_native_pairs_passed"])
        check(folder+" case count", len(receipt["cases"]) == expected_count)
        check(folder+" sampler source", digest("campaigns/"+sampler) == receipt["source_sha256"])
        driver = paths[0 if folder.endswith("extension") else 1]
        check(folder+" executed driver", digest(driver) == receipt["driver_sha256"])
        module_spec = importlib.util.spec_from_file_location("_native_reuse_"+folder, BASE/"campaigns"/sampler)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        check(folder+" declared native inventory", set(receipt["cases"]) == {
            f"r{r}_{sign}_{kind}" for r in module.RESOLUTIONS for sign in module.SIGNS
            for kind in ("super", "primitive")})
        comparisons = []
        for tag, row in receipt["cases"].items():
            check(folder+"/"+tag+" individual record", read(Path("results")/folder/(tag+".json")) == row)
            check(folder+"/"+tag+" raw artifact", digest(Path("results")/folder/row["artifact"]["path"]) == row["artifact"]["sha256"])
            check(folder+"/"+tag+" zero steps", row["native_grid"]["time_steps"] == 0 and row["native_grid"]["simulation_time"] == 0.)
            check(folder+"/"+tag+" fixed padding and PML thickness", row["settings"]["pml"] == 2.
                  and row["settings"]["padding"] == .6 and row["layout"]["layout_gap"] == 1.)
            check(folder+"/"+tag+" source", row["source_sha256"] == receipt["source_sha256"])
            for source, value in row["dependency_sha256"].items():
                check(folder+"/"+tag+" dependency "+source, digest(source) == value)
            if tag.endswith("_primitive"):
                comparisons.extend(cached_compare(module, receipt["cases"][tag.replace("_primitive", "_super")], row, BASE/"results"/folder))
        check(folder+" independently reread comparisons", comparisons == receipt["comparisons"])
        check(folder+" all four fin pairs", len(comparisons) == expected_count*2 and all(row["passed"] for row in comparisons))
        inventories.append(dict(path=str(receipt_path), sha256=digest(receipt_path), case_count=expected_count,
            compared_fin_pairs=len(comparisons), maximum_material_difference=max(row["maximum_material_difference"] for row in comparisons)))
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), input_sha256=inputs,
        checks=checks, all_checks_passed=all(row["passed"] for row in checks),
        approved_for_native_reuse=all(row["passed"] for row in checks),
        unchanged_function_asts=equivalent, native_receipts=inventories,
        permitted_settings_differences=dict(frequency_width=[.2, .05], pml_reflection=[1e-15, 1e-30]),
        source_inspection="The v2 simulation constructor replaces the PML constructor with an explicit shared strength factory. Device geometry, fixed layout, native metadata, and native sampling function ASTs are identical. No source pulse is evolved during zero-step sampling.",
        analysis_implementation="Raw NPZ arrays are decompressed once per comparison and cached in memory before the unchanged comparator runs; numerical values and matching logic are unchanged.",
        upstream_pml_inspection=dict(url="https://github.com/NanoComp/meep/blob/master/src/structure.cpp",
            function="structure_chunk::use_pml",
            finding="PML strength changes the separate sig/kap/siginv arrays; sampled native chi1inv material entries are separate. This is upstream source inspection, not rebuilt-binary verification."),
        production_requirements=["Bind the exact native extension receipt hash and selected case tag.",
            "Require all four declared supercell/primitive fin comparisons for the selected resolution and translation family to pass.",
            "Require actual production device, fixed layout, and each input's native grid metadata to match the selected sample.",
            "All native settings other than the two listed source/PML strength settings must match; inspect any new difference before admission."],
        limitations=["Finer samples executed frozen v1 with PML thickness2; they did not execute v2.",
            "Fine v1 settings omit pml_reflection; 1e-15 is its inspected Meep constructor default, not a value saved as an explicit v1 option.",
            "The separate coarse v2 receipt used exact production PML2/R30/bandwidth.05 settings and both translation signs.",
            "Only finite owned native planes and material entries are checked; no scattering, full-volume, or MPI equivalence is inferred.",
            "This receipt is conditional native-evidence reuse, not approval of a long campaign or continuum convergence."],
        approved_for_long_campaign=False)
    output = BASE/"results/convergence_registration_extension/native_reuse_review.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(path=str(output), checks=len(checks), passed=result["all_checks_passed"])))
    if not result["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
