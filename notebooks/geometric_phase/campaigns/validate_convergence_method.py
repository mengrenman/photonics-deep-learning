"""Validate the phase method without approving changed production settings.

This combines the historical device prerequisites with the new independent
vacuum calibration. The production driver has a separate exact-settings
preflight; this receipt deliberately cannot release its long campaign.
"""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIBRATED = ROOT/"campaigns/validate_convergence_calibrated.py"


def main():
    spec = importlib.util.spec_from_file_location("phase_method_validation", CALIBRATED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    review, error = None, None
    try:
        review, _ = module.reevaluate(ROOT/"campaigns/convergence_acceptance.json",
            ROOT/"campaigns/convergence_prerequisites_plan.json",
            ROOT/"results/convergence_prerequisites_v1/manifest.json",
            ROOT/"results/convergence_slab_reference/receipt.json")
        prior = review.read("results/convergence_prerequisites_v1/validation_numeric.json")
        review.same("unchanged historical validator source", review.digest(module.ORIGINAL_PATH), prior["source_sha256"])
        review.same("historical raw identities passed", all(row["passed"] for row in prior["checks"]), True)
        for path, value in prior["input_sha256"].items():
            review.same("unchanged historical input "+path, review.digest(path), value)
        review.same("same historical gates and targets", [(g["name"], g["target"]) for g in review.gates],
                    [(g["name"], g["target"]) for g in prior["numerical_gates"]])
        review.diagnostics["continuum_failures_retained"] = [g for g in prior["numerical_gates"] if not g["passed"]]
        review.digest(module.HELPER_PATH)
        review.digest(CALIBRATED)
        module.validate_vacuum(review, ROOT/"campaigns/convergence_vacuum_plan_v2.json",
            ROOT/"results/convergence_vacuum_v2/manifest.json", ROOT/"campaigns/convergence_vacuum_acceptance_v2.json")
    except Exception as exception:
        error = f"{type(exception).__name__}: {exception}"
    if review is None:
        review = module.original.Review()
    passed = error is None and module.original.approval(review.checks, review.gates)
    record = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        status="complete" if error is None else "incomplete_preserved", error=error,
        method_prerequisites_passed=passed, approved_for_long_campaign=False,
        device_continuum_convergence_verified=False, input_sha256=review.inputs,
        checks=review.checks, numerical_gates=review.gates, diagnostics=review.diagnostics,
        check_summary=dict(total=len(review.checks), passed=sum(g["passed"] for g in review.checks)),
        gate_summary=dict(total=len(review.gates), passed=sum(g["passed"] for g in review.gates)),
        scope="Analytically derived exterior phase method and historical device prerequisites only.",
        production_admission="Blocked until the separate production-driver/settings preflight passes; this method receipt cannot authorize a long campaign.")
    output = ROOT/"results/convergence_prerequisites_v2/validation_method_v2.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(path=str(output), method_passed=passed, error=error,
        checks=record["check_summary"], gates=record["gate_summary"])))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
