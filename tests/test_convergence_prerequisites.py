"""Admission safeguards and independent numerical identities, without Meep."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1]/"notebooks/geometric_phase/campaigns/validate_convergence_prerequisites.py"
SPEC = importlib.util.spec_from_file_location("convergence_prerequisite_review", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_no_approval_without_both_integrity_and_numerical_evidence():
    assert not MODULE.approval([], [])
    assert not MODULE.approval([{"passed": True}], [])
    assert not MODULE.approval([], [{"passed": True}])
    assert MODULE.approval([{"passed": True}], [{"passed": True}])


@pytest.mark.parametrize("failed_side", ("checks", "gates"))
def test_one_failed_requirement_blocks_admission(failed_side):
    evidence = dict(checks=[{"passed": True}], gates=[{"passed": True}])
    evidence[failed_side].append({"passed": False})
    assert not MODULE.approval(**evidence)


@pytest.mark.parametrize("value", (None, float("nan"), float("inf"), .00021))
def test_undefined_nonfinite_or_excessive_control_never_passes(value):
    review = MODULE.Review()
    review.gate("measurement", value, .0002, "control")
    assert not review.gates[0]["passed"]


def test_weak_channel_phase_is_excluded_but_absolute_amplitude_is_not():
    circular = MODULE.CIRCULAR
    # One strong circular channel is identical; a weak channel rotates by pi.
    left_h = np.diag([1., .01]).astype(complex)[None]
    right_h = np.diag([1., -.01]).astype(complex)[None]
    left = circular @ left_h @ circular.conj().T
    right = circular @ right_h @ circular.conj().T
    phase, count = MODULE.phase_difference([left], [right], .001)
    assert count == 1
    assert phase == pytest.approx(0., abs=1e-14)
    assert MODULE.difference([left], [right]) == pytest.approx(.01)


def test_phase_wrap_uses_short_difference():
    a = np.eye(2, dtype=complex)*np.exp(1j*(np.pi-.002))
    b = np.eye(2, dtype=complex)*np.exp(-1j*(np.pi-.002))
    phase, count = MODULE.phase_difference([a], [b], .001)
    assert count == 2
    assert phase == pytest.approx(.004)


def test_fresnel_vacuum_and_lossless_high_index_slab():
    r, t = MODULE.fresnel(1., .43, 1.)
    np.testing.assert_allclose(r, 0., atol=1e-15)
    np.testing.assert_allclose(t, np.exp(2j*np.pi*.43)*np.eye(2), atol=1e-15)
    r, t = MODULE.fresnel(6.25, .43, 1.)
    np.testing.assert_allclose(r.conj().T@r+t.conj().T@t, np.eye(2), atol=1e-14)
    assert r[0, 0] == -r[1, 1]


def test_identity_failure_is_fatal_and_preserved():
    review = MODULE.Review()
    with pytest.raises(ValueError, match="Artifact/identity"):
        review.check("raw field hash", 1, 0)
    assert review.checks == [dict(name="raw field hash", value=1., target=0, passed=False)]


def test_cli_relative_paths_resolve_from_invocation_directory(tmp_path):
    import json
    import subprocess
    import sys
    (tmp_path/"acceptance.json").write_text("{}")
    (tmp_path/"plan.json").write_text("{}")
    process = subprocess.run([sys.executable, "-B", str(PATH),
        "--acceptance=acceptance.json", "--plan=plan.json", "--manifest=missing.json",
        "--slab-reference=slab.json", "--output=review.json"], cwd=tmp_path,
        capture_output=True, text=True, check=False)
    assert process.returncode == 1
    record = json.loads((tmp_path/"review.json").read_text())
    assert str(tmp_path/"missing.json") in record["error"]
    assert not record["approved_for_long_campaign"]

