"""Scientific and partial-evidence boundaries for the production reader."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


TOPIC = Path(__file__).resolve().parents[1]/"notebooks/geometric_phase"
spec = importlib.util.spec_from_file_location("campaign_analysis", TOPIC/"campaigns/analyze_convergence_campaign.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
identity_yee = SimpleNamespace(correct_face_amplitudes=lambda r, t, *args: (r.copy(), t.copy()))


def orders():
    k0 = 2*np.pi
    return [dict(mx=m, my=0, kx=2*np.pi*m/2.2, ky=0., kz=np.sqrt(k0*k0-(2*np.pi*m/2.2)**2), k0=k0)
            for m in range(-2, 3)]


def state(r=None, t=None, *, translation=(0., 0.), finalized=True):
    r = np.zeros((5, 2, 2), complex) if r is None else np.asarray(r, complex)
    if t is None:
        t = np.zeros_like(r)
        t[2] = np.eye(2)
    return dict(finalized=finalized, available_windows=[160.],
        measurement_review=dict(approved_for_continued_campaign=True) if finalized else None,
        analysis=dict(selected_window=160., selected_gap=.8, resolution=80,
                      physical_translation=list(translation), desired_order_sign=1),
        record=dict(orders=orders(), settings=dict(resolution=80), checkpoints=[dict(after_sources=160.,
            time_records=[dict(dt=.5/80), dict(dt=.5/80)],
            planes=[dict(gap=.8, reflection=analysis.encode(r), transmission=analysis.encode(t))])]))


def test_zero_translation_preserves_every_amplitude():
    rng = np.random.default_rng(7)
    r = rng.normal(size=(5, 2, 2))+1j*rng.normal(size=(5, 2, 2))
    t = rng.normal(size=(5, 2, 2))+1j*rng.normal(size=(5, 2, 2))
    actual = analysis.selected_scattering(state(r, t), identity_yee)
    np.testing.assert_array_equal(actual[0], r)
    np.testing.assert_array_equal(actual[1], t)


def test_known_translation_is_removed_on_both_ports_with_positive_sign():
    rng = np.random.default_rng(8)
    original = [rng.normal(size=(5, 2, 2))+1j*rng.normal(size=(5, 2, 2)) for _ in range(2)]
    shift = (.037, -.022)
    phase = np.exp(-1j*np.array([order["kx"]*shift[0]+order["ky"]*shift[1] for order in orders()]))
    translated = [matrix*phase[:, None, None] for matrix in original]
    actual = analysis.selected_scattering(state(*translated, translation=shift), identity_yee)
    for left, right in zip(actual, original):
        np.testing.assert_allclose(left, right, atol=1e-15)


def test_opposite_input_orders_and_local_helicity_power_are_distinct():
    c = analysis.CIRCULAR
    r, t = np.zeros((5, 2, 2), complex), np.zeros((5, 2, 2), complex)
    t[3] = np.sqrt(.2)*np.outer(c[:, 1], c[:, 0].conj())
    t[1] = np.sqrt(.3)*np.outer(c[:, 0], c[:, 1].conj())
    # A scalar laboratory reflection uses diag(1,-1) in the outgoing frame.
    r[2] = np.sqrt(.4)*np.diag([1., -1.])
    rows = analysis.power_observables((r, t), orders(), 1)
    for row, target in zip(rows, (.2, .3)):
        assert row["desired_order_power"] == pytest.approx(target)
        assert row["desired_opposite_helicity_power"] == pytest.approx(target)
        assert row["reflected_power"] == pytest.approx(.4)
        reflected = np.array(row["reflected_helicity_powers"])
        j = 0 if row["sigma"] == 1 else 1
        assert reflected[2, 1-j] == pytest.approx(.4)
        assert reflected[2, j] < 1e-30


def test_forbidden_power_uses_coherent_operator_norm_not_largest_column_power():
    r, t = np.zeros((5, 2, 2), complex), np.zeros((5, 2, 2), complex)
    t[3, 0] = [.1, .1]
    assert analysis.forbidden_power((r, t), orders()) == pytest.approx(.02)


def test_phase_without_qualified_channels_is_undefined():
    a, b = [np.zeros((5, 2, 2), complex) for _ in range(2)], [np.zeros((5, 2, 2), complex) for _ in range(2)]
    b[1][0, 0, 0] = .009j
    assert analysis.phase_difference(a, b, .001) == (None, 0)


def test_weak_channel_amplitude_failure_survives_phase_pass(tmp_path):
    a, b = state(), state()
    raw = analysis.decode(b["record"]["checkpoints"][0]["planes"][0]["transmission"])
    raw[0, 0, 0] = .009j
    b["record"]["checkpoints"][0]["planes"][0]["transmission"] = analysis.encode(raw)
    comparison = dict(id="weak", kind="grid", left="a", right="b", required_for_final_accuracy=True)
    result = analysis.comparison_rows(comparison, dict(a=a, b=b), identity_yee, analysis.TARGETS, analysis.Inputs(tmp_path))
    assert result["gates"][0]["value"] == pytest.approx(.009)
    assert result["gates"][0]["status"] == "failed"
    assert result["gates"][1]["status"] == "passed"
    assert result["qualified_phase_channels"] > 0


def test_missing_selected_window_is_unfinished_not_zero(tmp_path):
    a, b = state(), state()
    b["available_windows"] = [80.]
    result = analysis.comparison_rows(dict(id="missing", kind="grid", left="a", right="b", required_for_final_accuracy=True),
        dict(a=a, b=b), identity_yee, analysis.TARGETS, analysis.Inputs(tmp_path))
    assert all(row["status"] == "unfinished" and row["value"] is None and row["passed"] is None for row in result["gates"])


def test_complete_checkpoint_is_provisional_until_finalized(tmp_path):
    result = analysis.comparison_rows(dict(id="partial", kind="grid", left="a", right="b", required_for_final_accuracy=False),
        dict(a=state(), b=state(finalized=False)), identity_yee, analysis.TARGETS, analysis.Inputs(tmp_path))
    assert all(row["status"] == "provisional" for row in result["gates"])


def test_corrupt_bound_bytes_are_not_downgraded_to_unfinished(tmp_path):
    path = tmp_path/"record.json"
    path.write_text('{"value": 1}')
    digest = analysis.sha256(path)
    path.write_text('{"value": 2}')
    with pytest.raises(analysis.IntegrityError, match="Changed artifact"):
        analysis.Inputs(tmp_path).read(path, digest)


def test_running_manifest_snapshot_preserves_original_exact_bytes(tmp_path):
    path = tmp_path/"manifest.json"
    original = '{\n  "status": "running", "label": "λ"\n}\n'
    path.write_text(original, encoding="utf-8")
    inputs = analysis.Inputs(tmp_path)
    assert inputs.read(path, snapshot=True)["status"] == "running"
    path.write_text('{"status": "complete"}\n')
    snapshot = inputs.snapshots["manifest.json"]
    assert snapshot["json_text"] == original
    assert analysis.hashlib.sha256(snapshot["json_text"].encode("utf-8")).hexdigest() == snapshot["sha256"]
    assert inputs.hashes["manifest.json"] != analysis.sha256(path)


def test_unparseable_json_does_not_become_a_bound_numerical_input(tmp_path):
    path = tmp_path/"partial.json"
    path.write_text('{"incomplete":')
    inputs = analysis.Inputs(tmp_path)
    with pytest.raises(json.JSONDecodeError):
        inputs.read(path, snapshot=True)
    assert inputs.hashes == {}
    assert inputs.snapshots == {}


def test_in_progress_final_json_is_visible_as_partial(tmp_path):
    (tmp_path/"a.json").write_text('{"device":')
    job = dict(tag="a", arguments=dict(windows=[80., 160.]), analysis={})
    result = analysis.read_job(job, {}, dict(completed=[]), tmp_path, analysis.Inputs(tmp_path), None)
    assert result["state"] == "partial"
    assert result["available_windows"] == []
    assert result["pending_files"]


def test_incomplete_registered_output_is_an_integrity_error(tmp_path):
    path = tmp_path/"a.json"
    path.write_text('{"device":')
    job = dict(tag="a", arguments=dict(windows=[80., 160.]), analysis={})
    manifest = dict(completed=[dict(tag="a", returncode=0, output_sha256=analysis.sha256(path))])
    with pytest.raises(analysis.IntegrityError, match="completed final record"):
        analysis.read_job(job, {}, manifest, tmp_path, analysis.Inputs(tmp_path), None)


def test_prelaunch_resource_stop_without_child_exit_code_is_reportable(tmp_path):
    job = dict(tag="a", arguments=dict(windows=[80., 160.]), analysis={})
    manifest = dict(completed=[dict(tag="a", error="Insufficient measured headroom")])
    result = analysis.read_job(job, {}, manifest, tmp_path, analysis.Inputs(tmp_path), None)
    assert result["state"] == "failed_attempt"
    assert result["available_windows"] == []
    assert result["process_returncode"] is None


def test_failed_attempt_truncated_final_retains_earlier_complete_checkpoints(tmp_path, monkeypatch):
    (tmp_path/"a.json").write_text('{"device":')
    directory = tmp_path/"a.parts"
    directory.mkdir()
    for kind, column in (("reference", None), ("input", 0), ("input", 1)):
        part = dict(kind=kind, input=column, after_sources=80., device={}, settings={}, monitor_gaps=[], layout={}, orders=[])
        (directory/f"{kind}{column}.json").write_text(json.dumps(part))
    monkeypatch.setattr(analysis, "verify_partial", lambda *args: None)
    monkeypatch.setattr(analysis, "assemble_window", lambda parts, window, diffraction: dict(after_sources=window, planes=[]))
    job = dict(tag="a", arguments=dict(windows=[80., 160.]), analysis={})
    manifest = dict(completed=[dict(tag="a", returncode=-15, error="Interrupted while writing final JSON")])
    result = analysis.read_job(job, {}, manifest, tmp_path, analysis.Inputs(tmp_path), None)
    assert result["state"] == "failed_attempt"
    assert result["available_windows"] == [80.]
    assert result["partial_count"] == 3
    assert result["finalized"] is False


def test_failed_attempt_bound_truncated_final_still_raises_integrity_error(tmp_path):
    path = tmp_path/"a.json"
    path.write_text('{"device":')
    job = dict(tag="a", arguments=dict(windows=[80., 160.]), analysis={})
    manifest = dict(completed=[dict(tag="a", returncode=-15, output_sha256=analysis.sha256(path))])
    with pytest.raises(analysis.IntegrityError, match="completed final record"):
        analysis.read_job(job, {}, manifest, tmp_path, analysis.Inputs(tmp_path), None)


def test_saved_vacuum_incremental_columns_reconstruct_original_full_matrices():
    path = TOPIC/"results/convergence_prerequisites_v1/vacuum_r40.json"
    record = json.loads(path.read_text())
    helper = importlib.util.spec_from_file_location("analysis_frozen_diffraction", TOPIC/"campaigns/snapshots/diffraction_v3/diffraction.py")
    diffraction = importlib.util.module_from_spec(helper)
    helper.loader.exec_module(diffraction)
    parts = {}
    for link in record["checkpoint_artifacts"]:
        part = json.loads((path.parent/record["partial_directory"]/link["path"]).read_text())
        parts[(part["kind"], part["input"], part["after_sources"])] = part
    rebuilt = analysis.assemble_window(parts, 40., diffraction)
    for actual, original in zip(rebuilt["planes"], record["checkpoints"][0]["planes"]):
        for key in ("reflection", "transmission", "device_net_flux", "reference_flux",
                    "max_flux_amplitude_difference", "lossless_matrix_defect"):
            np.testing.assert_allclose(actual[key], original[key], rtol=0, atol=3e-12)


def test_assembly_rejects_mismatched_actual_time_step():
    reference = dict(device={}, settings={}, monitor_gaps=[], layout={}, orders=[], dt=.01,
                     time_steps=100, final_time=1.)
    parts = {("reference", None, 80.): reference,
             ("input", 0, 80.): deepcopy(reference), ("input", 1, 80.): deepcopy(reference)}
    parts[("input", 1, 80.)]["dt"] = .02
    with pytest.raises(analysis.IntegrityError, match="dt"):
        analysis.assemble_window(parts, 80., None)


def test_per_job_expected_geometry_must_match_shared_map():
    base = dict(name="forward", blocks=[dict(center=[0., 0., 0.])])
    job = dict(expected_device=deepcopy(base), arguments=dict(geometry="forward", shift_x=.01, shift_y=0.))
    config = dict(expected_devices={"forward": deepcopy(base)})
    assert analysis.expected_device(job, config)["blocks"][0]["center"][0] == .01
    config["expected_devices"]["forward"]["blocks"][0]["center"][0] = 1.
    with pytest.raises(analysis.IntegrityError, match="expected devices"):
        analysis.expected_device(job, config)


def test_unresolved_hash_cannot_be_used_as_a_review_binding(tmp_path):
    path = tmp_path/"approval.json"
    path.write_text('{"approved": true}')
    with pytest.raises(analysis.IntegrityError, match="explicit SHA256"):
        analysis.bound_record(dict(path=str(path), sha256=None), analysis.Inputs(tmp_path))


def test_declared_recipe_has_multiple_terminal_pairs_per_family():
    plan = json.loads((TOPIC/"campaigns/convergence_production_recipe.draft.json").read_text())
    inventory = analysis.validate_analysis_schema(plan)
    assert inventory == dict(jobs=31, comparisons=36, terminal_grid_families=4)
    row = next(row for row in plan["analysis"]["comparisons"] if row["id"] == "forward_r100_r120")
    row["required_for_final_accuracy"] = False
    with pytest.raises(analysis.IntegrityError, match="multiple consecutive grid changes"):
        analysis.validate_analysis_schema(plan)


def test_historical_fmm_reflection_is_converted_to_outgoing_right_handed_basis():
    path = TOPIC/"results/patterned_fmm_reference.json"
    reference = json.loads(path.read_text())
    row = next(row for row in reference["cases"] if row["Mx"] == row["My"] == 13)
    r = (np.diag([1., -1.])@analysis.decode(row["zero_order_reflection"]))[None]
    t = analysis.decode(row["zero_order_transmission"])[None]
    record = state(r, t)
    record["analysis"].update(family="aligned_primitive", registration_family="plus", desired_order_sign=None)
    record["record"]["orders"] = [orders()[2]]
    record["record"]["settings"]["wavelength"] = 1.
    record["record"]["device"] = dict(period=[.55, .55], height=.43,
        blocks=[dict(size=[.28, .18, .43], epsilon=6.25, angle_deg=0.)])
    binding = dict(path=str(path), sha256=analysis.sha256(path), truncation=[13, 13])
    result = analysis.historical_reference_diagnostics(binding, dict(a=record), identity_yee, analysis.TARGETS, analysis.Inputs(TOPIC))
    assert result["rows"][0]["amplitude_error"] == 0.
    assert result["rows"][0]["phase_error_rad"] < 1e-15
    assert result["rows"][0]["status"] == "measured_diagnostic"


def test_temporal_gate_includes_nonselected_monitor_gaps():
    actual = state()
    actual["record"]["monitor_gaps"] = [.6, .8, 1.]
    first = actual["record"]["checkpoints"][0]
    first["after_sources"] = 80.
    first["planes"] = [dict(deepcopy(first["planes"][0]), gap=gap) for gap in (.6, .8, 1.)]
    final = deepcopy(first)
    final["after_sources"] = 160.
    field = analysis.decode(final["planes"][0]["transmission"])
    field[0, 0, 0] += .0007
    final["planes"][0]["transmission"] = analysis.encode(field)
    actual["record"]["checkpoints"] = [first, final]
    actual["available_windows"] = [80., 160.]
    assert analysis.temporal_change(actual, 80., 160., identity_yee) == pytest.approx(.0007)
    for a, b in zip(analysis.selected_scattering(actual, identity_yee, window=80.),
                    analysis.selected_scattering(actual, identity_yee, window=160.)):
        np.testing.assert_array_equal(a, b)


def test_failed_required_case_review_blocks_terminal_acceptance_even_when_comparisons_pass():
    states = dict(a=dict(finalized=True, measurement_review=dict(approved_for_continued_campaign=True)),
                  b=dict(finalized=True, measurement_review=dict(approved_for_continued_campaign=False)))
    comparison = dict(id="test", left="a", right="b", kind="grid", required_for_final_accuracy=True,
                      gates=[analysis.criterion("complex_amplitude", 0., .002, finalized=True)])
    summary = analysis.terminal_assessment(states, [comparison], [])
    assert summary["gate_summary"]["passed"] == 1
    assert summary["terminal_refinement_checks_passed"] is False
    assert analysis.measurement_status(states["a"], states["b"]) == "failed"


def test_bare_reference_approval_is_rejected_without_combined_fdtd_comparison():
    plan = json.loads((TOPIC/"campaigns/convergence_production_recipe.draft.json").read_text())
    plan["analysis"]["reference_accuracy_reviews"] = [dict(approved=True)]
    with pytest.raises(analysis.IntegrityError, match="combined source-bound FDTD/FMM"):
        analysis.validate_analysis_schema(plan)


def test_stopped_manifest_with_all_outputs_is_not_a_completed_workflow():
    states = dict(a=dict(finalized=True, measurement_review=dict(approved_for_continued_campaign=True)))
    assert analysis.workflow_completion(dict(status="stopped_with_evidence_retained"), states) == (True, False)
    assert analysis.workflow_completion(dict(status="complete"), states) == (True, True)
