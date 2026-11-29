"""Measurement drift must stop later expensive grids without hiding raw phase."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "notebooks/geometric_phase/campaigns/review_convergence_case.py"
spec = importlib.util.spec_from_file_location("_convergence_case", SOURCE)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def encode(a):
    return np.stack((a.real, a.imag), axis=-1).tolist()


def stable_record():
    orders = [dict(k0=2*np.pi, kx=0., ky=0., kz=2*np.pi)]
    gaps, checkpoints = [.6, .8, 1.], []
    for window in (80., 160.):
        planes = []
        for gap in gaps:
            rf, tf = review.yee.phase_correction_factors(orders, 40, .0125, gap)
            planes.append(dict(gap=gap, reflection=encode((.2*np.eye(2)/rf[0])[None]),
                               transmission=encode((.8*np.eye(2)/tf[0])[None])))
        checkpoints.append(dict(after_sources=window, planes=planes,
                                time_records=[dict(dt=.0125, final_time=200+window)]*2))
    return dict(settings=dict(resolution=40, courant=.5), orders=orders,
                monitor_gaps=gaps, checkpoints=checkpoints)


def test_derived_phase_removes_only_known_exterior_transport():
    record = stable_record()
    before = deepcopy(record)
    metrics = review.stability_metrics(record)
    assert metrics["maximum_plane_change"] < 1e-15
    assert metrics["final_window_change"] == 0
    assert record == before


def test_spatial_drift_is_not_absorbed_by_a_phase_fit():
    record = stable_record()
    record["checkpoints"][-1]["planes"][-1]["transmission"][0][0][0][0] += .001
    metrics = review.stability_metrics(record)
    assert metrics["maximum_plane_change"] > .0009
    assert metrics["final_window_change"] > .0009


def test_uniform_time_drift_fails_even_with_agreeing_planes():
    record = stable_record()
    for plane in record["checkpoints"][-1]["planes"]:
        plane["transmission"][0][0][0][0] += .001
    metrics = review.stability_metrics(record)
    assert metrics["maximum_plane_change"] < 1e-15
    assert metrics["final_window_change"] > .0009


@pytest.mark.parametrize("bad", ["nonfinite", "clock", "missing_window"])
def test_invalid_measurements_cannot_pass(bad):
    record = stable_record()
    if bad == "nonfinite":
        record["checkpoints"][-1]["planes"][0]["reflection"][0][0][0][0] = np.nan
    elif bad == "clock":
        record["checkpoints"][-1]["time_records"] = [dict(dt=.01), dict(dt=.01)]
    else:
        record["checkpoints"].pop()
    with pytest.raises(ValueError):
        review.stability_metrics(record)


@pytest.mark.parametrize("geometry", ["primitive", "aligned"])
def test_missing_native_evidence_blocks_primitive_or_aligned_refinement(geometry):
    with pytest.raises(ValueError, match="own native"):
        review.verify_native_registration({}, {"arguments": {"geometry": geometry}})


def native_evidence(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return dict(path=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    artifact = tmp_path / "material.npz"
    artifact.write_bytes(b"test artifact checksum")
    grid = dict(resolution=80, dimensions=3, native_grid_cells=[44, 44, 611], rows=[],
                origin=[-.275, -.275, -3.8125], fin_center_offsets_in_grid_cells=[[22., 22., 305.]])
    native = dict(tag="r80_plus_primitive", device={"name": "primitive"}, layout={"layout_gap": 1.},
                  settings=dict(resolution=80, wavelength=1., pml=2., padding=.6, courant=.5, frequency_width=.2),
                  native_grid=dict(grid, time_steps=0, simulation_time=0.),
                  artifact=dict(path=artifact.name, sha256=hashlib.sha256(artifact.read_bytes()).hexdigest()))
    pairs = [dict(primitive_tag=native["tag"], supercell_tag="r80_plus_super", fin_index=i, passed=True) for i in range(4)]
    driver = tmp_path/"driver.py"
    driver.write_text("# Synthetic driver source binding\n")
    driver_hash = hashlib.sha256(driver.read_bytes()).hexdigest()
    binding = dict(record=write("native.json", native),
                   receipt=write("receipt.json", dict(status="complete", all_native_pairs_passed=True,
                                 driver_sha256=driver_hash, cases={native["tag"]: native}, comparisons=pairs)))
    inputs = {name: hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()
              for name in ("native.json", "receipt.json", "material.npz", "driver.py")}
    reuse = dict(approved_for_native_reuse=True, input_sha256=inputs, native_receipts=[binding["receipt"]],
                 permitted_settings_differences=dict(frequency_width=[.2, .05], pml_reflection=[1e-15, 1e-30]))
    binding["reuse_review"] = write("reuse.json", reuse)
    record = dict(device=native["device"], layout=native["layout"], execution=[dict(native_grid=deepcopy(grid))]*2,
                  settings=dict(native["settings"], frequency_width=.05, pml_reflection=1e-30),
                  provenance=dict(driver_sha256=driver_hash, source_sha256={str(driver): driver_hash}))
    job = dict(arguments={"geometry": "primitive"}, native_registration=binding)
    return record, job, reuse, write


def test_changed_native_registration_blocks_reuse(tmp_path):
    record, job, _, _ = native_evidence(tmp_path)
    result = review.verify_native_registration(record, job, tmp_path)
    assert result["compared_fins"] == 4
    assert result["native_initializer_driver_sha256"] == record["provenance"]["driver_sha256"]
    assert result["field_driver_sha256"] == record["provenance"]["driver_sha256"]
    assert result["approved_settings_differences"] == {
        "frequency_width": {"native": .2, "field": .05},
        "pml_reflection": {"native": 1e-15, "field": 1e-30}}
    record["execution"][0]["native_grid"]["origin"][0] += 1/160
    with pytest.raises(ValueError, match="registration"):
        review.verify_native_registration(record, job, tmp_path)
    (tmp_path/"material.npz").write_bytes(b"changed raw material evidence")
    with pytest.raises(ValueError, match="artifact changed"):
        review.verify_native_registration(record, job, tmp_path)


def test_boolean_only_native_reuse_approval_is_insufficient(tmp_path):
    record, job, _, write = native_evidence(tmp_path)
    job["native_registration"]["reuse_review"] = write("reuse.json", dict(approved_for_native_reuse=True))
    with pytest.raises(ValueError, match="input inventory"):
        review.verify_native_registration(record, job, tmp_path)


@pytest.mark.parametrize("missing", ["receipt.json", "native.json", "material.npz", "driver.py"])
def test_each_selected_evidence_and_production_source_must_be_reviewed(tmp_path, missing):
    record, job, reuse, write = native_evidence(tmp_path)
    reuse["input_sha256"].pop(missing)
    job["native_registration"]["reuse_review"] = write("reuse.json", reuse)
    with pytest.raises(ValueError, match="does not cover"):
        review.verify_native_registration(record, job, tmp_path)


def test_native_receipt_must_be_in_approved_native_inventory(tmp_path):
    record, job, reuse, write = native_evidence(tmp_path)
    reuse["native_receipts"] = []
    job["native_registration"]["reuse_review"] = write("reuse.json", reuse)
    with pytest.raises(ValueError, match="selected native receipt"):
        review.verify_native_registration(record, job, tmp_path)


@pytest.mark.parametrize("setting,value", [("courant", .4), ("wavelength", 1.1), ("pml_reflection", 1e-45)])
def test_native_reuse_does_not_admit_unreviewed_setting_changes(tmp_path, setting, value):
    record, job, _, _ = native_evidence(tmp_path)
    record["settings"][setting] = value
    with pytest.raises(ValueError, match="outside the approved policy"):
        review.verify_native_registration(record, job, tmp_path)


def test_changed_field_source_hash_is_not_covered_by_old_reuse_review(tmp_path):
    record, job, _, _ = native_evidence(tmp_path)
    path = next(iter(record["provenance"]["source_sha256"]))
    record["provenance"]["source_sha256"][path] = "0"*64
    record["provenance"]["driver_sha256"] = "0"*64
    with pytest.raises(ValueError, match="does not cover"):
        review.verify_native_registration(record, job, tmp_path)


def test_incomplete_native_receipt_is_not_admissible(tmp_path):
    record, job, _, write = native_evidence(tmp_path)
    path = tmp_path/"receipt.json"
    receipt = json.loads(path.read_text())
    receipt["status"] = "running"
    job["native_registration"]["receipt"] = write("receipt.json", receipt)
    with pytest.raises(ValueError, match="not approved"):
        review.verify_native_registration(record, job, tmp_path)
