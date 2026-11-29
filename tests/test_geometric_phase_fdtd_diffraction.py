"""Optional driver checks; only the matched 1D vacuum reference advances fields.

Run in the Meep environment with --noconftest because the repository conftest
imports JAX. Geometry and output-integrity tests initialize no simulation grids.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest


mp = pytest.importorskip("meep", reason="Run these optional checks in photonics-meep")
ROOT = Path(__file__).resolve().parents[1]
TOPIC = ROOT / "notebooks/geometric_phase"
sys.path.insert(0, str(TOPIC))
import fdtd_diffraction as driver


def vector(value):
    return np.array([value.x, value.y, value.z])


def decode(value):
    value = np.asarray(value)
    return value[..., 0] + 1j * value[..., 1]


@pytest.fixture
def settings():
    return dict(driver.DEFAULTS)


@pytest.mark.parametrize("name", ["vacuum", "slab", "grating", "forward", "reverse", "aligned"])
def test_presets_have_five_open_orders_and_valid_three_dimensional_geometry(name, settings):
    spec = driver.device(name)
    driver.validate(spec, settings, [20., 40.])
    orders = driver.df.propagating_orders(spec["period"], settings["wavelength"])
    assert [(o.mx, o.my) for o in orders] == [(m, 0) for m in range(-2, 3)]
    for block in driver.geometry(spec):
        basis = np.column_stack((vector(block.e1), vector(block.e2), vector(block.e3)))
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=3e-16)
        np.testing.assert_allclose(np.linalg.det(basis), 1, atol=3e-16)
        assert block.size.z > 0
        assert abs(block.center.z) + block.size.z / 2 <= spec["height"] / 2 + 1e-14


def test_phase_ramp_controls_share_fin_dimensions_positions_and_material():
    specs = [driver.device(name) for name in ("forward", "reverse", "aligned")]
    assert [b["angle_deg"] for b in specs[0]["blocks"]] == [0, 45, 90, 135]
    assert [b["angle_deg"] for b in specs[1]["blocks"]] == [0, 135, 90, 45]
    assert [b["angle_deg"] for b in specs[2]["blocks"]] == [0, 0, 0, 0]
    for spec in specs:
        np.testing.assert_allclose(np.diff([b["center"][0] for b in spec["blocks"]]), 0.55, atol=2e-16)
        for block in spec["blocks"]:
            assert block["size"] == [0.28, 0.18, 0.43]
            assert block["epsilon"] == 6.25
    for i in range(4):
        assert specs[0]["blocks"][i]["center"] == specs[1]["blocks"][i]["center"] == specs[2]["blocks"][i]["center"]


@pytest.mark.parametrize("angle,cosine,sine", [(0, 1, 0), (90, 0, 1), (180, -1, 0),
                                               (270, 0, -1), (-90, 0, -1), (450, 0, 1)])
def test_cardinal_interface_axes_remain_exact(angle, cosine, sine):
    spec = driver.device("aligned")
    spec["blocks"][0]["angle_deg"] = angle
    block = driver.geometry(spec)[0]
    np.testing.assert_array_equal(vector(block.e1), [cosine, sine, 0])
    np.testing.assert_array_equal(vector(block.e2), [-sine, cosine, 0])
    np.testing.assert_array_equal(vector(block.e3), [0, 0, 1])


def test_noncardinal_angles_are_not_silently_snapped():
    cosine, sine = driver.axes(90 + 1e-7)
    assert cosine != 0
    np.testing.assert_allclose([cosine, sine],
                               [np.cos(np.deg2rad(90 + 1e-7)), np.sin(np.deg2rad(90 + 1e-7))], atol=1e-16)


def test_reference_geometries_are_transversely_uniform_where_declared():
    assert driver.geometry(driver.device("vacuum")) == []
    slab = driver.geometry(driver.device("slab"))[0]
    ridge = driver.geometry(driver.device("grating"))[0]
    assert slab.size.x == slab.size.y == mp.inf
    assert ridge.size.x == 0.7 and ridge.size.y == mp.inf
    assert slab.size.z == ridge.size.z == 0.2
    np.testing.assert_array_equal(vector(ridge.material.epsilon_diag), [2.25] * 3)


@pytest.mark.parametrize("change", [
    {"resolution": 0}, {"resolution": 30}, {"resolution": 40.5},
    {"courant": 0}, {"courant": 0.50001}, {"courant": np.nan},
    {"wavelength": 0}, {"wavelength": 2.2},
    {"pml": -1}, {"gap": np.inf}, {"frequency_width": 0}, {"padding": 0.299},
])
def test_invalid_or_physically_ambiguous_settings_are_rejected(settings, change):
    settings.update(change)
    with pytest.raises(ValueError):
        driver.validate(driver.device("forward"), settings, [20., 40.])


@pytest.mark.parametrize("windows", [[], [0.], [-1.], [np.nan], [np.inf], [40., 20.], [20., 20.]])
def test_checkpoint_windows_must_be_nonempty_positive_and_strictly_increasing(settings, windows):
    with pytest.raises(ValueError):
        driver.validate(driver.device("forward"), settings, windows)


@pytest.mark.parametrize("change", [
    {"epsilon": 0.9}, {"epsilon": np.nan}, {"size": [0.28, 0.18]},
    {"size": [0.28, 0., 0.43]}, {"center": [0., 0.]},
    {"center": [0., 0., 0.1]}, {"center": [1.05, 0., 0.]}, {"angle_deg": np.inf},
])
def test_invalid_blocks_and_misdeclared_bounding_faces_are_rejected(settings, change):
    spec = driver.device("forward")
    spec["blocks"][0].update(deepcopy(change))
    with pytest.raises(ValueError):
        driver.validate(spec, settings, [20.])


def test_double_precision_requirement_is_enforced(settings, monkeypatch):
    monkeypatch.setattr(mp, "is_single_precision", lambda: True)
    with pytest.raises(ValueError, match="[Dd]ouble"):
        driver.validate(driver.device("forward"), settings, [20.])


@pytest.mark.parametrize("suffix", [".json", ".npz"])
def test_existing_output_is_refused_before_any_simulation(tmp_path, monkeypatch, suffix):
    destination = tmp_path / "record.json"
    evidence = destination.with_suffix(suffix)
    contents = b"preserved prior evidence\n"
    evidence.write_bytes(contents)

    def forbidden_run(*args, **kwargs):
        pytest.fail("An existing output must be rejected before simulation")

    monkeypatch.setattr(driver, "run", forbidden_run)
    monkeypatch.setattr(sys, "argv", ["fdtd_diffraction.py", "--device", "vacuum", "--output", str(destination)])
    with pytest.raises(FileExistsError):
        driver.main()
    assert evidence.read_bytes() == contents
    other = destination.with_suffix(".npz" if suffix == ".json" else ".json")
    assert not other.exists()


@pytest.mark.parametrize("suffix", [".json", ".npz"])
def test_output_created_during_simulation_is_never_overwritten(tmp_path, monkeypatch, suffix):
    destination = tmp_path / "record.json"
    evidence = destination.with_suffix(suffix)
    contents = b"concurrently created evidence\n"

    def simulated_race(*args, **kwargs):
        evidence.write_bytes(contents)
        return {"elapsed_seconds": 0, "checkpoints": []}, {"synthetic_fields": np.zeros(2, complex)}

    monkeypatch.setattr(driver, "run", simulated_race)
    monkeypatch.setattr(sys, "argv", ["fdtd_diffraction.py", "--device", "vacuum", "--output", str(destination)])
    with pytest.raises(FileExistsError):
        driver.main()
    assert evidence.read_bytes() == contents


def test_nonfinite_json_is_rejected_before_publishing_any_artifact(tmp_path, monkeypatch):
    destination = tmp_path / "record.json"
    monkeypatch.setattr(driver, "run", lambda *args, **kwargs: ({"bad_result": np.nan}, {}))
    monkeypatch.setattr(sys, "argv", ["fdtd_diffraction.py", "--device", "vacuum", "--output", str(destination)])
    with pytest.raises(ValueError, match="JSON"):
        driver.main()
    assert not destination.exists()
    assert not destination.with_suffix(".npz").exists()


@pytest.mark.parametrize("master", [False, True])
def test_every_rank_runs_collectives_but_only_master_publishes_artifacts(tmp_path, monkeypatch, master):
    destination = tmp_path / "fresh" / "record.json"
    calls = []
    fields = np.array([1 + 2j, -0.4j])

    def collective_run(*args, **kwargs):
        calls.append("entered_collective_run")
        return dict(elapsed_seconds=0, checkpoints=[dict(max_flux_amplitude_difference=0,
                                                       lossless_matrix_defect=0)]), {"fields": fields}

    monkeypatch.setattr(driver, "run", collective_run)
    monkeypatch.setattr(mp, "am_master", lambda: master)
    monkeypatch.setattr(sys, "argv", ["fdtd_diffraction.py", "--device", "vacuum", "--output", str(destination)])
    driver.main()
    assert calls == ["entered_collective_run"]
    if master:
        record = json.loads(destination.read_text())
        arrays = destination.with_suffix(".npz")
        assert record["artifact"]["sha256"] == hashlib.sha256(arrays.read_bytes()).hexdigest()
        with np.load(arrays) as data:
            np.testing.assert_array_equal(data["fields"], fields)
    else:
        assert not destination.parent.exists()


def test_tiny_1d_reference_matches_saved_absolute_3d_vacuum_fields_and_flux():
    """Advance only a 1D vacuum grid; compare both checkpoints with saved 3D data."""
    path = TOPIC / "results/diffraction_pilots/vacuum_r20.json"
    if not path.exists():
        pytest.skip("Preserved full-3D vacuum pilot is not present")
    pilot = json.loads(path.read_text())
    references, _ = driver.empty_reference(pilot["device"], pilot["settings"], pilot["recording_windows"])
    zero = next(i for i, order in enumerate(pilot["orders"]) if order["mx"] == order["my"] == 0)
    for reference, stored in zip(references, pilot["checkpoints"]):
        full_3d = decode(stored["coefficients"])[:, zero]
        np.testing.assert_allclose(reference["fields"], full_3d, rtol=0, atol=2e-12)
        expected_flux = np.asarray(stored["device_net_flux"])
        np.testing.assert_allclose(np.broadcast_to(reference["flux"][:, None], expected_flux.shape),
                                   expected_flux, rtol=0, atol=2e-12)
        assert reference["final_time"] == stored["time_records"][0]["final_time"]
        assert reference["time_steps"] == stored["time_records"][0]["time_steps"]
        assert reference["dt"] == stored["time_records"][0]["dt"]
