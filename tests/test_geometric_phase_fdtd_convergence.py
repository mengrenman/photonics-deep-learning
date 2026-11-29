"""Optional Meep driver tests that initialize no grids and advance no fields."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

mp = pytest.importorskip("meep", reason="Run in the isolated Meep environment")
TOPIC = Path(__file__).resolve().parents[1] / "notebooks/geometric_phase"
sys.path.insert(0, str(TOPIC))
import fdtd_convergence as driver
_slab_spec = importlib.util.spec_from_file_location("convergence_slab_reference", TOPIC/"campaigns/convergence_slab_reference.py")
slab = importlib.util.module_from_spec(_slab_spec)
_slab_spec.loader.exec_module(slab)


@pytest.fixture
def settings():
    return dict(driver.DEFAULTS)


@pytest.mark.parametrize("name", ["primitive", "aligned", "forward", "reverse", "vacuum", "slab", "grating"])
def test_geometry_presets_and_open_channels(name, settings):
    spec = driver.device(name)
    driver.validate(spec, settings, [40., 80.], [.6, .8, 1.], 1.)
    orders = driver.df.propagating_orders(spec["period"])
    assert len(orders) == (1 if name == "primitive" else 5)
    if name == "primitive":
        assert spec["period"] == [.55, .55]
        assert spec["blocks"][0]["size"] == [.28, .18, .43]
        assert spec["blocks"][0]["epsilon"] == 6.25


@pytest.mark.parametrize("gaps", [[], [0.], [-.1], [np.nan], [np.inf], [.8, .6], [.6, .6], [.6, 1.1]])
def test_invalid_monitor_pairs_are_rejected(gaps, settings):
    with pytest.raises(ValueError):
        driver.validate(driver.device("primitive"), settings, [40.], gaps, 1.)


@pytest.mark.parametrize("layout_gap", [0., -1., np.nan, np.inf])
def test_invalid_layout_anchor_is_rejected(layout_gap, settings):
    with pytest.raises(ValueError):
        driver.validate(driver.device("primitive"), settings, [40.], [.6], layout_gap)


@pytest.mark.parametrize("change", [{"resolution": 30}, {"resolution": 40.5}, {"courant": .6},
                                      {"padding": .29}, {"pml": 0.}, {"frequency_width": np.nan},
                                      {"wavelength": .55}, {"gap": .6}])
def test_invalid_physical_settings_are_rejected(change, settings):
    settings.update(change)
    with pytest.raises(ValueError):
        driver.validate(driver.device("primitive"), settings, [40.], [.6], 1.)


@pytest.mark.parametrize("windows", [[], [0.], [80., 40.], [40., 40.], [np.nan]])
def test_invalid_windows_are_rejected(windows, settings):
    with pytest.raises(ValueError):
        driver.validate(driver.device("primitive"), settings, windows, [.6], 1.)


def test_monitor_selection_does_not_move_source_cell_or_boundaries(settings, monkeypatch):
    spec = driver.device("forward")
    snapshots = []
    for gaps in ([.6], [.8, 1.], [.6, .8, 1.]):
        driver.validate(spec, settings, [40.], gaps, 1.)
        snapshots.append(driver.layout(spec, settings, 1.))
    assert snapshots[0] == snapshots[1] == snapshots[2]
    fixed = snapshots[0]
    assert fixed["source_z"] == pytest.approx(-1.415)
    assert fixed["source_z"] < min(np.asarray(driver.plane_positions(spec["height"], [.6, .8, 1.])).ravel())
    assert fixed["nominal_pml_inner_z"][0] < fixed["source_z"]
    captured = []
    monkeypatch.setattr(mp, "Simulation", lambda **kwargs: captured.append(kwargs) or object())
    driver._make_simulation(spec, settings, 1.)
    driver._make_simulation(spec, settings, 1., empty=True)
    assert captured[0]["cell_size"].z == captured[1]["cell_size"].z
    assert captured[0]["sources"][0].center.z == captured[1]["sources"][0].center.z
    assert captured[0]["Courant"] == captured[1]["Courant"]


def test_explicit_primitive_shift_is_preserved_and_seams_rejected(settings):
    shifted = driver.device("primitive", shift_x=1/120, shift_y=1e-9)
    assert shifted["blocks"][0]["center"] == [1/120, 1e-9, 0.]
    driver.validate(shifted, dict(settings, resolution=60), [40.], [.6], 1.)
    with pytest.raises(ValueError, match="periodic seam"):
        driver.validate(driver.device("primitive", .2), settings, [40.], [.6], 1.)
    with pytest.raises(ValueError, match="finite"):
        driver.device("primitive", np.nan)


@pytest.mark.parametrize("evidence", ["json", "npz", "parts"])
def test_existing_evidence_refused_before_any_simulation(tmp_path, monkeypatch, settings, evidence):
    output = tmp_path / "run.json"
    prior = output.with_suffix("."+evidence)
    if evidence == "parts":
        prior.mkdir()
    else:
        prior.write_text("preserve")
    monkeypatch.setattr(driver, "_measure", lambda *a, **k: pytest.fail("No simulation permitted"))
    with pytest.raises(RuntimeError, match="Preserve"):
        driver.run(driver.device("primitive"), settings, [40.], [.6], 1., output)
    assert prior.exists()


def test_partial_publication_preserves_completed_column_on_later_failure(tmp_path, monkeypatch, settings):
    output = tmp_path / "run.json"

    def fake_measure(spec, settings, windows, gaps, layout_gap, orders, parts, *, polarization=0, empty=False, capture=False):
        if not empty and polarization == 1:
            raise RuntimeError("second input failed")
        kind = "reference" if empty else "input"
        name = "reference_window40" if empty else "input0_window40"
        saved = driver.publish_part(parts, name, dict(kind=kind, input=None if empty else 0, after_sources=40.),
                                    {"coordinates": np.arange(3.)})
        return [dict()], [saved], dict(seconds=0.)

    monkeypatch.setattr(driver, "_measure", fake_measure)
    with pytest.raises(RuntimeError, match="second input"):
        driver.run(driver.device("primitive"), settings, [40.], [.6], 1., output)
    assert not output.exists()
    parts = output.with_suffix(".parts")
    assert (parts / "reference_window40.json").exists()
    assert (parts / "input0_window40.json").exists()
    data = json.loads((parts / "input0_window40.json").read_text())
    assert data["artifact"]["sha256"] == driver.digest(parts / "input0_window40.npz")
    with pytest.raises(RuntimeError, match="Preserve"):
        driver.prepare_output(output)


def test_nonfinite_checkpoint_is_rejected_before_files(tmp_path):
    parts = driver.prepare_output(tmp_path / "run.json")
    with pytest.raises(RuntimeError):
        driver.publish_part(parts, "bad", dict(kind="input", input=0, after_sources=40., value=np.nan),
                            {"field": np.zeros(2)})
    assert list(parts.iterdir()) == []


def test_nonmaster_publishes_nothing_and_receives_master_result(monkeypatch):
    class Comm:
        def bcast(self, packet, root):
            assert packet is None and root == 0
            return True, {"published": "on master"}
    monkeypatch.setattr(mp, "am_master", lambda: False)
    monkeypatch.setattr(driver, "_comm", lambda: Comm())
    assert driver._master_call(lambda: pytest.fail("Nonmaster wrote output")) == {"published": "on master"}


def test_nonmaster_receives_master_publication_failure(monkeypatch):
    class Comm:
        def bcast(self, packet, root):
            return False, "FileExistsError: preserved artifact"
    monkeypatch.setattr(mp, "am_master", lambda: False)
    monkeypatch.setattr(driver, "_comm", lambda: Comm())
    with pytest.raises(RuntimeError, match="preserved artifact"):
        driver._master_call(lambda: pytest.fail("Nonmaster wrote output"))


def synthetic_planes(spec, settings, gaps):
    orders = driver.df.propagating_orders(spec["period"])
    zero = next(i for i, o in enumerate(orders) if o.mx == o.my == 0)
    k0, h = orders[0].k0, spec["height"]
    r, t = np.zeros((len(orders), 2, 2), complex), np.zeros((len(orders), 2, 2), complex)
    r[zero] = np.array([[.12+.03j, .01j], [-.02, -.08j]])
    t[zero] = np.array([[.7+.12j, .04], [.02j, .6-.08j]])
    if len(orders) > 1:
        t[0] = [[.1j, .03], [.01, -.07j]]
        r[-1] = [[.02, -.04j], [.03j, .01]]
    reference = np.zeros((len(gaps), 2, 4, 2), complex)
    actual = np.zeros((len(gaps), 2, len(orders), 4, 2), complex)
    for g, gap in enumerate(gaps):
        reference[g, 0, :2] = np.eye(2)*np.exp(-1j*k0*gap)
        reference[g, 1, :2] = np.eye(2)*np.exp(1j*k0*(h+gap))
        actual[g, 0, zero, :2] = reference[g, 0, :2]
        for i, order in enumerate(orders):
            scale = np.sqrt(order.kz/k0)
            actual[g, 0, i, :2] += driver.df.transverse_basis(order, -1)[:2] @ (r[i]/scale)*np.exp(1j*order.kz*gap)
            actual[g, 1, i, :2] = driver.df.transverse_basis(order, 1)[:2] @ (t[i]/scale)*np.exp(1j*order.kz*gap)
    ref = dict(fields=reference, net_flux=np.ones((len(gaps), 2)), time_steps=100, final_time=1., dt=.01)
    pr, pt = np.sum(abs(r)**2, axis=(0, 1)), np.sum(abs(t)**2, axis=(0, 1))
    columns = [[dict(fields=actual[..., j], net_flux=np.tile([1-pr[j], pt[j]], (len(gaps), 1)),
                     time_steps=100, final_time=1., dt=.01)] for j in range(2)]
    return orders, ref, columns, r, t


@pytest.mark.parametrize("name", ["primitive", "aligned"])
def test_each_plane_pair_preserves_complex_face_phase_and_input_columns(name, settings):
    spec, gaps = driver.device(name), [.6, .8, 1.]
    orders, ref, columns, expected_r, expected_t = synthetic_planes(spec, settings, gaps)
    result = driver.combine_checkpoints(spec, settings, [40.], gaps, orders, [ref], columns)
    for plane in result[0]["planes"]:
        np.testing.assert_allclose(plane["reflection"], expected_r, atol=5e-16)
        np.testing.assert_allclose(plane["transmission"], expected_t, atol=2e-15)
        assert plane["max_flux_amplitude_difference"] < 2e-15


def test_mismatched_reference_window_is_not_combined(settings):
    spec, gaps = driver.device("primitive"), [.6]
    orders, ref, columns, _, _ = synthetic_planes(spec, settings, gaps)
    columns[1][0]["time_steps"] += 1
    with pytest.raises(ValueError, match="identical time steps"):
        driver.combine_checkpoints(spec, settings, [40.], gaps, orders, [ref], columns)


def test_final_mock_run_publishes_bound_source_provenance(tmp_path, monkeypatch, settings):
    spec, gaps = driver.device("primitive"), [.6, .8]
    _, ref, columns, _, _ = synthetic_planes(spec, settings, gaps)

    def fake_measure(spec, settings, windows, gaps, layout_gap, orders, parts, *, polarization=0, empty=False, capture=False):
        return ([ref] if empty else columns[polarization]), [], dict(seconds=0., native_grid=None)

    monkeypatch.setattr(driver, "_measure", fake_measure)
    output = tmp_path / "run.json"
    result = driver.run(spec, settings, [40.], gaps, 1., output)
    saved = json.loads(output.read_text())
    assert saved == result
    assert saved["provenance"]["driver_sha256"] == driver.digest(driver.__file__)
    assert len(saved["provenance"]["source_sha256"]) == 3
    assert saved["monitor_gaps"] == gaps
    assert len(saved["checkpoints"][0]["planes"]) == 2
    assert saved["partial_directory"] == "run.parts"


def test_native_probe_rejects_parallel_or_oversized_request_before_initialization(settings, monkeypatch):
    monkeypatch.setattr(driver, "_make_simulation", lambda *a, **k: pytest.fail("No grid initialization allowed"))
    with pytest.raises(ValueError, match="sampling exceeds"):
        driver.initialize_material(driver.device("aligned"), settings, max_points_per_row=1)
    monkeypatch.setattr(mp, "count_processors", lambda: 2)
    with pytest.raises(ValueError, match="serial"):
        driver.initialize_material(driver.device("primitive"), settings)


def test_cli_explicit_shifts_and_monitor_selection_reach_run(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "run", lambda *a, **k: calls.append((a, k)) or dict(elapsed_seconds=0., checkpoint_artifacts=[]))
    monkeypatch.setattr(sys, "argv", ["fdtd_convergence.py", "--geometry", "primitive", "--resolution", "60",
        "--shift-x=-1e-9", "--gaps", ".6", "1.0", "--layout-gap", "1.0", "--output", str(tmp_path/"run.json")])
    driver.main()
    args, kwargs = calls[0]
    assert args[0]["blocks"][0]["center"][0] == -1e-9
    assert args[1]["resolution"] == 60
    assert args[3] == [.6, 1.]
    assert args[4] == 1.
    assert kwargs["capture"] is False


def test_fresnel_reference_has_correct_vacuum_phase_and_reflected_basis():
    r, t = slab.analytic_slab(epsilon=1., height=.2)
    np.testing.assert_array_equal(r, np.zeros((2, 2)))
    np.testing.assert_allclose(t, np.exp(2j*np.pi*.2)*np.eye(2), atol=1e-15)
    r, t = slab.analytic_slab(epsilon=4., height=.125)
    np.testing.assert_allclose(r, np.diag([-.6, .6]), atol=2e-16)
    np.testing.assert_allclose(t, .8j*np.eye(2), atol=2e-16)
    np.testing.assert_allclose(r.conj().T@r+t.conj().T@t, np.eye(2), atol=3e-16)


def test_exact_reduction_comparison_checks_absolute_fields_and_identity(settings):
    spec, gaps = driver.device("slab"), [.6, .8, 1.]
    orders, ref, columns, _, _ = synthetic_planes(spec, settings, gaps)
    checkpoints = driver.combine_checkpoints(spec, settings, [40.], gaps, orders, [ref], columns)
    record = driver._json_value(dict(device=spec, settings=settings, recording_windows=[40.], monitor_gaps=gaps,
        layout=driver.layout(spec, settings, 1.), orders=[o._asdict() for o in orders], checkpoints=checkpoints))
    assert slab.compare_three_d(record, deepcopy(record))["passed"]
    changed = deepcopy(record)
    changed["checkpoints"][0]["planes"][1]["coefficients"][0][0][0][0][0] += 1e-4
    comparison = slab.compare_three_d(record, changed)
    assert not comparison["passed"]
    assert comparison["comparisons"][1]["errors"]["coefficients"] == pytest.approx(1e-4)
    changed = deepcopy(record)
    changed["layout"]["source_z"] += .1
    with pytest.raises(ValueError, match="layout"):
        slab.compare_three_d(record, changed)
