"""Optional Meep v2 tests; no grid initialization or field advancement."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


mp = pytest.importorskip("meep", reason="Run in the isolated Meep environment")
TOPIC = Path(__file__).resolve().parents[1]/"notebooks/geometric_phase"


def load(path, name):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


driver = load(TOPIC/"fdtd_convergence_v2.py", "convergence_v2_test")
old = load(TOPIC/"campaigns/snapshots/convergence_v1/fdtd_convergence.py", "convergence_v1_test")
slab = load(TOPIC/"campaigns/convergence_slab_reference_v2.py", "slab_v2_test")


@pytest.mark.parametrize("value", [0., 1., -1e-15, np.nan, np.inf, True])
def test_invalid_pml_reflection_is_rejected_before_simulation(value):
    with pytest.raises(ValueError, match="strictly between"):
        driver.validate(driver.device("primitive"), dict(driver.DEFAULTS, pml_reflection=value), [80., 160.], [.6], 1.)


@pytest.mark.parametrize("name", ["primitive", "aligned", "forward", "reverse", "vacuum", "slab", "grating"])
def test_v1_geometry_layout_and_settings_defaults_remain_compatible(name):
    assert {key: value for key, value in driver.DEFAULTS.items() if key != "pml_reflection"} == old.DEFAULTS
    assert driver.DEFAULTS["pml_reflection"] == 1e-15
    assert driver.device(name) == old.device(name)
    assert driver.layout(driver.device(name), driver.DEFAULTS, 1.) == old.layout(old.device(name), old.DEFAULTS, 1.)


@pytest.mark.parametrize("empty", [False, True])
def test_default_v2_simulation_constructor_matches_frozen_v1(empty, monkeypatch):
    calls = []
    monkeypatch.setattr(mp, "Simulation", lambda **kw: calls.append(kw) or object())
    old._make_simulation(old.device("aligned"), old.DEFAULTS, 1., empty=empty)
    driver._make_simulation(driver.device("aligned"), driver.DEFAULTS, 1., empty=empty)
    a, b = calls
    for key in ("cell_size", "dimensions", "resolution", "Courant", "k_point", "eps_averaging"):
        assert a[key] == b[key]
    for key in ("thickness", "direction", "side", "R_asymptotic", "mean_stretch"):
        assert getattr(a["boundary_layers"][0], key) == getattr(b["boundary_layers"][0], key)
    for key in ("center", "size", "component"):
        assert getattr(a["sources"][0], key) == getattr(b["sources"][0], key)
    assert a["sources"][0].src.frequency == b["sources"][0].src.frequency
    assert a["sources"][0].src.width == b["sources"][0].src.width


def test_reference_device_slab_and_material_initialization_share_factory(monkeypatch):
    settings = dict(driver.DEFAULTS, **slab.SETTING_DEFAULTS, resolution=40)
    calls, simulations = [], []
    token = object()

    def boundary(settings_received):
        calls.append(dict(settings_received))
        return [token]

    class StopBeforeInitialization(Exception):
        pass

    def fake_simulation(**kwargs):
        simulations.append(kwargs)
        return SimpleNamespace(init_sim=lambda: (_ for _ in ()).throw(StopBeforeInitialization()), reset_meep=lambda: None)

    monkeypatch.setattr(driver, "boundary_layers", boundary)
    monkeypatch.setattr(mp, "Simulation", fake_simulation)
    driver._make_simulation(driver.device("primitive"), settings, 1., empty=True)
    driver._make_simulation(driver.device("primitive"), settings, 1., polarization=0)
    driver._make_simulation(driver.device("primitive"), settings, 1., polarization=1)
    slab.make_slab_simulation(driver, driver.device("slab"), settings)
    with pytest.raises(StopBeforeInitialization):
        driver.initialize_material(driver.device("primitive"), settings)
    assert len(calls) == 5
    assert all(call == settings for call in calls)
    assert [sim["dimensions"] for sim in simulations] == [1, 3, 3, 1, 3]
    assert all(sim["boundary_layers"] == [token] for sim in simulations)


def test_actual_pml_factory_uses_explicit_strength_and_preserves_settings():
    settings = dict(driver.DEFAULTS, pml=2., pml_reflection=1e-30)
    layer = driver.boundary_layers(settings)[0]
    assert layer.thickness == 2.
    assert layer.R_asymptotic == 1e-30
    assert settings["pml_reflection"] == 1e-30


def vacuum_rows(spec, settings, gaps):
    orders = driver.df.propagating_orders(spec["period"], settings["wavelength"])
    zero = next(i for i, order in enumerate(orders) if order.mx == order.my == 0)
    reference = np.zeros((len(gaps), 2, 4, 2), complex)
    for i, gap in enumerate(gaps):
        for side, z in enumerate((-gap, spec["height"]+gap)):
            reference[i, side, :2] = np.exp(2j*np.pi*z/settings["wavelength"])*np.eye(2)
    actual = np.zeros((len(gaps), 2, len(orders), 4, 2), complex)
    actual[:, :, zero] = reference
    timing = dict(time_steps=100, final_time=1., dt=.0125)
    ref = dict(fields=reference, net_flux=np.ones((len(gaps), 2)), **timing)
    columns = [[dict(fields=actual[..., j], net_flux=np.ones((len(gaps), 2)), **timing)] for j in (0, 1)]
    return orders, ref, columns


def test_unchanged_face_scattering_and_expanded_settings_provenance(tmp_path, monkeypatch):
    settings = dict(driver.DEFAULTS, **slab.SETTING_DEFAULTS)
    spec, gaps = driver.device("primitive"), [.6, .8, 1.]
    orders, reference, columns = vacuum_rows(spec, settings, gaps)
    a = driver.combine_checkpoints(spec, settings, [80.], gaps, orders, [reference], columns)
    b = old.combine_checkpoints(spec, {key: value for key, value in settings.items() if key != "pml_reflection"},
                               [80.], gaps, orders, [reference], columns)
    assert driver._json_value(a) == old._json_value(b)

    def measure(spec, received, windows, gaps, layout_gap, orders, parts, *, polarization=0, empty=False, capture=False):
        assert received == settings
        return ([reference] if empty else columns[polarization]), [], dict(seconds=0., native_grid=None)

    monkeypatch.setattr(driver, "_measure", measure)
    output = tmp_path/"v2.json"
    result = driver.run(spec, settings, [80.], gaps, 1., output)
    assert json.loads(output.read_text()) == result
    assert result["settings"]["pml_reflection"] == 1e-30
    assert result["provenance"]["driver_sha256"] == driver.digest(driver.__file__)
    assert driver.digest(driver.__file__) != old.digest(old.__file__)
    assert result["provenance"]["source_sha256"] == driver.SOURCE_HASHES
    assert len(result["provenance"]["source_sha256"]) == 3


def test_driver_cli_and_slab_cli_forward_production_settings(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "run", lambda *a, **kw: calls.append((a, kw)) or dict(elapsed_seconds=0., checkpoint_artifacts=[]))
    monkeypatch.setattr(sys, "argv", ["driver", "--geometry", "forward", "--pml", "2", "--pml-reflection=1e-30",
        "--frequency-width=.05", "--windows", "80", "160", "--output", str(tmp_path/"case.json")])
    driver.main()
    assert calls[0][0][1] == dict(driver.DEFAULTS, pml=2., pml_reflection=1e-30, frequency_width=.05)
    assert calls[0][0][2] == [80., 160.]
    slab_calls = []
    monkeypatch.setattr(slab, "run_case", lambda *a: slab_calls.append(a))
    monkeypatch.setattr(sys, "argv", ["slab", "--resolution", "40", "--output-dir", str(tmp_path)])
    slab.main()
    assert slab_calls[0][3] == slab.SETTING_DEFAULTS
    assert slab_calls[0][4] == [80., 160.]
    assert slab_calls[0][1].name == "fdtd_convergence_v2.py"


def test_slab_fresnel_and_basis_remain_unchanged():
    r, t = slab.analytic_slab(epsilon=4., height=.125)
    np.testing.assert_allclose(r, np.diag([-.6, .6]), atol=2e-16)
    np.testing.assert_allclose(t, .8j*np.eye(2), atol=2e-16)
