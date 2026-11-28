"""Lightweight geometry and measurement checks for the optional Meep driver.

These tests initialize no FDTD grids and perform no time stepping. The synthetic
scattering experiment checks the observable phase convention independently of
Meep; numerical convergence is recorded by the separate simulation campaign.
"""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

mp = pytest.importorskip("meep", reason="Run these optional checks in photonics-meep")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks/geometric_phase"))
import fdtd


@pytest.fixture
def settings():
    return dict(resolution=40, pml=0.6, gap=0.4, after_sources=40.0,
                courant=0.5, wavelength=1.0)


def vector(value):
    return np.array([value.x, value.y, value.z])


@pytest.mark.parametrize("name", ["vacuum", "slab", "fin", "pair", "twisted"])
def test_presets_are_three_dimensional_and_subdiffractive(name, settings):
    spec = fdtd.device(name)
    fdtd.validate(spec, settings)
    assert len(spec["period"]) == 2
    assert max(spec["period"]) < settings["wavelength"]
    for block in fdtd.geometry(spec):
        assert block.size.z > 0
        assert abs(block.center.z) + block.size.z / 2 <= spec["height"] / 2 + 1e-14
        basis = np.column_stack([vector(block.e1), vector(block.e2), vector(block.e3)])
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=2e-15)
        assert np.linalg.det(basis) == pytest.approx(1)
        np.testing.assert_allclose(vector(block.material.epsilon_diag), [6.25] * 3)


def test_finite_fin_rotation_preserves_dimensions_and_positive_z_axis():
    block = fdtd.geometry(fdtd.device("fin", angle=90))[0]
    np.testing.assert_allclose(vector(block.e1), [0, 1, 0], atol=1e-15)
    np.testing.assert_allclose(vector(block.e2), [-1, 0, 0], atol=1e-15)
    np.testing.assert_allclose(vector(block.e3), [0, 0, 1], atol=1e-15)
    np.testing.assert_allclose(vector(block.size), [0.28, 0.18, 0.43])


@pytest.mark.parametrize("angle, cosine, sine", [
    (0, 1, 0), (90, 0, 1), (180, -1, 0), (270, 0, -1),
    (-90, 0, -1), (450, 0, 1),
])
def test_cardinal_fin_axes_are_exact_for_interface_classification(angle, cosine, sine):
    block = fdtd.geometry(fdtd.device("fin", angle=angle))[0]
    np.testing.assert_array_equal(vector(block.e1), [cosine, sine, 0])
    np.testing.assert_array_equal(vector(block.e2), [-sine, cosine, 0])
    np.testing.assert_array_equal(vector(block.e3), [0, 0, 1])


def test_nearby_noncardinal_rotation_is_not_rounded_to_a_quarter_turn():
    angle = 90.0 + 1e-7
    block = fdtd.geometry(fdtd.device("fin", angle=angle))[0]
    assert block.e1.x != 0
    np.testing.assert_allclose(vector(block.e1),
                               [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0],
                               rtol=0, atol=1e-15)


def test_slab_fills_transverse_cell_while_vacuum_has_no_objects():
    assert fdtd.geometry(fdtd.device("vacuum")) == []
    slab = fdtd.geometry(fdtd.device("slab"))[0]
    # Meep represents infinity by a large finite sentinel.
    assert slab.size.x == mp.inf
    assert slab.size.y == mp.inf
    assert slab.size.z == pytest.approx(0.43)


def test_twisted_layers_have_resolved_air_gap_and_independent_axes():
    spec = fdtd.device("twisted")
    lower, upper = fdtd.geometry(spec)
    gap = (upper.center.z - upper.size.z / 2) - (lower.center.z + lower.size.z / 2)
    assert gap == pytest.approx(0.15)
    assert lower.center.z - lower.size.z / 2 == pytest.approx(-spec["height"] / 2)
    assert upper.center.z + upper.size.z / 2 == pytest.approx(spec["height"] / 2)
    angle = np.rad2deg(np.arccos(np.dot(vector(lower.e1), vector(upper.e1))))
    assert angle == pytest.approx(40.0)


def test_pair_is_separated_and_contained_in_one_period():
    spec = fdtd.device("pair")
    bounds = []
    for block in fdtd.geometry(spec):
        half_width = (abs(block.e1.x) * block.size.x + abs(block.e2.x) * block.size.y) / 2
        bounds.append((block.center.x - half_width, block.center.x + half_width))
    assert bounds[0][1] < bounds[1][0]
    assert min(a for a, _ in bounds) > -spec["period"][0] / 2
    assert max(b for _, b in bounds) < spec["period"][0] / 2


@pytest.mark.parametrize("key", ["resolution", "pml", "gap", "after_sources", "wavelength", "frequency_width"])
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf])
def test_invalid_simulation_scales_are_rejected(settings, key, value):
    settings[key] = value
    with pytest.raises(ValueError):
        fdtd.validate(fdtd.device("fin"), settings)


@pytest.mark.parametrize("courant", [0, -0.1, 0.50001, np.nan, np.inf])
def test_invalid_courant_factor_is_rejected(settings, courant):
    settings["courant"] = courant
    with pytest.raises(ValueError):
        fdtd.validate(fdtd.device("fin"), settings)


@pytest.mark.parametrize("padding", [0.0, 0.2, np.nan, np.inf])
def test_padding_keeps_source_outside_pml(settings, padding):
    settings["padding"] = padding
    with pytest.raises(ValueError):
        fdtd.validate(fdtd.device("fin"), settings)


@pytest.mark.parametrize("resolution", [30, 40.5])
def test_mesh_cannot_silently_change_physical_lattice(settings, resolution):
    settings["resolution"] = resolution
    with pytest.raises(ValueError):
        fdtd.validate(fdtd.device("fin"), settings)


@pytest.mark.parametrize("period", [[0, 0.55], [-0.1, 0.55], [1.0, 0.55],
                                    [1.1, 0.55], [np.nan, 0.55], [np.inf, 0.55]])
def test_invalid_or_diffracting_periods_are_rejected(settings, period):
    spec = fdtd.device("fin")
    spec["period"] = period
    with pytest.raises(ValueError):
        fdtd.validate(spec, settings)


@pytest.mark.parametrize("height", [0, -0.1, np.nan, np.inf])
def test_invalid_bounding_height_is_rejected(settings, height):
    spec = fdtd.device("fin")
    spec["height"] = height
    with pytest.raises(ValueError):
        fdtd.validate(spec, settings)


@pytest.mark.parametrize("change", [
    {"epsilon": 0}, {"epsilon": -1}, {"epsilon": 0.5},
    {"epsilon": np.nan}, {"epsilon": np.inf},
    {"size": [0.28, 0, 0.43]}, {"size": [0.28, 0.18, np.nan]},
    {"center": [0, 0, 0.1]}, {"center": [0, np.nan, 0]},
    {"center": [0.25, 0, 0]}, {"size": [0.28, 0.18]},
    {"center": [0, 0]},
    {"angle_deg": np.nan}, {"angle_deg": np.inf},
])
def test_invalid_materials_and_misdeclared_bounding_faces_are_rejected(settings, change):
    spec = fdtd.device("fin")
    spec["blocks"][0].update(deepcopy(change))
    with pytest.raises(ValueError):
        fdtd.validate(spec, settings)


def test_single_precision_engine_is_rejected(settings, monkeypatch):
    monkeypatch.setattr(mp, "is_single_precision", lambda: True)
    with pytest.raises(RuntimeError, match="double"):
        fdtd.validate(fdtd.device("fin"), settings)


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError, match="Unknown device"):
        fdtd.device("unknown")


def test_output_created_during_simulation_is_preserved(tmp_path, monkeypatch):
    destination = tmp_path / "result.json"
    prior_evidence = '{"prior_evidence": true}\n'

    def simulated_race(spec, settings):
        destination.write_text(prior_evidence)
        return dict(elapsed_seconds=0, converted_power=0, flux_matrix_defect=0,
                    flux_vs_amplitude_error=0)

    monkeypatch.setattr(fdtd, "run", simulated_race)
    monkeypatch.setattr(sys, "argv", ["fdtd.py", "--output", str(destination)])
    with pytest.raises(FileExistsError):
        fdtd.main()
    assert destination.read_text() == prior_evidence


def test_nonfinite_result_is_rejected_before_output_creation(tmp_path, monkeypatch):
    destination = tmp_path / "result.json"
    monkeypatch.setattr(fdtd, "run", lambda spec, settings: dict(converted_power=np.nan))
    monkeypatch.setattr(sys, "argv", ["fdtd.py", "--output", str(destination)])
    with pytest.raises(ValueError, match="JSON"):
        fdtd.main()
    assert not destination.exists()


@pytest.mark.parametrize("gap", [0.23, 0.61])
def test_empty_reference_removes_source_phase_and_recovers_bounding_face_jones(
        settings, monkeypatch, gap):
    """Propagate known face fields to monitors, then recover the original matrices."""
    spec = fdtd.device("fin")
    settings.update(gap=gap, wavelength=1.17)
    k = 2 * np.pi / settings["wavelength"]
    height = spec["height"]
    theta, delta = 0.37, 1.29
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    r = 0.13j * np.eye(2)
    t = np.sqrt(1 - 0.13**2) * np.exp(0.41j) * rotation @ np.diag(
        [np.exp(0.5j * delta), np.exp(-0.5j * delta)]) @ rotation.T
    source_amplitudes = [1.7 * np.exp(0.83j), 0.63 * np.exp(-0.47j)]
    tokens = [object(), object()]
    calls = []

    def magnetic(electric):
        return np.array([-electric[1], electric[0]])

    def synthetic_column(specification, parameters, polarization, *, empty=False, minus_flux=None):
        assert specification == spec
        assert parameters == settings
        j = polarization
        calls.append((j, empty))
        incident = source_amplitudes[j]
        basis = np.eye(2)[:, j]
        e_front_incident = incident * np.exp(-1j * k * gap) * basis
        e_back_empty = incident * np.exp(1j * k * (height + gap)) * basis
        incident_flux = abs(incident)**2 * np.prod(spec["period"]) / 2
        if empty:
            assert minus_flux is None
            fields = [np.r_[e_front_incident, magnetic(e_front_incident)],
                      np.r_[e_back_empty, magnetic(e_back_empty)]]
            flux = [incident_flux, incident_flux]
        else:
            assert minus_flux is tokens[j]
            reflected = incident * np.exp(1j * k * gap) * r[:, j]
            transmitted = incident * np.exp(1j * k * gap) * t[:, j]
            fields = [np.r_[e_front_incident + reflected,
                            magnetic(e_front_incident) - magnetic(reflected)],
                      np.r_[transmitted, magnetic(transmitted)]]
            flux = [-incident_flux * np.linalg.norm(r[:, j])**2,
                    incident_flux * np.linalg.norm(t[:, j])**2]
        return dict(fields=np.array(fields), flux=np.array(flux),
                    reflection_flux_data=tokens[j] if empty else None,
                    seconds=0, time=80, steps=6400, dt=0.0125,
                    nominal_cell=[*spec["period"], 3.25],
                    monitor_z=[-height / 2 - gap, height / 2 + gap],
                    source_z=-height / 2 - gap - 0.2)

    monkeypatch.setattr(fdtd, "simulate_column", synthetic_column)
    result = fdtd.run(spec, settings)
    assert calls == [(0, True), (0, False), (1, True), (1, False)]
    np.testing.assert_allclose(fdtd.decode(result["reflection"]), r, atol=2e-15)
    np.testing.assert_allclose(fdtd.decode(result["transmission"]), t, atol=2e-15)
    assert result["flux_matrix_defect"] < 2e-15
    assert result["flux_vs_amplitude_error"] < 2e-15
    expected_conversion = (1 - 0.13**2) * np.sin(delta / 2)**2
    assert result["converted_power"] == pytest.approx(expected_conversion, abs=2e-15)
