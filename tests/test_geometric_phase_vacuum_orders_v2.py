"""No-simulation tests for explicit vacuum-calibration PML design inputs."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


TOPIC = Path(__file__).resolve().parents[1]/"notebooks/geometric_phase"
spec = importlib.util.spec_from_file_location("vacuum_order_v2", TOPIC/"campaigns/convergence_vacuum_orders_v2.py")
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


@pytest.mark.parametrize("value", [0., 1., -1e-15, np.nan, np.inf, True])
def test_invalid_pml_reflection_rejected(value):
    with pytest.raises(ValueError, match="strictly between"):
        calibration.validate_pml_reflection(value)


@pytest.mark.parametrize("value", [1e-15, 1e-30, 1e-45])
def test_pml_reflection_is_passed_unchanged_and_saved_settings_not_mutated(value):
    calls = []
    fake_mp = SimpleNamespace(Z="z", PML=lambda thickness, **kwargs: calls.append((thickness, kwargs)) or "layer")
    settings = dict(pml=2., pml_reflection=value)
    assert calibration.boundary_layers(fake_mp, settings) == ["layer"]
    assert calls == [(2., {"direction": "z", "R_asymptotic": value})]
    assert settings == dict(pml=2., pml_reflection=value)


def test_v2_keeps_independent_predicted_yee_transfer():
    z = np.array([-.815, -1.015, -1.215, .815, 1.015, 1.215])
    k0, kx, dx, dt = 2*np.pi, 4*np.pi/2.2, .025, .0125
    kappa = calibration.vacuum_kz(k0, kx, 0., dx, dt)
    values = np.exp(1j*kappa*z)[:, None]*np.array([1.+.2j, 0., 0., .6])
    result = calibration.transfer_analysis(values, z, kappa, np.sqrt(k0*k0-kx*kx))
    assert result["max_discrete_relative_vector_error"] < 2e-15
    assert result["max_continuum_relative_vector_error"] > 2e-4
