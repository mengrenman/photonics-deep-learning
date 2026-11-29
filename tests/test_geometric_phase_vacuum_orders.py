"""Pure synthetic vacuum-transfer checks; no Meep simulations or imports."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

TOPIC = Path(__file__).resolve().parents[1]/"notebooks/geometric_phase"
sys.path.insert(0, str(TOPIC))
import diffraction
import yee_exterior
spec = importlib.util.spec_from_file_location("vacuum_order_calibration", TOPIC/"campaigns/convergence_vacuum_orders.py")
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


@pytest.mark.parametrize("resolution", [40, 60])
@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("courant", [.35, .5])
def test_independent_yee_prediction_matches_postprocessing_formula(resolution, m, courant):
    k0, kx, dx = 2*np.pi, 2*np.pi*m/2.2, 1/resolution
    prediction = calibration.vacuum_kz(k0, kx, 0., dx, courant*dx)
    np.testing.assert_allclose(prediction, yee_exterior.vacuum_kz(k0, kx, 0., dx, courant*dx), rtol=2e-15)


@pytest.mark.parametrize("parameters", [(2*np.pi, 7., 0., .025, .0125),
                                        (2*np.pi, 0., 0., 0., .0125),
                                        (2*np.pi, 0., 0., .025, np.nan),
                                        (2*np.pi, 0., 0., .025, .5),
                                        (2*np.pi, 200., 0., .025, .0125)])
def test_invalid_evanescent_or_aliased_branch_rejected(parameters):
    with pytest.raises(ValueError):
        calibration.vacuum_kz(*parameters)


def test_fine_grid_limit_is_continuum_vacuum():
    k0, kx, ky, dx = 2*np.pi, 2., 1., 1e-6
    assert calibration.vacuum_kz(k0, kx, ky, dx, .5*dx) == pytest.approx(np.sqrt(k0*k0-kx*kx-ky*ky), rel=1e-11)


def test_prescribed_transfer_detects_phase_drift_without_fitting_kappa():
    z = np.array([-.815, -1.015, -1.215, .815, 1.015, 1.215])
    kappa, continuum = 2.7, 2.69
    amplitude = np.array([1+.2j, 0., 0., -.5j])
    values = np.exp(1j*kappa*z)[:, None]*amplitude
    result = calibration.transfer_analysis(values, z, kappa, continuum)
    assert result["max_discrete_relative_vector_error"] < 2e-15
    assert result["max_continuum_relative_vector_error"] > .02
    assert result["component_mask"] == [True, False, False, True]
    assert result["fixed_k_forward_backward_fit"]["backward_to_forward_norm"] < 1e-15
    assert result["discrete_transfer_target_passed"]
    assert not result["continuum_transfer_target_passed"]


def test_fixed_k_backward_fit_identifies_synthetic_counterpropagation():
    z, k = np.array([-.2, 0., .2]), 3.
    forward = np.array([1., 0., 0., 2j])
    backward = .01*forward
    values = np.exp(1j*k*z)[:, None]*forward+np.exp(-1j*k*z)[:, None]*backward
    result = calibration.transfer_analysis(values, z, k, k)
    fit = result["fixed_k_forward_backward_fit"]
    assert fit["backward_to_forward_norm"] == pytest.approx(.01, abs=2e-15)
    assert fit["relative_residual"] < 1e-15


@pytest.mark.parametrize("bad_values,z", [(np.zeros((3, 4)), [-1., 0., 1.]),
                                         (np.ones((3, 4)), [0., 0., 1.]),
                                         (np.ones((2, 4)), [0., 1.])])
def test_weak_or_degenerate_transfer_data_is_rejected(bad_values, z):
    with pytest.raises(ValueError):
        calibration.transfer_analysis(bad_values, z, 3., 3.)


def test_channel_axes_leakage_and_same_side_interpolation_are_distinct():
    orders = diffraction.propagating_orders([2.2, .55])
    z = np.array([[-.815, .815], [-1.015, 1.015], [-1.215, 1.215]])
    coefficients = np.zeros((3, 2, 5, 4, 2), complex)
    for j in (0, 1):
        for i, order in enumerate(orders):
            if abs(order.mx) != 2:
                continue
            k = calibration.vacuum_kz(order.k0, order.kx, 0., .025, .0125)
            amplitude = np.array([1., 0., 0., 2j]) if j == 0 else np.array([0., 3., -1j, 0.])
            coefficients[:, :, i, :, j] = np.exp(1j*k*z)[:, :, None]*amplitude
    # Model a different collocation transfer on the opposite side of the slab.
    coefficients[:, 1] *= np.exp(.001j)
    result = calibration.analyze_checkpoint(coefficients, np.ones((3, 2, 2)), z, orders, 2, 40, .0125)
    assert all(row["passed"] for row in result["undesired_orders"])
    assert len(result["transfer_predictions"]) == 4
    for row in result["transfer_predictions"]:
        assert row["groups"]["front_planes"]["max_discrete_relative_vector_error"] < 3e-15
        assert row["groups"]["back_planes"]["max_discrete_relative_vector_error"] < 3e-15
        assert row["groups"]["all_planes"]["max_discrete_relative_vector_error"] > .0009
    coefficients[:, :, 2, 0, 0] = .01
    result = calibration.analyze_checkpoint(coefficients, np.ones((3, 2, 2)), z, orders, 2, 40, .0125)
    assert not result["undesired_orders"][0]["passed"]
    assert result["undesired_orders"][1]["passed"]
