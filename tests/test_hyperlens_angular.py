"""Independent Fourier, Maxwell, and source controls for angular channels.

An off-center cylindrical Green function supplies a physical reference that
does not use the modal propagator. Quadrature, Cartesian-vector rotations,
and stress integrals independently check the Fourier and flux conventions.
"""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import hankel1, ive


_DIRECTORY = Path(__file__).resolve().parents[1] / "notebooks" / "hyperlens"
sys.path.insert(0, str(_DIRECTORY))
_SPEC = importlib.util.spec_from_file_location("_hyperlens_angular", _DIRECTORY / "angular.py")
angular = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = angular
try:
    _SPEC.loader.exec_module(angular)
finally:
    sys.path.pop(0)
K0 = 2.0 * np.pi


def _angles(count):
    return 2.0 * np.pi * np.arange(count) / count


def _smooth_boundary(phi):
    return np.exp(0.7 * np.cos(phi) - 0.2 * np.sin(phi)
                  + 0.3j * np.cos(2.0 * phi))


def _green_fields(r, phi, source_radius, source_angle):
    """Direct H0(k distance) and Maxwell fields from its analytic gradient."""
    r = np.asarray(r)[:, None]
    delta = np.asarray(phi)[None, :] - source_angle
    distance = np.sqrt(r**2 + source_radius**2
                       - 2.0 * r * source_radius * np.cos(delta))
    h = hankel1(0, K0 * distance)
    h1 = hankel1(1, K0 * distance)
    er = -1j * source_radius * np.sin(delta) * h1 / distance
    ephi = 1j * (r - source_radius * np.cos(delta)) * h1 / distance
    return h, er, ephi


def _cartesian(er, ephi, phi):
    return (er * np.cos(phi) - ephi * np.sin(phi),
            er * np.sin(phi) + ephi * np.cos(phi))


def test_projected_coefficients_match_adaptive_quadrature():
    maximum = 6
    orders = angular.angular_orders(maximum)
    coefficient = angular.project_uniform(_smooth_boundary(_angles(127)), maximum)
    reference = []
    for m in orders:
        integrand = lambda phi: _smooth_boundary(phi) * np.exp(-1j * m * phi)
        real = quad(lambda phi: integrand(phi).real, 0.0, 2.0 * np.pi,
                    epsabs=1e-12, epsrel=1e-12)[0]
        imag = quad(lambda phi: integrand(phi).imag, 0.0, 2.0 * np.pi,
                    epsabs=1e-12, epsrel=1e-12)[0]
        reference.append((real + 1j * imag) / (2.0 * np.pi))
    np.testing.assert_allclose(coefficient, reference, rtol=2e-12, atol=2e-14)


@pytest.mark.parametrize("m", [-7, 0, 7])
def test_single_angular_character_has_correct_signed_index(m):
    phi = _angles(31)
    orders = angular.angular_orders(8)
    coefficient = angular.project_uniform(np.exp(1j * m * phi), 8)
    reference = np.zeros(len(orders), dtype=complex)
    reference[np.flatnonzero(orders == m)[0]] = 1.0
    np.testing.assert_allclose(coefficient, reference, rtol=0, atol=2e-15)


def test_band_limited_round_trip_and_parseval():
    phi = _angles(37)
    known_orders = np.array([-7, -3, 0, 2, 8])
    weights = np.array([0.3 + 0.2j, -0.7j, 1.2, 0.5 - 0.8j, -0.2])
    boundary = np.sum(weights[:, None] * np.exp(1j * known_orders[:, None] * phi), axis=0)
    coefficient = angular.project_uniform(boundary, 8)
    recovered = angular.reconstruct(coefficient, angular.angular_orders(8), phi)
    np.testing.assert_allclose(recovered, boundary, rtol=3e-14, atol=3e-14)
    np.testing.assert_allclose(np.mean(abs(boundary)**2), np.sum(abs(coefficient)**2),
                               rtol=2e-15, atol=0)


def test_active_rotation_matches_projection_of_shifted_physical_boundary():
    phi, angle, maximum = _angles(127), 0.731, 8
    coefficient = angular.project_uniform(_smooth_boundary(phi), maximum)
    rotated = angular.rotate_coefficients(coefficient, angular.angular_orders(maximum), angle)
    independent = angular.project_uniform(_smooth_boundary(phi - angle), maximum)
    np.testing.assert_allclose(rotated, independent, rtol=2e-12, atol=2e-14)


@pytest.mark.parametrize("center", [0.41, 1.07])
def test_angular_sampling_and_harmonic_cutoff_refine_independently(center):
    concentration = 18.0
    profile = lambda phi: np.exp(concentration * (np.cos(phi - center) - 1.0))
    orders = angular.angular_orders(8)
    exact_coefficients = ive(abs(orders), concentration) * np.exp(-1j * orders * center)
    sampling_errors = []
    for count in (21, 29, 41):
        coefficients = angular.project_uniform(profile(_angles(count)), 8)
        sampling_errors.append(np.max(abs(coefficients - exact_coefficients)))
    assert sampling_errors[1] < sampling_errors[0] / 50
    assert sampling_errors[2] < sampling_errors[1] / 100
    assert sampling_errors[-1] < 1e-11

    evaluation_phi = _angles(1001) + 0.001
    cutoff_errors = []
    for maximum in (4, 8, 16, 24):
        coefficients = angular.project_uniform(profile(_angles(257)), maximum)
        field = angular.reconstruct(coefficients, angular.angular_orders(maximum), evaluation_phi)
        cutoff_errors.append(np.max(abs(field - profile(evaluation_phi))))
    assert np.all(np.diff(cutoff_errors) < 0)
    assert cutoff_errors[1] < cutoff_errors[0] / 3
    assert cutoff_errors[2] < cutoff_errors[1] / 100
    assert cutoff_errors[3] < cutoff_errors[2] / 1000
    assert cutoff_errors[-1] < 1e-7


@pytest.mark.parametrize("source_radius", [0.15, 0.32])
def test_propagation_matches_off_center_green_function_and_its_gradient(source_radius):
    radius, source_angle, maximum = 0.8, 0.37, 36
    sample_phi = _angles(257)
    boundary = _green_fields([radius], sample_phi, source_radius, source_angle)[0][0]
    coefficient = angular.project_uniform(boundary, maximum)
    phi = _angles(139) + 0.013
    r = np.array([radius, 0.93, 1.4, 2.2])
    actual = angular.exterior_fields(r, phi, coefficient, angular.angular_orders(maximum), K0, radius)
    expected = _green_fields(r, phi, source_radius, source_angle)
    for field, reference in zip(actual, expected):
        np.testing.assert_allclose(field, reference, rtol=4e-11, atol=4e-13)


def test_rotated_vector_field_matches_active_cartesian_rotation_of_line_source():
    radius, source_radius, source_angle = 0.8, 0.28, 0.19
    maximum, angle = 32, 0.83
    orders = angular.angular_orders(maximum)
    boundary = _green_fields([radius], _angles(257), source_radius, source_angle)[0][0]
    coefficient = angular.project_uniform(boundary, maximum)
    rotated = angular.rotate_coefficients(coefficient, orders, angle)
    phi, r = _angles(151) + 0.023, np.array([radius, 1.2, 1.9])
    hz, er, ephi = angular.exterior_fields(r, phi, rotated, orders, K0, radius)
    actual_x, actual_y = _cartesian(er, ephi, phi)

    reference_h, reference_r, reference_phi = _green_fields(
        r, phi - angle, source_radius, source_angle)
    original_x, original_y = _cartesian(reference_r, reference_phi, phi - angle)
    expected_x = np.cos(angle) * original_x - np.sin(angle) * original_y
    expected_y = np.sin(angle) * original_x + np.cos(angle) * original_y
    for actual, expected in ((hz, reference_h), (actual_x, expected_x), (actual_y, expected_y)):
        np.testing.assert_allclose(actual, expected, rtol=4e-11, atol=4e-13)


@pytest.mark.parametrize("m", [-4, 0, 3])
def test_cartesian_circular_components_have_m_plus_or_minus_one(m):
    phi = _angles(83)
    _, er, ephi = angular.exterior_fields([1.3], phi, np.array([1.0]),
                                         np.array([m]), K0, 1.0)
    ex, ey = _cartesian(er[0], ephi[0], phi)
    for component, expected_order in ((ex + 1j * ey, m + 1), (ex - 1j * ey, m - 1)):
        coefficient = angular.project_uniform(component, 8)
        orders = angular.angular_orders(8)
        selected = abs(coefficient[orders == expected_order][0])
        leakage = np.linalg.norm(coefficient[orders != expected_order])
        assert selected > 0.01
        assert leakage / selected < 2e-14


def test_integrated_poynting_and_maxwell_stress_match_spectral_flux_at_several_radii():
    orders = np.array([-8, -3, 0, 2, 7])
    coefficient = np.array([0.2j, 0.7 - 0.1j, 0.3, -0.4j, 0.8 + 0.2j])
    r = np.array([1.0, 1.4, 2.2, 4.0])
    phi = _angles(257) + 0.007
    hz, er, ephi = angular.exterior_fields(r, phi, coefficient, orders, K0, 1.0)
    radial_poynting = 0.5 * np.real(ephi * hz.conj())
    shear_stress = 0.5 * np.real(er * ephi.conj())
    direct_power = 2.0 * np.pi * r * np.mean(radial_poynting, axis=-1)
    direct_angular_flux = -2.0 * np.pi * r**2 * np.mean(shear_stress, axis=-1)
    spectral_power = angular.radial_power_spectral(coefficient, orders, K0, 1.0)
    spectral_angular_flux = angular.angular_flux_spectral(coefficient, orders, K0, 1.0)
    assert spectral_power > 0
    np.testing.assert_allclose(direct_power, spectral_power, rtol=3e-12, atol=1e-14)
    np.testing.assert_allclose(direct_angular_flux, spectral_angular_flux,
                               rtol=3e-12, atol=1e-14)


@pytest.mark.parametrize("m", [-6, 0, 6])
def test_single_helical_channel_angular_momentum_to_energy_ratio(m):
    coefficient, orders = np.array([0.7 + 0.3j]), np.array([m])
    power = angular.radial_power_spectral(coefficient, orders, K0, 1.0)
    angular_flux = angular.angular_flux_spectral(coefficient, orders, K0, 1.0)
    assert power > 0
    np.testing.assert_allclose(K0 * angular_flux / power, m, rtol=2e-15, atol=1e-15)
    r, phi = np.array([1.0, 1.8, 3.0]), _angles(71) + 0.017
    hz, er, ephi = angular.exterior_fields(r, phi, coefficient, orders, K0, 1.0)
    measured_power = np.pi * r * np.mean(np.real(ephi * hz.conj()), axis=-1)
    measured_angular_flux = -np.pi * r**2 * np.mean(np.real(er * ephi.conj()), axis=-1)
    np.testing.assert_allclose(K0 * measured_angular_flux / measured_power, m,
                               rtol=2e-13, atol=2e-14)


def test_equal_counter_rotating_channels_have_power_but_zero_net_angular_flux():
    orders = np.array([-6, 6])
    coefficient = np.array([0.5, 0.5])
    power = angular.radial_power_spectral(coefficient, orders, K0, 1.0)
    angular_flux = angular.angular_flux_spectral(coefficient, orders, K0, 1.0)
    assert power > 0
    assert abs(angular_flux) < 1e-15 * power
    phi, r = _angles(191), np.array([1.0, 1.7, 3.0])
    _, er, ephi = angular.exterior_fields(r, phi, coefficient, orders, K0, 1.0)
    direct_angular_flux = -np.pi * r**2 * np.mean(np.real(er * ephi.conj()), axis=-1)
    np.testing.assert_allclose(direct_angular_flux, 0.0, rtol=0, atol=2e-14 * power)
