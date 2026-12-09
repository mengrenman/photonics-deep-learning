"""Independent physical controls for the hyperlens series' exact exterior fields.

These tests use finite differences, quadrature, or multiprecision expressions
instead of merely recomputing the helper's closed-form identities.
"""

import importlib.util
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import quad


_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "hyperlens" / "evanescent.py"
_SPEC = importlib.util.spec_from_file_location("_hyperlens_exact_fields", _PATH)
ev = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ev
_SPEC.loader.exec_module(ev)
K0 = 2.0 * np.pi


def _differences(function, x, step, order):
    """Centered finite differences that do not use the supplied derivatives."""
    if order == 2:
        before, center, after = function(x - step), function(x), function(x + step)
        return ((after - before) / (2 * step),
                (after - 2 * center + before) / step**2)
    minus2, minus1 = function(x - 2 * step), function(x - step)
    center, plus1, plus2 = function(x), function(x + step), function(x + 2 * step)
    return ((minus2 - 8 * minus1 + 8 * plus1 - plus2) / (12 * step),
            (-minus2 + 16 * minus1 - 30 * center + 16 * plus1 - plus2)
            / (12 * step**2))


@pytest.mark.parametrize("stencil_order", [2, 4])
def test_planar_helmholtz_residual_converges(stencil_order):
    b = 1.6 * K0
    x = np.linspace(0.02, 0.45, 31)
    profile = lambda value: ev.planar_profile(value, K0, b)[0]
    value = profile(x)
    errors = []
    for step in (0.004, 0.002):
        _, second = _differences(profile, x, step, stencil_order)
        errors.append(np.max(abs(second + (K0**2 - b**2) * value))
                      / ((b**2 - K0**2) * np.max(abs(value))))
    assert errors[0] / errors[1] > (3.5 if stencil_order == 2 else 10.0)
    assert errors[-1] < (3e-5 if stencil_order == 2 else 2e-8)
    _, derivative = ev.planar_profile(x, K0, b)
    assert np.max(abs(np.imag(value.conj() * derivative))) == 0


@pytest.mark.parametrize("stencil_order", [2, 4])
def test_cylindrical_helmholtz_residual_converges_across_turning_region(stencil_order):
    m, radius = 12, 1.0
    r = np.linspace(1.04, 2.8, 71)
    profile = lambda value: ev.cylindrical_profile(value, m, K0, radius)[0]
    value = profile(r)
    errors = []
    scale = np.max((K0**2 + m**2 / r**2) * abs(value))
    for step in (0.004, 0.002):
        first, second = _differences(profile, r, step, stencil_order)
        residual = second + first / r + (K0**2 - m**2 / r**2) * value
        errors.append(np.max(abs(residual)) / scale)
    assert errors[0] / errors[1] > (3.5 if stencil_order == 2 else 10.0)
    assert errors[-1] < (4e-5 if stencil_order == 2 else 5e-8)


@pytest.mark.parametrize("m", [0, 8, 12])
def test_outgoing_power_is_positive_and_constant_through_evanescent_region(m):
    radius = 1.0
    r = np.unique(np.r_[np.linspace(radius, 4.0, 61), max(radius, m / K0)])
    value, derivative = ev.cylindrical_profile(r, m, K0, radius)
    direct_current = r * np.imag(value.conj() * derivative)
    reference = ev.cylindrical_current(m, K0, radius)
    assert reference > 0
    np.testing.assert_allclose(direct_current, reference, rtol=3e-10, atol=0)
    # For H_z and omega=k0, these are scaled total power and local power density.
    power_density = np.imag(value.conj() * derivative) / (2 * K0)
    power = 2 * np.pi * r * power_density
    np.testing.assert_allclose(power, np.pi * reference / K0, rtol=3e-10, atol=0)


def test_reversing_angular_index_preserves_radial_channel():
    r = np.linspace(1.0, 3.0, 29)
    positive = ev.cylindrical_profile(r, 9, K0, 1.0)
    negative = ev.cylindrical_profile(r, -9, K0, 1.0)
    for p, n in zip(positive, negative):
        np.testing.assert_allclose(p, n, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("m", [12, 32, 64])
def test_tiny_radiated_current_against_multiprecision(m):
    # At large m, direct double-precision Im(H* H') is ill-conditioned.
    # The reference computes the complex quotient at 70 decimal digits.
    with mp.workdps(70):
        k = mp.mpf(float(K0))
        radius = mp.mpf(1)
        h = mp.hankel1(m, k * radius)
        hp = k * (mp.hankel1(m - 1, k * radius)
                  - mp.hankel1(m + 1, k * radius)) / 2
        reference = radius * mp.im(hp / h)
        assert reference > 0
        np.testing.assert_allclose(ev.cylindrical_current(m, K0, 1.0),
                                   float(reference), rtol=2e-12, atol=0)
        np.testing.assert_allclose(ev.cylindrical_log_current(m, K0, 1.0),
                                   float(mp.log(reference)), rtol=0, atol=2e-12)


@pytest.mark.parametrize("m,radius", [(8, 0.75), (12, 1.0), (32, 3.0)])
def test_wkb_barrier_action_against_direct_quadrature(m, radius):
    turning_radius = m / K0
    reference, error = quad(lambda r: np.sqrt(max(0.0, m**2 / r**2 - K0**2)),
                            radius, turning_radius, epsabs=1e-12, epsrel=1e-12)
    assert error < 2e-10
    np.testing.assert_allclose(ev.wkb_action(m, K0, radius), reference,
                               rtol=2e-12, atol=2e-12)


def test_flat_surface_limit_at_fixed_tangential_wave_number_in_two_families():
    b = 1.6 * K0
    q = np.sqrt(b**2 - K0**2)
    height = np.linspace(0.0, 2.0 / q, 151)
    planar = np.exp(-q * height)
    last_scaled_errors = []
    for sequence in ([8, 16, 32, 64], [9, 17, 33, 65]):
        errors = []
        for m in sequence:
            radius = m / b  # Preserve the surface wave number, not m itself.
            value, _ = ev.cylindrical_profile(radius + height, m, K0, radius)
            errors.append(np.max(abs(value - planar)))
        errors = np.asarray(errors)
        assert np.all(errors[:-1] / errors[1:] > 1.7)
        assert errors[-1] < 0.012
        last_scaled_errors.append(sequence[-1] * errors[-1])
    # Both angular-order families approach the same leading curvature correction.
    assert abs(last_scaled_errors[0] / last_scaled_errors[1] - 1) < 0.01


def test_te01_eigenvalue_against_independent_cross_multiplied_equation():
    mode = ev.solve_te01()
    assert mode.kout < mode.beta < mode.kcore
    with mp.workdps(60):
        V = mp.mpf(float(mode.V))

        def matching(u):
            w = mp.sqrt(V**2 - u**2)
            return (w * mp.besselj(1, u) * mp.besselk(0, w)
                    + u * mp.besselj(0, u) * mp.besselk(1, w))

        u = mp.findroot(matching, (mp.mpf("2.5"), mp.mpf("3.7")))
        beta = mp.sqrt(mp.mpf(float(mode.kcore))**2 - (u / mode.a)**2)
        np.testing.assert_allclose(mode.u, float(u), rtol=3e-13, atol=0)
        np.testing.assert_allclose(mode.beta, float(beta), rtol=3e-13, atol=0)


def test_te01_satisfies_vector_interface_conditions_and_carries_axial_power():
    mode = ev.solve_te01()
    core = mode.fields(np.array([mode.a]), side="core")
    clad = mode.fields(np.array([mode.a]), side="cladding")
    for interior, exterior in zip(core, clad):
        np.testing.assert_allclose(interior, exterior, rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(core[0], 1.0, rtol=0, atol=1e-14)
    r = np.r_[np.linspace(0.01 * mode.a, 0.99 * mode.a, 25),
              np.linspace(1.01 * mode.a, 3 * mode.a, 35)]
    assert np.max(abs(mode.radial_flux(r))) < 1e-14
    assert np.all(mode.axial_flux(r) > 0)


@pytest.mark.parametrize("region", ["core", "cladding"])
def test_te01_independent_faraday_curl_residual(region):
    mode = ev.solve_te01()
    bounds = (0.1 * mode.a, 0.8 * mode.a) if region == "core" else (1.2 * mode.a, 2.3 * mode.a)
    r = np.linspace(*bounds, 25)
    electric = lambda value: mode.fields(value, side=region)[1]
    derivative, _ = _differences(electric, r, 1e-4, 4)
    h, e, _ = mode.fields(r, side=region)
    residual = derivative + e / r - 1j * mode.k0 * h
    assert np.max(abs(residual)) / np.max(abs(mode.k0 * h)) < 2e-10


def test_fiber_cladding_profile_against_multiprecision():
    mode = ev.solve_te01()
    r = mode.a * np.array([1.0, 1.2, 2.0, 5.0])
    value, derivative = mode.profile(r, side="cladding")
    with mp.workdps(50):
        q, a = mp.mpf(float(mode.q)), mp.mpf(float(mode.a))
        denominator = mp.besselk(0, q * a)
        reference = np.array([float(mp.besselk(0, q * float(x)) / denominator) for x in r])
        d_reference = np.array([float(-q * mp.besselk(1, q * float(x)) / denominator) for x in r])
    np.testing.assert_allclose(value, reference, rtol=2e-13, atol=0)
    np.testing.assert_allclose(derivative, d_reference, rtol=2e-13, atol=0)
