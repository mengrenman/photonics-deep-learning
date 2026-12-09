"""Independent finite-annulus controls for the effective-medium notebook.

The references combine arbitrary-precision Bessel fundamental matrices,
radial-coordinate integration, Maxwell residuals, and physical loss integrals.
They validate the parameters exercised here, not arbitrary constitutive data
or arbitrarily high angular orders.
"""

import importlib.util
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import quad, simpson, solve_ivp
from scipy.special import hankel1, h1vp, jv, jvp


_DIRECTORY = Path(__file__).resolve().parents[1] / "notebooks" / "hyperlens"
sys.path.insert(0, str(_DIRECTORY))
_SPEC = importlib.util.spec_from_file_location("_hyperlens_finite_shell", _DIRECTORY / "hyperlens.py")
shell = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = shell
try:
    _SPEC.loader.exec_module(shell)
finally:
    sys.path.pop(0)

K0 = 2.0 * np.pi
A, B = 0.75, 1.4


def _mp_reference(m, eps_r, eps_phi, radii, source=0.7 - 0.2j,
                  *, a=A, b=B, k0=K0, dps=90, as_mpmath=False):
    """Build an independent Bessel solution with explicitly chosen precision.

    Each basis column is normalized at the outer boundary. This removes the
    enormous J/Y column scale disparity of an opaque high-order elliptic shell.
    """
    with mp.workdps(dps):
        order = abs(int(m))
        k, a, b = map(mp.mpf, (float(k0), float(a), float(b)))
        er, ep = mp.mpc(complex(eps_r)), mp.mpc(complex(eps_phi))
        nu = mp.sqrt(order**2 * ep / er)
        radial_k = k * mp.sqrt(ep)
        use_second_j = abs(mp.sin(mp.pi * nu)) > mp.mpf("1e-20")

        def raw_fundamental(radius):
            z = radial_k * radius
            first = mp.besselj(nu, z)
            dfirst = (mp.besselj(nu - 1, z) - mp.besselj(nu + 1, z)) / 2
            if use_second_j:
                second = mp.besselj(-nu, z)
                dsecond = (mp.besselj(-nu - 1, z) - mp.besselj(-nu + 1, z)) / 2
            else:
                second = mp.bessely(nu, z)
                dsecond = (mp.bessely(nu - 1, z) - mp.bessely(nu + 1, z)) / 2
            scale = radius * radial_k / ep
            return mp.matrix([[first, second], [scale * dfirst, scale * dsecond]])

        outer_basis = raw_fundamental(b)
        column_scales = [outer_basis[0, j] if outer_basis[0, j] != 0 else outer_basis[1, j]
                         for j in range(2)]

        def fundamental(radius):
            raw = raw_fundamental(radius)
            return mp.matrix([[raw[i, j] / column_scales[j] for j in range(2)]
                              for i in range(2)])

        hb = mp.hankel1(order, k * b)
        dhb = k * (mp.hankel1(order - 1, k * b)
                    - mp.hankel1(order + 1, k * b)) / 2
        coefficients = mp.lu_solve(fundamental(b), mp.matrix([1, b * dhb / hb]))
        profiles = [fundamental(mp.mpf(float(r))) * coefficients for r in radii]
        inner = fundamental(a) * coefficients
        ja = mp.besselj(order, k * a)
        qja = a * k * (mp.besselj(order - 1, k * a)
                       - mp.besselj(order + 1, k * a)) / 2
        ha = mp.hankel1(order, k * a)
        source_mp = mp.mpc(complex(source))
        amplitude = (2j / mp.pi) * source_mp / (ja * inner[1] - qja * inner[0])
        regular = (amplitude * inner[0] - source_mp * ha) / ja
        if as_mpmath:
            return ([value[0] for value in profiles], [value[1] for value in profiles],
                    amplitude, regular)
        h = np.array([complex(value[0]) for value in profiles])
        q = np.array([complex(value[1]) for value in profiles])
        return h, q, complex(amplitude), complex(regular)


def _fourth_differences(function, r, step):
    before2, before = function(r - 2 * step), function(r - step)
    center, after, after2 = function(r), function(r + step), function(r + 2 * step)
    first = (before2 - 8 * before + 8 * after - after2) / (12 * step)
    second = (-before2 + 16 * before - 30 * center + 16 * after - after2) / (12 * step**2)
    return first, second


@pytest.mark.parametrize("m,eps_r,eps_phi", [
    (0, -2.0, 3.0),
    (5, -2.0, 3.0),
    (12, -2.0, 3.0),
    (20, -2.0, 3.0),
    (40, -2.0, 3.0),
    (5, -2.0 + 0.08j, 3.0 + 0.03j),
    (20, -2.0 + 0.08j, 3.0 + 0.03j),
    (5, 2.2 + 0.04j, 3.1 + 0.03j),
    (4, 2.25 + 0.03j, 2.25 + 0.03j),
])
def test_shell_and_matched_source_against_multiprecision_bessel_basis(m, eps_r, eps_phi):
    r = np.linspace(A, B, 9)
    mode = shell.solve_shell_mode(m, K0, A, B, eps_r, eps_phi,
                                 rtol=2e-12, atol=2e-14, max_step=0.01)
    h, q = mode.profile(r)
    reference_h, reference_q, reference_c, reference_b = _mp_reference(m, eps_r, eps_phi, r)
    source_c, source_b = mode.source_coefficients(0.7 - 0.2j)
    np.testing.assert_allclose(h, reference_h, rtol=4e-9, atol=2e-10)
    np.testing.assert_allclose(q, reference_q, rtol=4e-9, atol=2e-9)
    np.testing.assert_allclose(source_c, reference_c, rtol=4e-9, atol=2e-10)
    np.testing.assert_allclose(source_b, reference_b, rtol=4e-9, atol=2e-10)


@pytest.mark.parametrize("m,eps_r,eps_phi", [
    (48, 1.0, 2.0),
    (96, 1.0, 2.0),
    (73, -1.0, 2.0),
    (96, -1.0, 2.0),
    (85, -20.0, 1.0),
    (96, -20.0, 1.0),
    (96, -1.0 + 0.03j, 2.0 + 0.03j),
])
def test_notebook_high_order_channels_against_precision_converged_bessel_reference(
        m, eps_r, eps_phi):
    a, b = 1.0, 3.0
    radii = np.array([a, 1.17, 1.6, 2.3, b])
    source = jv(m, K0 * 0.85) * np.exp(-1j * m * 0.13)
    lower = _mp_reference(m, eps_r, eps_phi, radii, source,
                          a=a, b=b, dps=150, as_mpmath=True)
    higher = _mp_reference(m, eps_r, eps_phi, radii, source,
                           a=a, b=b, dps=190, as_mpmath=True)
    with mp.workdps(200):
        lower_values = lower[0] + lower[1] + [lower[2], lower[2] * lower[0][0],
                                             lower[2] * lower[1][0]]
        higher_values = higher[0] + higher[1] + [higher[2], higher[2] * higher[0][0],
                                                higher[2] * higher[1][0]]
        for estimate, reference in zip(lower_values, higher_values):
            assert abs(estimate - reference) / max(abs(reference), mp.mpf("1e-250")) < mp.mpf("1e-80")
    reference_h = np.array([complex(value) for value in higher[0]])
    reference_q = np.array([complex(value) for value in higher[1]])
    reference_c = complex(higher[2])
    reference_inner = np.array([complex(higher[2] * higher[0][0]),
                                complex(higher[2] * higher[1][0])])
    mode = shell.solve_shell_mode(m, K0, a, b, eps_r, eps_phi,
                                 rtol=2e-12, atol=2e-14, max_step=0.002)
    h, q = mode.profile(radii)
    amplitude, _ = mode.source_coefficients(source)
    np.testing.assert_allclose(h, reference_h, rtol=5e-8, atol=5e-11)
    np.testing.assert_allclose(q, reference_q, rtol=5e-8, atol=5e-9)
    np.testing.assert_allclose(amplitude, reference_c, rtol=5e-8, atol=0)
    np.testing.assert_allclose(amplitude * np.array([mode.h_inner, mode.q_inner]),
                               reference_inner, rtol=5e-8, atol=0)


@pytest.mark.parametrize("m", [0, 3, 6])
def test_vacuum_annulus_reduces_to_normalized_hankel_and_unscattered_source(m):
    mode = shell.solve_shell_mode(m, K0, A, B, 1.0, 1.0,
                                 rtol=2e-12, atol=2e-14, max_step=0.01)
    r = np.array([A, 0.91, B, 1.8, 2.3])
    h, q = mode.profile(r)
    expected_h = hankel1(m, K0 * r) / hankel1(m, K0 * B)
    expected_q = r * K0 * h1vp(m, K0 * r) / hankel1(m, K0 * B)
    np.testing.assert_allclose(h, expected_h, rtol=3e-11, atol=3e-12)
    np.testing.assert_allclose(q, expected_q, rtol=3e-11, atol=3e-12)
    np.testing.assert_allclose(h * mode.transfer_dirichlet,
                               hankel1(m, K0 * r) / hankel1(m, K0 * A),
                               rtol=3e-11, atol=3e-12)
    amplitude, regular = mode.source_coefficients(0.7 - 0.2j)
    np.testing.assert_allclose(amplitude, (0.7 - 0.2j) * hankel1(m, K0 * B),
                               rtol=3e-11, atol=3e-12)
    assert abs(regular) < 1e-9


def test_vacuum_reduction_reconstructs_off_center_line_source():
    source_radius, source_angle = 0.16, 0.39
    r, phi = np.array([A, 1.0, B, 2.1]), np.linspace(-np.pi, np.pi, 73, endpoint=False)
    reconstructed = np.zeros((len(r), len(phi)), dtype=complex)
    for m in range(-12, 13):
        order = abs(m)
        source = jv(order, K0 * source_radius) * np.exp(-1j * m * source_angle)
        mode = shell.solve_shell_mode(m, K0, A, B, 1.0, 1.0,
                                     rtol=1e-11, atol=1e-13, max_step=0.02)
        amplitude, _ = mode.source_coefficients(source)
        h, _ = mode.profile(r)
        reconstructed += amplitude * h[:, None] * np.exp(1j * m * phi)[None, :]
    distance = np.sqrt(r[:, None]**2 + source_radius**2
                       - 2 * r[:, None] * source_radius * np.cos(phi - source_angle))
    np.testing.assert_allclose(reconstructed, hankel1(0, K0 * distance),
                               rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("eps_r,eps_phi", [(-2.0, 3.0), (-2.0 + 0.08j, 3.0 + 0.03j)])
def test_anisotropic_radial_equation_and_maxwell_curl_residuals(eps_r, eps_phi):
    m = 7
    mode = shell.solve_shell_mode(m, K0, A, B, eps_r, eps_phi,
                                 rtol=2e-12, atol=2e-14, max_step=0.005)
    r = np.linspace(A + 0.08, B - 0.08, 29)
    h, q = mode.profile(r)
    first, second = _fourth_differences(lambda x: mode.profile(x)[0], r, 5e-4)
    residual = second + first / r + (eps_phi * K0**2 - eps_phi / eps_r * m**2 / r**2) * h
    scale = np.max((abs(eps_phi) * K0**2 + abs(eps_phi / eps_r) * m**2 / r**2) * abs(h))
    assert np.max(abs(residual)) / scale < 2e-7
    np.testing.assert_allclose(q, r * first / eps_phi, rtol=2e-7, atol=2e-8)
    _, er, ephi = mode.fields(r)
    derivative, _ = _fourth_differences(lambda x: mode.fields(x)[2], r, 5e-4)
    curl = derivative + ephi / r - 1j * m * er / r - 1j * K0 * h
    assert np.max(abs(curl)) / np.max(abs(K0 * h)) < 2e-8
    np.testing.assert_allclose(first, 1j * K0 * eps_phi * ephi, rtol=2e-7, atol=2e-8)


@pytest.mark.parametrize("m", [0, 5, 12])
def test_matched_source_preserves_both_interface_traces(m):
    eps_r, eps_phi, source = -2.0 + 0.08j, 3.0 + 0.03j, 0.7 - 0.2j
    mode = shell.solve_shell_mode(m, K0, A, B, eps_r, eps_phi,
                                 rtol=2e-12, atol=2e-14)
    amplitude, regular = mode.source_coefficients(source)
    h_core = source * hankel1(m, K0 * A) + regular * jv(m, K0 * A)
    q_core = A * K0 * (source * h1vp(m, K0 * A) + regular * jvp(m, K0 * A))
    np.testing.assert_allclose(amplitude * mode.h_inner, h_core, rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(amplitude * mode.q_inner, q_core, rtol=2e-9, atol=2e-9)
    inner_h, inner_er, inner_ephi = mode.fields(A)
    np.testing.assert_allclose(amplitude * inner_h, h_core, rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(amplitude * inner_ephi, -1j * q_core / (K0 * A),
                               rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(eps_r * amplitude * inner_er, -m * h_core / (K0 * A),
                               rtol=2e-9, atol=2e-9)
    h_shell, er_shell, ephi_shell = mode.fields(B, side="shell")
    h_outer, er_outer, ephi_outer = mode.fields(B, side="exterior")
    np.testing.assert_allclose(h_shell, h_outer, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(ephi_shell, ephi_outer, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(eps_r * er_shell, er_outer, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("m,eps_r,eps_phi", [
    (0, -2.0 + 0.08j, 3.0 + 0.03j),
    (5, -2.0 + 0.08j, 3.0 + 0.03j),
    (12, -2.0 + 0.08j, 3.0 + 0.03j),
    (5, 2.2 + 0.04j, 3.1 + 0.03j),
])
def test_net_input_power_equals_independent_joule_loss_integral(m, eps_r, eps_phi):
    mode = shell.solve_shell_mode(m, K0, A, B, eps_r, eps_phi,
                                 rtol=2e-12, atol=2e-14, max_step=0.01)

    def dissipated_power_per_radius(r):
        _, er, ephi = mode.fields(r)
        return np.pi * K0 * r * (eps_r.imag * abs(er)**2 + eps_phi.imag * abs(ephi)**2)

    absorption, error = quad(dissipated_power_per_radius, A, B,
                             epsabs=1e-10, epsrel=1e-10)
    input_power = np.pi / K0 * np.imag(np.conj(mode.h_inner) * mode.q_inner)
    output_power = np.pi / K0 * mode.outer_current
    assert absorption > 0
    assert output_power > 0
    assert error < 1e-8 * max(1.0, absorption)
    np.testing.assert_allclose(input_power - output_power, absorption,
                               rtol=3e-9, atol=3e-10)
    quadrature_errors = []
    for count in (33, 65, 129):
        r = np.linspace(A, B, count)
        estimate = simpson(dissipated_power_per_radius(r), x=r)
        quadrature_errors.append(abs(estimate - absorption) / max(1.0, absorption))
    assert np.all(np.asarray(quadrature_errors[:-1]) / quadrature_errors[1:] > 10)
    assert quadrature_errors[-1] < 1e-6
    source = 0.7 - 0.2j
    amplitude, regular = mode.source_coefficients(source)
    # Source work includes the reflected regular solution at fixed singular drive.
    source_work = 2.0 / K0 * (abs(source)**2 + np.real(source * np.conj(regular)))
    np.testing.assert_allclose(source_work - abs(amplitude)**2 * output_power,
                               abs(amplitude)**2 * absorption, rtol=3e-8, atol=3e-9)


@pytest.mark.parametrize("m", [0, 7, 20, 40])
def test_lossless_hyperbolic_annulus_conserves_positive_outgoing_current(m):
    mode = shell.solve_shell_mode(m, K0, A, B, -2.0, 3.0,
                                 rtol=2e-12, atol=2e-14, max_step=0.01)
    h, q = mode.profile(np.linspace(A, B, 61))
    current = np.imag(h.conj() * q)
    assert mode.outer_current > 0
    np.testing.assert_allclose(current, mode.outer_current, rtol=5e-9, atol=0)


def test_reversing_order_preserves_radial_solution_and_reverses_radial_electric_field():
    plus = shell.solve_shell_mode(7, K0, A, B, -2.0 + 0.08j, 3.0 + 0.03j)
    minus = shell.solve_shell_mode(-7, K0, A, B, -2.0 + 0.08j, 3.0 + 0.03j)
    r = np.linspace(A, B, 11)
    positive, negative = plus.fields(r), minus.fields(r)
    for index, sign in ((0, 1), (1, -1), (2, 1)):
        np.testing.assert_allclose(positive[index], sign * negative[index], rtol=0, atol=0)
    np.testing.assert_allclose(plus.source_coefficients(1.0), minus.source_coefficients(1.0),
                               rtol=0, atol=0)


def test_axisymmetric_channel_is_independent_of_radial_permittivity():
    hyperbolic = shell.solve_shell_mode(0, K0, A, B, -2.0, 3.0)
    elliptic = shell.solve_shell_mode(0, K0, A, B, 2.0, 3.0)
    r = np.linspace(A, B, 17)
    for expected, actual in zip(hyperbolic.profile(r), elliptic.profile(r)):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
    assert np.max(abs(hyperbolic.fields(r)[1])) == 0


@pytest.mark.parametrize("eps_r,eps_phi", [(-2.0, 3.0), (-2.0 + 0.08j, 3.0 + 0.03j)])
def test_independent_radial_coordinate_rk45_and_tolerance_refinement(eps_r, eps_phi):
    m, radii = 12, np.linspace(A, B, 13)
    expected_h, expected_q, _, _ = _mp_reference(m, eps_r, eps_phi, radii)
    reference = np.stack([expected_h, expected_q])
    reference_scale = np.max(abs(reference), axis=1)[:, None]
    errors = []
    for tolerance in (1e-5, 1e-9):
        mode = shell.solve_shell_mode(m, K0, A, B, eps_r, eps_phi,
                                     rtol=tolerance, atol=tolerance * 0.01, max_step=0.3)
        values = np.stack(mode.profile(radii))
        errors.append(np.max(abs(values - reference) / reference_scale))
    assert errors[1] < errors[0] / 100
    assert errors[1] < 2e-8

    def radial_equations(r, state):
        h, q = state
        return [eps_phi * q / r, (m**2 / (eps_r * r) - K0**2 * r) * h]

    qb = B * K0 * h1vp(m, K0 * B) / hankel1(m, K0 * B)
    independent = solve_ivp(radial_equations, (B, A), [1.0 + 0j, qb],
                             method="RK45", rtol=2e-11, atol=2e-13,
                             dense_output=True, max_step=0.01)
    assert independent.success
    np.testing.assert_allclose(independent.sol(radii), reference, rtol=3e-8, atol=3e-9)
