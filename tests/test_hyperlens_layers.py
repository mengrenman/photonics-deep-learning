"""Independent special-function, Maxwell, and energy tests for radial layers."""

from pathlib import Path
import sys

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.special import hankel1, h1vp, jv

_DIRECTORY = Path(__file__).resolve().parents[1]/"notebooks"/"hyperlens"
sys.path.insert(0, str(_DIRECTORY))
try:
    from layers import effective_tensor, make_bilayer_stack, solve_layered_mode
    from hyperlens import solve_shell_mode
    from materials import constituents
finally:
    sys.path.pop(0)

K0 = 2*np.pi


def _mp_layer_reference(m, edges, eps, radii, source, dps=100):
    """Independent Bessel bases per layer and a two-by-two core matching solve.

    This deliberately uses arbitrary precision basis matching, with no radial
    ODE, numerical quadrature, or production matching formula.
    """
    with mp.workdps(dps):
        n, k = abs(m), mp.mpf(float(K0))
        rr = [mp.mpf(float(r)) for r in edges]
        ee = [mp.mpc(complex(e)) for e in eps]

        def basis(r, e):
            z = k*mp.sqrt(e)*r
            return mp.matrix([
                [mp.besselj(n, z), mp.bessely(n, z)],
                [z/e*(mp.besselj(n-1, z)-mp.besselj(n+1, z))/2,
                 z/e*(mp.bessely(n-1, z)-mp.bessely(n+1, z))/2]])

        z = k*rr[-1]
        y = mp.matrix([1, z*(mp.hankel1(n-1, z)-mp.hankel1(n+1, z))
                       /(2*mp.hankel1(n, z))])
        weights = [None]*len(eps)
        for i in range(len(eps)-1, -1, -1):
            weights[i] = mp.lu_solve(basis(rr[i+1], ee[i]), y)
            y = basis(rr[i], ee[i])*weights[i]
        z = k*rr[0]
        j, h = mp.besselj(n, z), mp.hankel1(n, z)
        qj = z*(mp.besselj(n-1, z)-mp.besselj(n+1, z))/2
        qh = z*(mp.hankel1(n-1, z)-mp.hankel1(n+1, z))/2
        c, b = mp.lu_solve(mp.matrix([[y[0], -j], [y[1], -qj]]),
                           mp.mpc(complex(source))*mp.matrix([h, qh]))
        result = []
        for r in radii:
            index = min(np.searchsorted(edges, r, side="right")-1, len(eps)-1)
            result.append(basis(mp.mpf(float(r)), ee[index])*weights[index])
        return (np.array([[complex(v[0]), complex(v[1])] for v in result]).T,
                complex(c), complex(b))


@pytest.mark.parametrize("m,periods,physical", [
    (0, 1, False), (7, 4, False), (0, 4, True), (12, 4, True),
    (32, 8, True), (48, 12, True),
])
@pytest.mark.parametrize("termination", ["A", "B"])
def test_layers_against_independent_multiprecision_bessel_matching(m, periods, physical, termination):
    pair = constituents() if physical else (2.3+0.04j, 4.1+0.02j)
    edges, eps = make_bilayer_stack(1, 3, periods, *pair, termination=termination)
    mode = solve_layered_mode(m, K0, edges, eps, rtol=2e-12, atol=2e-14)
    radii = np.r_[edges[0], (edges[:-1]+edges[1:])/2, edges[-1]]
    source = 2*jv(m, K0*.85)*np.cos(m*.13)
    reference, cr, br = _mp_layer_reference(m, edges, eps, radii, source, dps=120)
    state = np.asarray(mode.profile(radii))
    c, b = mode.source_coefficients(source)
    for value, expected in zip(state, reference):
        np.testing.assert_allclose(value, expected, rtol=2e-9, atol=1e-10)
    np.testing.assert_allclose(c, cr, rtol=2e-9, atol=0)
    np.testing.assert_allclose(b, br, rtol=2e-9, atol=1e-11)


@pytest.mark.parametrize("m", [0, 11, 48])
def test_vacuum_subdivision_and_source_identity(m):
    rr = np.linspace(1, 3.7, 57)
    expected = hankel1(m, K0*rr)/hankel1(m, 3*K0)
    derivative = K0*h1vp(m, K0*rr)/hankel1(m, 3*K0)
    for count in [1, 7, 32]:
        edges = np.linspace(1, 3, count+1)
        mode = solve_layered_mode(m, K0, edges, np.ones(count), rtol=2e-12, atol=2e-14)
        h, q = mode.profile(rr)
        np.testing.assert_allclose(h, expected, rtol=2e-9, atol=1e-11)
        np.testing.assert_allclose(q, rr*derivative, rtol=2e-9, atol=1e-10)
        c, b = mode.source_coefficients(.2+.3j)
        assert b == 0
        np.testing.assert_allclose(c, (.2+.3j)*hankel1(m, 3*K0), rtol=1e-14)


@pytest.mark.parametrize("m", [0, 8, 32])
def test_equal_material_subdivision_is_invariant(m):
    e = 2.4+.08j
    reference = solve_shell_mode(m, K0, 1, 3, e, e, rtol=2e-12, atol=2e-14)
    rr = np.linspace(1, 3, 47)
    for count in [1, 13, 31]:
        mode = solve_layered_mode(m, K0, np.linspace(1, 3, count+1),
                                  np.full(count, e), rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(mode.profile(rr), reference.profile(rr), rtol=2e-9, atol=2e-9)
        np.testing.assert_allclose(mode.source_coefficients(.3j), reference.source_coefficients(.3j),
                                   rtol=2e-9, atol=1e-9)


def test_interface_traces_and_signed_angular_order():
    edges, eps = make_bilayer_stack(1, 3, 7, *constituents(), fill_a=.37)
    plus = solve_layered_mode(7, K0, edges, eps)
    minus = solve_layered_mode(-7, K0, edges, eps)
    assert plus.interface_residuals().max() < 1e-12
    hi, eri, epi = plus.fields(edges, side="inner")
    ho, ero, epo = plus.fields(edges, side="outer")
    np.testing.assert_allclose(hi, ho)
    np.testing.assert_allclose(epi, epo)
    np.testing.assert_allclose(eri*plus.permittivity(edges, "inner"),
                               ero*plus.permittivity(edges, "outer"), rtol=1e-14)
    hm, erm, epm = minus.fields(edges)
    np.testing.assert_allclose(hm, ho)
    np.testing.assert_allclose(erm, -ero)
    np.testing.assert_allclose(epm, epo)
    assert plus.permittivity(1, "inner") == 1
    assert plus.permittivity(3, "outer") == 1


def test_differential_maxwell_equations_within_layers():
    edges, eps = make_bilayer_stack(1, 2, 3, *constituents())
    mode = solve_layered_mode(5, K0, edges, eps, rtol=1e-12, atol=1e-14)
    rr = (edges[1:]+edges[:-1])/2
    h, q = mode.profile(rr)
    errors = []
    for step in [4e-4, 2e-4]:
        ym2 = np.asarray(mode.profile(rr-2*step))
        ym1 = np.asarray(mode.profile(rr-step))
        yp1 = np.asarray(mode.profile(rr+step))
        yp2 = np.asarray(mode.profile(rr+2*step))
        derivative = (ym2-8*ym1+8*yp1-yp2)/(12*step)
        expected = np.asarray([eps*q/rr, (25/eps-K0*K0*rr*rr)*h/rr])
        errors.append(np.max(abs(derivative-expected))/np.max(abs(expected)))
    assert max(errors) < 3e-8


@pytest.mark.parametrize("termination", ["A", "B"])
def test_joule_integral_source_work_and_radial_energy_balance(termination):
    edges, eps = make_bilayer_stack(1, 3, 9, *constituents(), termination=termination)
    mode = solve_layered_mode(9, K0, edges, eps, rtol=2e-12, atol=2e-14)
    source = .7-.2j
    c, b = mode.source_coefficients(source)
    low = mode.layer_absorption(c, 12)
    high = mode.layer_absorption(c, 24)
    independent = []
    for i, e in enumerate(eps):
        rr = np.linspace(edges[i], edges[i+1], 257)
        h, q = mode.profile(rr, c)
        er, ep = -mode.m*h/(K0*e*rr), -1j*q/(K0*rr)
        independent.append(np.pi*K0*e.imag*simpson(rr*(abs(er)**2+abs(ep)**2), x=rr))
    np.testing.assert_allclose(low, high, rtol=3e-9, atol=1e-10)
    np.testing.assert_allclose(high, independent, rtol=5e-8, atol=1e-9)
    assert np.all(high >= 0)
    balance = mode.power_balance(c)
    core_work = 2/K0*(abs(source)**2+np.real(source*np.conj(b)))
    np.testing.assert_allclose(balance["input_power"], core_work, rtol=2e-9)
    np.testing.assert_allclose(balance["direct_input_power"], core_work, rtol=2e-9)
    h, q = mode.profile(edges, c)
    current_power = np.pi/K0*np.imag(h.conj()*q)
    np.testing.assert_allclose(current_power[:-1]-current_power[1:], high, rtol=3e-8, atol=1e-9)


def test_fill_averages_and_terminations_preserve_the_same_experiment():
    ea, eb, fill = -2+.1j, 3+.03j, .37
    er, ep = effective_tensor(ea, eb, fill)
    np.testing.assert_allclose(er*(fill/ea+(1-fill)/eb), 1)
    np.testing.assert_allclose(ep, fill*ea+(1-fill)*eb)
    for term in ["A", "B"]:
        edges, eps = make_bilayer_stack(1, 3, 11, ea, eb, fill, term)
        assert edges[0] == 1 and edges[-1] == 3
        np.testing.assert_allclose(np.diff(edges)[eps == ea].sum()/2, fill)
        assert eps[0] == (ea if term == "A" else eb)


def test_independent_radial_method_on_both_terminations():
    for term in ["A", "B"]:
        edges, eps = make_bilayer_stack(1, 3, 16, *constituents(), termination=term)
        for m in [0, 16, 48]:
            a = solve_layered_mode(m, K0, edges, eps)
            b = solve_layered_mode(m, K0, edges, eps, method="RK45", rtol=2e-12, atol=2e-14)
            ca, _ = a.source_coefficients(jv(m, K0*.85))
            cb, _ = b.source_coefficients(jv(m, K0*.85))
            rr = np.linspace(1, 3, 127)
            np.testing.assert_allclose(a.profile(rr, ca), b.profile(rr, cb), rtol=3e-8, atol=1e-10)


@pytest.mark.parametrize("edges,eps", [([1, 1], [1]), ([0, 1], [1]),
                                         ([1, 2], [1, 2]), ([1, 2], [0]),
                                         ([1, 2], [-2-.1j]), ([1, np.nan], [1])])
def test_invalid_stacks_rejected(edges, eps):
    with pytest.raises(ValueError):
        solve_layered_mode(1, K0, edges, eps)
