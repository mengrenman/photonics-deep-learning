"""Independent physics and discretization checks for the C++ annular FEM."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.special import hankel1, h1vp, jv, jvp, yv, yvp

TOPIC = Path(__file__).resolve().parents[1] / "notebooks" / "hyperlens"
sys.path.insert(0, str(TOPIC))
SPEC = importlib.util.spec_from_file_location("hyperlens_fem", TOPIC / "fem.py")
fem = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fem
SPEC.loader.exec_module(fem)
from hyperlens import solve_shell_mode
from layers import make_bilayer_stack, solve_layered_mode
from materials import constituents

K0 = 2 * np.pi


@pytest.fixture(scope="module")
def binary():
    try:
        return fem.build_solver()[0]
    except FileNotFoundError as error:
        pytest.skip(str(error))


def run(binary, regions, interfaces=(.6, 1.4), orders=(0,), coefficients=None,
        nt=48, buffers=(4, 8), **kwargs):
    if coefficients is None:
        coefficients = np.eye(len(orders), dtype=complex)
    return fem.solve_fem(interfaces, regions, orders, coefficients, k0=K0,
                         inner_radius=kwargs.pop("inner_radius", .5),
                         outer_radius=kwargs.pop("outer_radius", 1.6),
                         angular_elements=nt, buffer_elements=buffers,
                         binary=binary, **kwargs)


def selected(result, orders):
    return result.outer_coefficients[np.asarray(orders)+result.config["dtn_cutoff"],
                                     np.arange(len(orders))]


def homogeneous_reference(m, eps, a=.6, b=1.4, outer=1.6):
    """Direct four-interface-equation Bessel solve, independent of radial ODEs."""
    m = abs(m)
    q = K0 * np.sqrt(complex(eps))
    matrix = np.zeros((4, 4), complex)
    matrix[0] = [jv(m, K0*a), -jv(m, q*a), -yv(m, q*a), 0]
    matrix[1] = [K0*jvp(m, K0*a), -q/eps*jvp(m, q*a), -q/eps*yvp(m, q*a), 0]
    matrix[2] = [0, jv(m, q*b), yv(m, q*b), -hankel1(m, K0*b)]
    matrix[3] = [0, q/eps*jvp(m, q*b), q/eps*yvp(m, q*b), -K0*h1vp(m, K0*b)]
    load = np.array([-hankel1(m, K0*a), -K0*h1vp(m, K0*a), 0, 0])
    reflected, _, _, outgoing = np.linalg.solve(matrix, load)
    source_work = 2/K0*(1 + reflected.real)
    output = 2/K0*abs(outgoing)**2
    return outgoing*hankel1(m, K0*outer), source_work, output


@pytest.mark.parametrize("radius", [.47, 1.6])
def test_vacuum_symbols_against_direct_special_functions_and_high_order(radius):
    logs, outgoing = fem._hankel_symbols(K0, radius, 600)
    regular = fem._regular_symbols(K0, radius, 600)
    orders = np.arange(60)
    assert_allclose(np.exp(logs[:60]), hankel1(orders, K0*radius), rtol=2e-13)
    assert_allclose(outgoing[:60], K0*h1vp(orders, K0*radius)/hankel1(orders, K0*radius), rtol=3e-13, atol=2e-13)
    assert_allclose(regular[:60], K0*jvp(orders, K0*radius)/jv(orders, K0*radius), rtol=2e-12, atol=2e-12)
    assert np.all(np.isfinite(logs)) and np.all(np.isfinite(outgoing))
    assert np.all(outgoing.imag >= 0)
    # The growing and regular high-order branches have opposite radial slopes.
    assert abs(outgoing[-1].real*radius/600 + 1) < 2e-4
    assert abs(regular[-1]*radius/600 - 1) < 2e-4


@pytest.mark.parametrize("order,nr,nt", [(1, (24, 48, 96), 24), (2, (6, 12, 24), 32)])
def test_two_polynomial_orders_converge_to_the_outgoing_vacuum_wave(binary, order, nr, nt):
    errors = []
    for count in nr:
        result = run(binary, [fem.Region(1, elements=count)], nt=nt, order=order,
                     buffers=(max(3, count//8), max(3, count//4)))
        ref = hankel1(0, K0*1.6)
        errors.append(abs(selected(result, [0])[0]-ref)/abs(ref))
        assert result.relative_residual[0] < 2e-10
        assert result.relative_power_residual[0] < 2e-10
    assert errors[2] < errors[1]/3 < errors[0]/9
    assert errors[-1] < 1e-3


def test_signed_orders_and_vector_exterior_match_exact_vacuum_fields(binary):
    orders = np.array([-3, 0, 3])
    result = run(binary, [fem.Region(1, elements=24)], orders=orders, nt=64)
    assert_allclose(selected(result, orders), hankel1(abs(orders), K0*1.6), rtol=7e-5)
    radii = np.array([1.7, 2.1, 3.0])[:, None]
    angles = np.linspace(.07, 2*np.pi+.07, 73, endpoint=False)[None, :]
    for col, m in enumerate(orders):
        h = hankel1(abs(m), K0*radii)*np.exp(1j*m*angles)
        ep = -1j*h1vp(abs(m), K0*radii)*np.exp(1j*m*angles)
        er = -m/(K0*radii)*h
        actual = result.fields(radii, angles, rhs=col)
        for value, reference in zip(actual, (h, er, ep)):
            assert np.max(abs(value-reference)) < 8e-5*max(1., np.max(abs(reference)))


def test_displaced_green_function_and_derivatives_with_two_inner_circles(binary):
    rho, angle = .29, .23
    orders = np.arange(-18, 19)
    source = jv(abs(orders), K0*rho)*np.exp(-1j*orders*angle)
    r = np.array([.72, 1.12, 1.75])[:, None]
    phi = np.linspace(.031, 2*np.pi+.031, 51, endpoint=False)[None, :]
    x, y = r*np.cos(phi)-rho*np.cos(angle), r*np.sin(phi)-rho*np.sin(angle)
    d = np.hypot(x, y)
    h = hankel1(0, K0*d)
    hx, hy = (-K0*hankel1(1, K0*d)*v/d for v in (x, y))
    er = 1j/K0*(-np.sin(phi)*hx+np.cos(phi)*hy)
    ep = -1j/K0*(np.cos(phi)*hx+np.sin(phi)*hy)
    for inner in (.43, .5):
        result = run(binary, [fem.Region(1, elements=48)], orders=orders,
                     coefficients=source, nt=144, inner_radius=inner, buffers=(12, 16))
        for value, reference in zip(result.fields(r, phi), (h, er, ep)):
            assert np.max(abs(value-reference))/np.max(abs(reference)) < 1.2e-3


@pytest.mark.parametrize("eps", [2.4, 2.4+.15j])
def test_homogeneous_shell_against_direct_interface_system(binary, eps):
    orders = (0, 3)
    reference = np.array([homogeneous_reference(m, eps) for m in orders])
    result = run(binary, [fem.Region(eps, elements=32)], orders=orders, nt=72,
                 buffers=(8, 12))
    assert_allclose(selected(result, orders), reference[:, 0], rtol=2e-4)
    assert_allclose(result.input_power, reference[:, 1].real, rtol=3e-4)
    assert_allclose(result.output_power, reference[:, 2].real, rtol=3e-4)
    assert_allclose(result.absorbed_power, (reference[:, 1]-reference[:, 2]).real,
                    rtol=4e-4, atol=2e-10)
    assert np.max(result.relative_power_residual) < 2e-10


def test_anisotropic_weak_form_against_radial_maxwell_problem(binary):
    er, ep = -1+.12j, 2+.08j
    orders = (0, 3, 6)
    reference = []
    for m in orders:
        radial = solve_shell_mode(m, K0, .6, 1.4, er, ep, rtol=2e-12, atol=2e-14)
        c, _ = radial.source_coefficients(1)
        reference.append(c*radial.profile(1.6)[0])
    result = run(binary, [fem.Region(er, ep, elements=48)], orders=orders,
                 nt=96, buffers=(8, 12))
    assert_allclose(selected(result, orders), reference, rtol=5e-4)
    assert np.all(result.absorbed_power > 0)
    assert np.max(result.relative_power_residual) < 3e-10


def test_physical_multilayer_complex_transfer_refines_independently(binary):
    edges, eps = make_bilayer_stack(.6, 1.4, 2, *constituents())
    orders = (0, 3, 6)
    reference = []
    for m in orders:
        radial = solve_layered_mode(m, K0, edges, eps, rtol=2e-12, atol=2e-14)
        c, _ = radial.source_coefficients(1)
        reference.append(c*radial.profile(1.6)[0])
    reference = np.asarray(reference)
    errors = []
    for count, nt in ((4, 32), (8, 48), (16, 64)):
        result = run(binary, [fem.Region(e, elements=count) for e in eps],
                     interfaces=edges, orders=orders, nt=nt,
                     buffers=(max(3, count//2), max(3, count)))
        errors.append(np.max(abs(selected(result, orders)-reference)/abs(reference)))
        assert np.max(result.relative_power_residual) < 2e-9
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] < 1e-3


def test_quadrature_dtn_and_artificial_material_subdivision(binary):
    common = dict(orders=(3,), nt=40, buffers=(4, 8))
    base = run(binary, [fem.Region(2.1+.2j, elements=24)], dtn_cutoff=80,
               quadrature=12, **common)
    quadrature = run(binary, [fem.Region(2.1+.2j, elements=24)], dtn_cutoff=80,
                     quadrature=16, **common)
    dtn = run(binary, [fem.Region(2.1+.2j, elements=24)], dtn_cutoff=160,
              quadrature=20, **common)
    subdivided = run(binary, [fem.Region(2.1+.2j, elements=12)]*2,
                     interfaces=(.6, 1., 1.4), dtn_cutoff=80, **common)
    for result, tolerance in ((quadrature, 1e-8), (dtn, 3e-5), (subdivided, 2e-10)):
        assert_allclose(selected(result, [3]), selected(base, [3]), rtol=tolerance)


@pytest.mark.parametrize("nfold", [2, 4])
def test_corrugated_multilayer_selection_rules_and_reversed_deformation(binary, nfold):
    edges, eps = make_bilayer_stack(.6, 1.4, 2, *constituents())
    regions = [fem.Region(e, elements=10) for e in eps]
    m, delta = 1, .01
    common = dict(interfaces=edges, orders=(m,), nt=64, buffers=(6, 10),
                  corrugation_order=nfold)
    positive = run(binary, regions, interface_amplitudes=np.full(len(edges), delta), **common)
    negative = run(binary, regions, interface_amplitudes=np.full(len(edges), -delta), **common)
    forbidden = (positive.orders-m) % nfold != 0
    signal = max(abs(positive.outer_coefficients[:, 0]))
    assert max(abs(positive.outer_coefficients[forbidden, 0])) < 2e-9*signal
    rotation = np.exp(-1j*(positive.orders-m)*np.pi/nfold)
    assert_allclose(negative.outer_coefficients[:, 0],
                    positive.outer_coefficients[:, 0]*rotation, atol=2e-9*signal)
    for result in (positive, negative):
        assert result.input_power[0] > result.output_power[0] > 0
        assert result.relative_power_residual[0] < 2e-9
    sidebands = np.isin(positive.orders, [m-nfold, m+nfold])
    assert max(abs(positive.outer_coefficients[sidebands, 0])) > 1e-5*signal


def test_curved_interface_tangential_electric_trace_refines(binary):
    delta, nfold = .015, 2
    phi = np.array([.073, .193, .371, .619, .843, 1.071])
    errors = []
    for count, nt in ((16, 32), (32, 64), (80, 128)):
        result = run(binary, [fem.Region(2.4+.15j, elements=count)], nt=nt,
                     buffers=(max(4, count//8), max(8, count//4)),
                     interface_amplitudes=[delta, delta], corrugation_order=nfold)
        r = 1.4+delta*np.cos(nfold*phi)
        slope = -nfold*delta*np.sin(nfold*phi)/r
        inner = result.fields(r-1e-10, phi)
        outer = result.fields(r+1e-10, phi)
        ei = (inner[2]+slope*inner[1])/np.sqrt(1+slope*slope)
        eo = (outer[2]+slope*outer[1])/np.sqrt(1+slope*slope)
        errors.append(np.max(abs(ei-eo))/np.max(abs(eo)))
        assert np.max(abs(inner[0]-outer[0])) < 2e-8
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] < 2e-3
