"""Shape derivatives checked by exact circular shifts and energy variations."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import hankel1, jv


_DIRECTORY = Path(__file__).resolve().parents[1] / "notebooks" / "hyperlens"
sys.path.insert(0, str(_DIRECTORY))
try:
    _SPEC = importlib.util.spec_from_file_location("_test_perturbation", _DIRECTORY / "perturbation.py")
    perturbation = importlib.util.module_from_spec(_SPEC)
    sys.modules[_SPEC.name] = perturbation
    _SPEC.loader.exec_module(perturbation)
    from layers import solve_layered_mode
finally:
    sys.path.pop(0)

K0 = 2*np.pi
EDGES = np.array([.6, .8, 1.0, 1.2, 1.4])
EPS = np.array([-1.9+.6j, 2.65, -1.9+.6j, 2.65])


@pytest.mark.parametrize("weights", [np.ones(5), np.array([0., 0., 1., 0., 0.])])
def test_uniform_shape_derivative_matches_independent_exact_shifted_circles(weights):
    orders = np.array([-6, -2, 0, 2, 6])
    response = perturbation.CorrugatedStack(orders, K0, EDGES, EPS, 0, weights=weights,
                                            rtol=2e-12, atol=2e-14)
    errors = []
    for step in (.0004, .0002, .0001):
        exact = []
        for sign in (-1, 1):
            moved_edges = EDGES+sign*step*weights
            c, b = [], []
            for m in orders:
                mode = solve_layered_mode(m, K0, moved_edges, EPS, rtol=2e-12, atol=2e-14)
                outer, core = mode.source_coefficients(1.)
                # Compare the same outgoing Hankel coefficient at the original b.
                c.append(outer*hankel1(abs(m), K0*EDGES[-1])/hankel1(abs(m), K0*moved_edges[-1]))
                b.append(core)
            exact.append(np.r_[c, b])
        difference = (exact[1]-exact[0])/(2*step)
        reference = np.r_[np.diag(response.outer_derivative), np.diag(response.core_derivative)]
        errors.append(np.linalg.norm(difference-reference)/np.linalg.norm(reference))
    assert errors[-1] < 3e-6
    assert errors[0]/errors[1] > 3.7
    assert errors[1]/errors[2] > 3.5


def test_no_material_contrast_has_no_shape_response():
    response = perturbation.CorrugatedStack(np.arange(-5, 6), K0, EDGES, np.ones(4), 2)
    np.testing.assert_array_equal(response.outer_derivative, 0)
    np.testing.assert_array_equal(response.core_derivative, 0)


def test_interface_jumps_match_expanded_field_and_tangential_electric_conditions():
    response = perturbation.CorrugatedStack(np.arange(-9, 10), K0, EDGES, EPS, 4)
    m = response.orders
    source = jv(abs(m), K0*.45)*np.exp(-.23j*m)
    hi, qi = response.correction_profile(EDGES, source, side="inner")
    ho, qo = response.correction_profile(EDGES, source, side="outer")
    # The q jump includes the interface normal's angular derivative, not merely
    # the radial shift of h'. Its m*n factor is essential for this comparison.
    expected_h = np.einsum("nmj,m->nj", response.jump_h, source)
    expected_q = np.einsum("nmj,m->nj", response.jump_q, source)
    np.testing.assert_allclose(ho-hi, expected_h, rtol=3e-9, atol=3e-10)
    np.testing.assert_allclose(qo-qi, expected_q, rtol=3e-9, atol=3e-10)


@pytest.mark.parametrize("harmonic", [2, 4])
def test_first_order_joule_budget_includes_moving_boundaries(harmonic):
    response = perturbation.CorrugatedStack(np.arange(-14, 15), K0, EDGES, EPS, harmonic)
    m = response.orders
    source = jv(abs(m), K0*.45)*(np.exp(-.21j*m)+.7j*np.exp(.17j*m))
    budget = response.power_variations(source, quadrature_order=40)
    assert abs(budget["balance_0"])/budget["source_0"] < 3e-8
    assert abs(budget["balance_1"])/max(abs(budget["source_1"]), 1.) < 3e-8
    assert abs(budget["absorption_1_surface"]) > 1e-3
    # Omitting moving-boundary work would fail this independent volume check.
    incomplete = budget["source_1"]-budget["output_1"]-budget["absorption_1_bulk"]
    assert abs(incomplete) > 1e-3


def test_rotation_covariance_and_first_order_selection_rule():
    m, angle = np.arange(-7, 8), .314
    base = perturbation.CorrugatedStack(m, K0, EDGES, EPS, 2)
    turned = perturbation.CorrugatedStack(m, K0, EDGES, EPS, 2, angle=angle)
    difference = m[:, None]-m[None, :]
    expected = base.outer_derivative*np.exp(-1j*difference*angle)
    np.testing.assert_allclose(turned.outer_derivative, expected, rtol=1e-12, atol=1e-11)
    np.testing.assert_array_equal(base.outer_derivative[abs(difference) != 2], 0)
    # Reflections relate signed channels for the mirror-symmetric cosine shape;
    # the axial H sign appears on both input and output and cancels in this map.
    np.testing.assert_allclose(base.outer_derivative, base.outer_derivative[::-1, ::-1],
                               rtol=2e-12, atol=1e-11)
