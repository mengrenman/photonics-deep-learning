"""Independent synthetic-wave checks for diffraction power and phase conventions."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


_path = Path(__file__).resolve().parents[1] / "notebooks/geometric_phase/diffraction.py"
_spec = importlib.util.spec_from_file_location("diffraction_under_test", _path)
df = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(df)


def _orders():
    return df.propagating_orders((2.2, 0.55))


def _xz_wave(order, direction, amplitudes):
    """Analytic xz-plane vacuum modes, independent of the production basis helper."""
    qx, qz = order.kx / order.k0, order.kz / order.k0
    p = np.array([qz, 0.0, -direction * qx])
    s = np.array([0.0, direction, 0.0])
    electric = np.column_stack((p, s)) @ amplitudes
    k = np.array([qx, 0.0, direction * qz])
    magnetic = np.cross(k, electric.T).T
    return np.concatenate((electric[:2], magnetic[:2]), axis=0)


def _quadrature():
    # Include unequal physical coordinate origins and duplicated periodic endpoints.
    x = np.linspace(-1.1 + 0.037, 1.1 + 0.037, 49)
    y = np.linspace(-0.275 - 0.019, 0.275 - 0.019, 17)
    wx, wy = np.ones(x.size), np.ones(y.size)
    wx[[0, -1]], wy[[0, -1]] = 0.5, 0.5
    return x, y, np.outer(wx, wy) * (x[1] - x[0]) * (y[1] - y[0])


def test_enumerate_every_propagating_order_in_both_transverse_directions():
    orders = _orders()
    assert [(order.mx, order.my) for order in orders] == [(m, 0) for m in range(-2, 3)]
    for order in orders:
        np.testing.assert_allclose(order.kx**2 + order.ky**2 + order.kz**2, order.k0**2)
    square = df.propagating_orders((1.6, 1.4))
    assert {(order.mx, order.my) for order in square} == {(m, n) for m in (-1, 0, 1) for n in (-1, 0, 1)}


@pytest.mark.parametrize("period", [(1.0, 0.5), (2.0, 0.5), (1 + 1e-11, 0.5)])
def test_grazing_cutoffs_are_rejected_instead_of_counted_as_power_channels(period):
    with pytest.raises(ValueError, match="grazing"):
        df.propagating_orders(period)


@pytest.mark.parametrize("kwargs", [
    {"period": (0, 1)}, {"period": (1, np.nan)}, {"period": (1,)},
    {"wavelength": 0}, {"wavelength": np.inf}, {"grazing_tolerance": 0},
    {"grazing_tolerance": 1},
])
def test_invalid_order_inputs(kwargs):
    arguments = dict(period=(2.2, 0.55))
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        df.propagating_orders(**arguments)


@pytest.mark.parametrize("direction", [-1, 1])
def test_transverse_basis_is_orthonormal_and_right_handed_in_three_dimensions(direction):
    for order in df.propagating_orders((1.6, 1.4)):
        basis = df.transverse_basis(order, direction)
        khat = np.array([order.kx, order.ky, direction * order.kz]) / order.k0
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=3e-16)
        np.testing.assert_allclose(khat @ basis, 0, atol=2e-16)
        np.testing.assert_allclose(np.cross(basis[:, 0], basis[:, 1]), khat, atol=3e-16)


@pytest.mark.parametrize("direction", [-1, 1])
def test_negative_and_positive_x_orders_share_the_declared_p_s_gauge(direction):
    for order in _orders():
        expected = np.array([[order.kz / order.k0, 0], [0, direction],
                             [-direction * order.kx / order.k0, 0]])
        np.testing.assert_allclose(df.transverse_basis(order, direction), expected, atol=1e-16)


def test_weighted_fourier_projection_and_directional_split_of_multiple_waves():
    rng = np.random.default_rng(812)
    orders = _orders()
    x, y, weights = _quadrature()
    forward = rng.normal(size=(5, 2, 2)) + 1j * rng.normal(size=(5, 2, 2))
    backward = rng.normal(size=(5, 2, 2)) + 1j * rng.normal(size=(5, 2, 2))
    coefficients = np.array([_xz_wave(o, 1, a) + _xz_wave(o, -1, b)
                             for o, a, b in zip(orders, forward, backward)])
    fields = sum(np.exp(1j * (o.kx * x[:, None] + o.ky * y[None, :]))[:, :, None, None] * c
                 for o, c in zip(orders, coefficients))
    recovered = df.fourier_project(fields, x, y, weights, orders)
    np.testing.assert_allclose(recovered, coefficients, atol=9e-15)
    for index, order in enumerate(orders):
        plus, minus = df.directional_amplitudes(recovered[index], order)
        np.testing.assert_allclose(plus, forward[index], atol=9e-15)
        np.testing.assert_allclose(minus, backward[index], atol=9e-15)


def test_projection_uses_supplied_nonuniform_quadrature_weights():
    order = _orders()[2]
    x, y = np.array([-0.3, 0.12, 0.8]), np.array([-0.1, 0.7])
    weights = np.array([[0.2, 0.7], [1.4, 0.1], [0.3, 1.2]])
    values = (x[:, None]**2 + 1j * y[None, :])[:, :, None]
    projected = df.fourier_project(values, x, y, weights, [order])[0, 0]
    expected = np.sum(weights * values[:, :, 0]) / weights.sum()
    np.testing.assert_allclose(projected, expected, atol=1e-16)
    assert abs(projected - values.mean()) > 0.01


def test_physical_translation_changes_each_order_phase_with_the_correct_sign():
    orders = _orders()
    x, y, weights = _quadrature()
    shift = np.array([0.173, -0.081])
    coefficients = np.arange(1, 6) * (0.2 + 0.3j)
    fields = sum(c * np.exp(1j * (o.kx * (x[:, None] - shift[0])
                                  + o.ky * (y[None, :] - shift[1])))
                 for o, c in zip(orders, coefficients))
    result = df.fourier_project(fields, x, y, weights, orders)
    expected = coefficients * np.exp(-1j * np.array([o.kx * shift[0] + o.ky * shift[1] for o in orders]))
    np.testing.assert_allclose(result, expected, atol=4e-15)


def test_nonzero_ky_fourier_phase_and_e_h_directional_separation():
    orders = df.propagating_orders((1.6, 1.4))
    order = next(o for o in orders if (o.mx, o.my) == (-1, 1))
    x = np.arange(32) * 1.6 / 32 - 0.8
    y = np.arange(28) * 1.4 / 28 - 0.7
    # Specify tangential E independently, then enforce k dot E=0 and H=k cross E.
    waves, expected_xy = [], []
    for direction, tangent in [(1, np.array([0.3 + 0.1j, -0.6j])),
                               (-1, np.array([-0.1j, 0.7]))]:
        khat = np.array([order.kx, order.ky, direction * order.kz]) / order.k0
        electric = np.r_[tangent, -(khat[:2] @ tangent) / khat[2]]
        magnetic = np.cross(khat, electric)
        waves.append(np.r_[electric[:2], magnetic[:2]])
        expected_xy.append(tangent)
    fields = np.exp(1j * (order.kx * x[:, None] + order.ky * y[None, :]))[:, :, None] * sum(waves)
    result = df.fourier_project(fields, x, y, np.ones((32, 28)), orders)
    target = [(o.mx, o.my) for o in orders].index((-1, 1))
    np.testing.assert_allclose(result[target], sum(waves), atol=4e-15)
    np.testing.assert_allclose(np.delete(result, target, axis=0), 0, atol=2e-15)
    for direction, amplitude, expected in zip((1, -1), df.directional_amplitudes(result[target], order), expected_xy):
        np.testing.assert_allclose(df.transverse_basis(order, direction)[:2] @ amplitude, expected, atol=2e-15)


@pytest.mark.parametrize("direction", [-1, 1])
def test_power_weight_is_oblique_poynting_flux_not_tangential_e_intensity(direction):
    amplitudes = np.array([0.7 + 0.2j, -0.3 + 0.4j])
    for order in _orders():
        wave = _xz_wave(order, direction, amplitudes)
        electric = df.electric_amplitudes(wave[:2], order, direction)
        np.testing.assert_allclose(electric, amplitudes, atol=2e-16)
        normalized = df.flux_amplitudes(electric, order)
        np.testing.assert_allclose(np.linalg.norm(normalized)**2, 2 * direction * df.normal_flux(wave), atol=3e-16)
    assert abs(np.linalg.norm(wave[:2])**2 - 2 * direction * df.normal_flux(wave)) > 0.01


def test_counterpropagating_flux_is_the_difference_of_directional_powers():
    order = _orders()[0]
    forward, backward = np.array([0.7, 0.2j]), np.array([0.1j, 0.4])
    field = _xz_wave(order, 1, forward) + _xz_wave(order, -1, backward)
    expected = order.kz / (2 * order.k0) * (np.linalg.norm(forward)**2 - np.linalg.norm(backward)**2)
    np.testing.assert_allclose(df.normal_flux(field), expected, atol=1e-16)


@pytest.mark.parametrize("direction", [-1, 1])
def test_transport_uses_signed_longitudinal_wave_number_and_is_reversible(direction):
    order = _orders()[0]
    initial = np.array([0.3 + 0.5j, 0.4j])
    moved = df.transport_amplitudes(initial, order, direction, -0.18, 0.73)
    np.testing.assert_allclose(moved, initial * np.exp(1j * direction * order.kz * 0.91), atol=1e-16)
    np.testing.assert_allclose(df.transport_amplitudes(moved, order, direction, 0.73, -0.18), initial, atol=2e-16)


def test_face_scattering_recovers_complex_matrices_for_both_input_columns():
    rng = np.random.default_rng(414)
    orders = _orders()
    reflection = (rng.normal(size=(5, 2, 2)) + 1j * rng.normal(size=(5, 2, 2))) * 0.08
    transmission = (rng.normal(size=(5, 2, 2)) + 1j * rng.normal(size=(5, 2, 2))) * 0.12
    height, gap = 0.43, 0.37
    k0 = orders[0].k0
    incident_front = np.array([0.8 * np.exp(0.23j), 1.1 * np.exp(-0.4j)])
    reference = np.array([_xz_wave(orders[2], 1, np.diag(incident_front)),
                          _xz_wave(orders[2], 1, np.diag(incident_front * np.exp(1j * k0 * (height + 2 * gap))))])
    input_face = incident_front * np.exp(1j * k0 * gap)
    front, back = [], []
    for i, order in enumerate(orders):
        front.append(_xz_wave(order, -1, reflection[i] / np.sqrt(order.kz / k0) * input_face)
                     * np.exp(1j * order.kz * gap))
        back.append(_xz_wave(order, 1, transmission[i] / np.sqrt(order.kz / k0) * input_face)
                    * np.exp(1j * order.kz * gap))
    front, back = np.array(front), np.array(back)
    front[2] += reference[0]
    actual_r, actual_t = df.face_scattering(front, back, reference, orders, height, gap)
    np.testing.assert_allclose(actual_r, reflection, atol=2e-16)
    np.testing.assert_allclose(actual_t, transmission, atol=4e-16)
    only_e = df.face_scattering(front[:, :2], back[:, :2], reference[:, :2], orders, height, gap)
    np.testing.assert_allclose(only_e, (actual_r, actual_t), atol=0)


def test_vacuum_uses_same_output_reference_even_with_numerical_transport_phase():
    orders = _orders()
    reference = np.array([np.diag([0.8 + 0.3j, 1.1 - 0.2j]), np.diag([-0.3 + 0.9j, -0.7 + 0.5j])])
    front, back = np.zeros((5, 2, 2), complex), np.zeros((5, 2, 2), complex)
    front[2], back[2] = reference
    r, t = df.face_scattering(front, back, reference, orders, 0.43, 0.4)
    np.testing.assert_allclose(r, 0, atol=0)
    np.testing.assert_allclose(t[2], np.exp(1j * orders[2].k0 * 0.43) * np.eye(2), atol=3e-16)
    np.testing.assert_allclose(np.delete(t, 2, axis=0), 0, atol=0)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("sigma", [-1, 1])
def test_circular_states_are_local_helicity_eigenvectors(direction, sigma):
    for order in df.propagating_orders((1.6, 1.4)):
        khat = np.array([order.kx, order.ky, direction * order.kz]) / order.k0
        electric = df.transverse_basis(order, direction) @ df.circular(sigma)
        np.testing.assert_allclose(1j * np.cross(khat, electric), sigma * electric, atol=3e-16)
        expected = [1, 0] if sigma == 1 else [0, 1]
        np.testing.assert_allclose(df.helicity_amplitudes(df.circular(sigma)), expected, atol=3e-16)


def test_helicity_matrix_preserves_power_and_incident_x_y_column_meaning():
    matrix = np.array([[[0.2 + 0.3j, 0.1j], [0.4, -0.2j]],
                       [[0.4 - 0.1j, -0.2j], [0.1, 0.3]]])
    circular_matrix = df.helicity_scattering(matrix)
    for j, sigma in enumerate((1, -1)):
        outgoing = matrix @ df.circular(sigma)
        local = df.helicity_amplitudes(outgoing, axis=1)
        np.testing.assert_allclose(circular_matrix[:, :, j], local, atol=1e-16)
        np.testing.assert_allclose(np.sum(abs(local)**2, axis=1), np.sum(abs(outgoing)**2, axis=1), atol=2e-16)


def test_isotropic_reflection_flips_helicity_in_the_reflected_right_handed_basis():
    # A scalar lab reflection becomes diag(r,-r) in the outgoing (x,-y) basis.
    coefficient = 0.3 + 0.2j
    matrix = coefficient * np.diag([1, -1])
    np.testing.assert_allclose(df.helicity_scattering(matrix), coefficient * np.array([[0, 1], [1, 0]]), atol=2e-16)


@pytest.mark.parametrize("case", ["weights", "coordinates", "fields", "empty_orders"])
def test_invalid_projection_inputs_are_rejected(case):
    x, y, weights = _quadrature()
    fields = np.ones((len(x), len(y), 4), complex)
    orders = _orders()
    if case == "weights":
        weights[0, 0] = -1
    elif case == "coordinates":
        x[0] = np.nan
    elif case == "fields":
        fields[0, 0, 0] = np.inf
    else:
        orders = []
    with pytest.raises(ValueError):
        df.fourier_project(fields, x, y, weights, orders)


def test_invalid_modes_and_reference_normalization_are_rejected():
    order = _orders()[2]
    with pytest.raises(ValueError):
        df.transverse_basis(order, 0)
    with pytest.raises(ValueError):
        df.transverse_basis(df.Order(1, 0, order.k0, 0, 0, order.k0))
    with pytest.raises(ValueError):
        df.flux_amplitudes(np.ones(2), order, 0)
    with pytest.raises(ValueError):
        df.circular(0)
    with pytest.raises(ValueError):
        df.face_scattering(np.zeros((5, 2, 2)), np.zeros((5, 2, 2)), np.zeros((2, 2, 2)), _orders(), 0.43, 0.4)
