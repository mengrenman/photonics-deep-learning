"""Observable conventions and independent full-wave slab checks for wave plates."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


_path = Path(__file__).resolve().parents[1] / "notebooks" / "geometric_phase" / "waveplates.py"
_spec = importlib.util.spec_from_file_location("waveplates_under_test", _path)
wp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wp)


def test_two_half_wave_plates_have_the_measured_relative_phase():
    first, second = 0.31, -0.27
    for sigma in (-1, 1):
        state = wp.circular(sigma)
        output = wp.ideal_jones(second, np.pi) @ wp.ideal_jones(first, np.pi) @ state
        expected = -np.exp(2j * sigma * (first - second)) * state
        np.testing.assert_allclose(output, expected, atol=1e-14)


@pytest.mark.parametrize("sigma", [-1, 1])
def test_orientation_phase_survives_unequal_complex_eigenchannel_transmissions(sigma):
    # A lossy, non-half-wave element: test amplitudes, not normalized output polarization.
    t_a, t_b = 0.72 * np.exp(0.9j), 0.43 * np.exp(-0.2j)
    for theta in (-0.4, 0.0, 0.73):
        co, cross = wp.transmission_channels(wp.general_rotated_jones(theta, t_a, t_b), sigma)
        np.testing.assert_allclose(co, (t_a + t_b) / 2, atol=1e-14)
        np.testing.assert_allclose(cross, (t_a - t_b) * np.exp(2j * sigma * theta) / 2,
                                   atol=1e-14)


@pytest.mark.parametrize("exterior_index", [1.0, 1.3])
def test_berreman_complex_amplitudes_match_independent_fresnel_series(exterior_index):
    # Rotated tensors exercise polarization coupling and the backward p-mode sign.
    for n_a, n_b, thickness, angle in [(1.8, 1.4, 0.37, 0.49),
                                     (1.65 + 0.03j, 1.3 + 0.01j, 0.61, -0.27),
                                     (1.42, 1.42, 0.29, 0.81)]:
        ra, ta = wp.scalar_slab_rt(n_a, thickness, 0.93, exterior_index)
        rb, tb = wp.scalar_slab_rt(n_b, thickness, 0.93, exterior_index)
        r, t = wp.berreman_jones(n_a, n_b, thickness, angle, 0.93, exterior_index)
        np.testing.assert_allclose(r, wp.general_rotated_jones(angle, ra, rb), atol=2e-13)
        np.testing.assert_allclose(t, wp.general_rotated_jones(angle, ta, tb), atol=2e-13)


def test_vacuum_reference_planes_and_flux_balance():
    d, wavelength = 0.37, 0.91
    r, t = wp.berreman_jones(1, 1, d, 0.43, wavelength)
    np.testing.assert_allclose(r, 0, atol=1e-14)
    np.testing.assert_allclose(t, np.exp(2j * np.pi * d / wavelength) * np.eye(2), atol=2e-14)
    r, t = wp.berreman_jones(1.8, 1.35, 0.47, 0.38)
    np.testing.assert_allclose(r.conj().T @ r + t.conj().T @ t, np.eye(2), atol=2e-13)


def test_zero_thickness_and_invalid_inputs():
    r, t = wp.scalar_slab_rt(2.1, 0)
    np.testing.assert_allclose([r, t], [0, 1], atol=1e-14)
    for kwargs in ({"thickness": -0.2}, {"wavelength": 0}, {"exterior_index": 1j}):
        arguments = dict(index=1.5, thickness=0.2)
        arguments.update(kwargs)
        with pytest.raises(ValueError):
            wp.scalar_slab_rt(**arguments)
