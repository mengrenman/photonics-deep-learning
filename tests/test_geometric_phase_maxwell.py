"""Basis and reciprocity checks for the layered Maxwell comparison."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

DIRECTORY = Path(__file__).resolve().parents[1] / "notebooks" / "geometric_phase"
sys.path.insert(0, str(DIRECTORY))
import maxwell as mx
import waveplates as wp


@pytest.mark.parametrize("angle", [0.0, 0.31, 0.67])
def test_vacuum_oblique_has_correct_face_phase(angle):
    r, t = mx.stack_rt([(np.eye(3), 0.73)], wavelength=0.9, incidence_angle=angle)
    np.testing.assert_allclose(r, 0, atol=2e-14)
    np.testing.assert_allclose(t, np.eye(2) * np.exp(2j*np.pi*np.cos(angle)*0.73/0.9), atol=2e-14)


@pytest.mark.parametrize("angle", [0.0, 0.37, 0.65])
def test_oblique_isotropic_slab_matches_admittance_formula(angle):
    n, d, wavelength = 1.63, 0.47, 0.91
    q0 = np.cos(angle)
    q1 = np.sqrt(n*n - np.sin(angle)**2)
    propagation = np.exp(2j*np.pi*q1*d/wavelength)
    transmissions = []
    reflections = []
    for adm0, adm1 in [(1/q0, n*n/q1), (q0, q1)]:
        rho = (adm0-adm1)/(adm0+adm1)
        transmissions.append((1-rho*rho)*propagation/(1-rho*rho*propagation**2))
        reflections.append(rho*(1-propagation**2)/(1-rho*rho*propagation**2))
    r, t = mx.stack_rt([(n*n*np.eye(3), d)], wavelength, angle)
    np.testing.assert_allclose(r, np.diag(reflections), atol=2e-14)
    np.testing.assert_allclose(t, np.diag(transmissions), atol=2e-14)


def test_noncommuting_stack_global_rotation_and_reverse_reciprocity():
    layers = [(mx.dielectric_tensor(1.8, 1.3, 0.19), 0.61),
              (mx.dielectric_tensor(1.55, 1.22, 0.83), 0.42)]
    r, t = mx.stack_rt(layers)
    _, reverse_t = mx.stack_rt(layers[::-1])
    np.testing.assert_allclose(t, reverse_t.T, atol=2e-13)
    np.testing.assert_allclose(r.conj().T @ r + t.conj().T @ t, np.eye(2), atol=2e-13)
    angle = 0.36
    rot = wp.rotation(angle)
    rot3 = np.eye(3)
    rot3[:2, :2] = rot
    rotated = [(rot3 @ eps @ rot3.T, d) for eps, d in layers]
    rr, tt = mx.stack_rt(rotated)
    np.testing.assert_allclose(rr, rot @ r @ rot.T, atol=2e-13)
    np.testing.assert_allclose(tt, rot @ t @ rot.T, atol=2e-13)
