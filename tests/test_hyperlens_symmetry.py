"""Independent Maxwell and representation checks for proper and improper actions."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.special import hankel1, h1vp


_DIRECTORY = Path(__file__).resolve().parents[1] / "notebooks" / "hyperlens"


def _load(name):
    spec = importlib.util.spec_from_file_location("_symmetry_test_"+name, _DIRECTORY/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


symmetry, evanescent = _load("symmetry"), _load("evanescent")
K0 = 2*np.pi


def _harmonic(m):
    """Independent unnormalized outgoing harmonic and its Maxwell derivatives."""
    def field(points):
        x, y, z = np.moveaxis(np.asarray(points), -1, 0)
        r, phi = np.hypot(x, y), np.arctan2(y, x)
        hz = hankel1(abs(m), K0*r)*np.exp(1j*m*phi)
        er = -m*hz/(K0*r)
        ep = -1j*h1vp(abs(m), K0*r)*np.exp(1j*m*phi)
        zeros = np.zeros_like(hz)
        return (np.stack((er*np.cos(phi)-ep*np.sin(phi),
                          er*np.sin(phi)+ep*np.cos(phi), zeros), axis=-1),
                np.stack((zeros, zeros, hz), axis=-1))
    return field


def _points():
    phi = np.linspace(-2.8, 2.7, 73)
    radius = 1.1+0.3*np.cos(3*phi)
    return np.stack((radius*np.cos(phi), radius*np.sin(phi), np.zeros_like(phi)), axis=-1)


def test_mirror_maps_complete_positive_harmonic_to_negative_with_axial_sign():
    points = _points()
    for m in (0, 1, 4, -3):
        transformed = symmetry.transform_maxwell(_harmonic(m), points, symmetry.MIRROR_Y)
        opposite = _harmonic(-m)(points)
        for actual, reference in zip(transformed, opposite):
            np.testing.assert_allclose(actual, -reference, rtol=3e-14, atol=3e-14)


def test_active_group_composition_and_reflection_conjugation_on_maxwell_fields():
    points, field = _points(), _harmonic(3)
    qa, qb, mirror = symmetry.rotation_z(.37), symmetry.rotation_z(-.81), symmetry.MIRROR_Y
    for q1, q2 in ((qa, qb), (mirror, mirror), (mirror @ qa, mirror)):
        inner = lambda p: symmetry.transform_maxwell(field, p, q2)
        sequential = symmetry.transform_maxwell(inner, points, q1)
        direct = symmetry.transform_maxwell(field, points, q1 @ q2)
        for actual, reference in zip(sequential, direct):
            np.testing.assert_allclose(actual, reference, rtol=5e-14, atol=5e-14)
    mirrored_rotation = symmetry.transform_maxwell(field, points, mirror @ qa @ mirror)
    opposite_rotation = symmetry.transform_maxwell(field, points, symmetry.rotation_z(-.37))
    for actual, reference in zip(mirrored_rotation, opposite_rotation):
        np.testing.assert_allclose(actual, reference, rtol=3e-14, atol=3e-14)


def test_te01_joint_rotation_and_physical_mirror_parity():
    mode = evanescent.solve_te01(a=.75, ncore=1.5, nclad=1, k0=K0)
    points = _points()
    points[:, 2] = np.linspace(-.2, .3, len(points))
    field = lambda p: symmetry.te01_cartesian(mode, p)
    original = field(points)
    for q, parity in ((symmetry.rotation_z(.63), 1), (symmetry.MIRROR_Y, -1)):
        for actual, reference in zip(symmetry.transform_maxwell(field, points, q), original):
            np.testing.assert_allclose(actual, parity*reference, rtol=4e-14, atol=4e-14)


def test_te01_cartesian_curl_matches_maxwell_away_from_interface():
    mode = evanescent.solve_te01(a=.75, ncore=1.5, nclad=1, k0=K0)
    points = np.array([[.31, .22, .17], [1.02, -.41, -.13], [0, 0, .11]])
    e, h = symmetry.te01_cartesian(mode, points)
    step = 2e-5
    de, dh = [], []
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = step
        ep, hp = symmetry.te01_cartesian(mode, points+delta)
        em, hm = symmetry.te01_cartesian(mode, points-delta)
        de.append((ep-em)/(2*step))
        dh.append((hp-hm)/(2*step))
    curl_e = np.stack((de[1][:, 2]-de[2][:, 1], de[2][:, 0]-de[0][:, 2],
                       de[0][:, 1]-de[1][:, 0]), axis=-1)
    curl_h = np.stack((dh[1][:, 2]-dh[2][:, 1], dh[2][:, 0]-dh[0][:, 2],
                       dh[0][:, 1]-dh[1][:, 0]), axis=-1)
    eps = np.where(np.hypot(points[:, 0], points[:, 1]) < mode.a, mode.ncore**2, mode.nclad**2)
    np.testing.assert_allclose(curl_e, 1j*K0*h, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(curl_h, -1j*K0*eps[:, None]*e, rtol=2e-8, atol=2e-8)
