"""Independent continuum references for the C++ vector Maxwell FEM.

These tests distinguish discretization error from algebraic residual and flux
balance. They do not use mesh agreement as a substitute for a continuum reference.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks/geometric_phase"))
sys.path.insert(0, str(ROOT / "notebooks/omega_d"))
import fem
import multilayer as ml


@pytest.fixture(scope="module")
def binary():
    try:
        fem.compiler_path()
    except RuntimeError:
        pytest.skip("C++17 compiler required; set CXX to run the FEM validation")
    return fem.build_solver()[0]


def scalar_slab(eps, thickness, wavelength):
    n = np.sqrt(complex(eps))
    rho = (1 - n) / (1 + n)
    phase = np.exp(2j * np.pi * n * thickness / wavelength)
    denominator = 1 - rho**2 * phase**2
    return rho * (1 - phase**2) / denominator, (1 - rho**2) * phase / denominator


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def reference_rotated(eigenvalues, angle, thickness, wavelength):
    basis = rotation(angle)
    rt = np.array([scalar_slab(eps, thickness, wavelength) for eps in eigenvalues])
    return tuple(basis @ np.diag(rt[:, j]) @ basis.T for j in (0, 1))


def berreman(layers, wavelength):
    k0 = 2 * np.pi / wavelength
    ambient = ml.modes_iso4(1, 0, k0=k0)
    stack = []
    for layer in layers:
        tensor = np.eye(3, dtype=complex)
        tensor[:2, :2] = layer.eps
        stack.append((ml.modes_aniso(tensor, 0, k0=k0), layer.thickness))
    r, _, t, _ = ml.block_S(ambient, stack, ambient)
    incident_lab = ambient.Fp[:2]
    return (ambient.Fm[:2] @ r @ np.linalg.inv(incident_lab),
            ambient.Fp[:2] @ t @ np.linalg.inv(incident_lab))


@pytest.mark.parametrize("grading", [0.0, 0.6])
@pytest.mark.parametrize("eps", [1.0, 2.25, 2.25 + 0.08j])
def test_uniform_and_graded_meshes_converge_to_scalar_slab(binary, grading, eps):
    r_exact, t_exact = scalar_slab(eps, 0.7, 1.0)
    errors = []
    for elements in (32, 64, 128, 256):
        result = fem.run_fem([fem.Layer(eps * np.eye(2), 0.7, elements, grading)], binary=binary)
        errors.append(max(np.linalg.norm(result["r"] - r_exact * np.eye(2)),
                          np.linalg.norm(result["t"] - t_exact * np.eye(2))))
        assert result["relative_residual"] < 1e-10
    assert np.all(np.diff(errors) < 0)
    assert np.all(np.array(errors[:-1]) / errors[1:] > 3.6)
    assert errors[-1] < 8e-4


@pytest.mark.parametrize("angle", [0.0, 0.31, -0.79])
def test_rotated_lossy_slab_matches_continuum_and_is_passive(binary, angle):
    eigenvalues = [2.89 + 0.09j, 1.69 + 0.03j]
    basis = rotation(angle)
    eps = basis @ np.diag(eigenvalues) @ basis.T
    result = fem.run_fem([fem.Layer(eps, 0.53, 384, -0.5)], 0.91, binary=binary)
    r_exact, t_exact = reference_rotated(eigenvalues, angle, 0.53, 0.91)
    assert np.linalg.norm(result["r"] - r_exact) < 2e-4
    assert np.linalg.norm(result["t"] - t_exact) < 3e-4
    power = result["r"].conj().T @ result["r"] + result["t"].conj().T @ result["t"]
    assert np.linalg.eigvalsh(power).max() < 1


@pytest.mark.parametrize("grading", [0.0, -0.6])
def test_noncommuting_anisotropic_layers_converge_to_berreman(binary, grading):
    a = rotation(0.37) @ np.diag([1.7**2, 1.3**2]) @ rotation(0.37).T
    b = rotation(-0.51) @ np.diag([1.4**2, 1.9**2]) @ rotation(-0.51).T
    assert np.linalg.norm(a @ b - b @ a) > 0.1  # This case cannot share an eigenbasis.
    coarse_layers = [fem.Layer(a, 0.24, 16), fem.Layer(b, 0.31, 16)]
    r_exact, t_exact = berreman(coarse_layers, 1.07)
    errors = []
    for elements in (24, 48, 96, 192):
        layers = [fem.Layer(a, 0.24, elements, grading), fem.Layer(b, 0.31, elements, -grading)]
        result = fem.run_fem(layers, 1.07, binary=binary)
        errors.append(max(np.linalg.norm(result["r"] - r_exact), np.linalg.norm(result["t"] - t_exact)))
        assert result["relative_residual"] < 1e-10
        power = result["r"].conj().T @ result["r"] + result["t"].conj().T @ result["t"]
        assert np.linalg.norm(power - np.eye(2)) < 2e-10
    assert np.all(np.array(errors[:-1]) / errors[1:] > 3.7)
    assert errors[-1] < 2e-4


@pytest.mark.parametrize("layer", [
    fem.Layer(np.eye(3), 1, 20),
    fem.Layer(np.array([[2, 1], [0, 2]]), 1, 20),
    fem.Layer(np.eye(2), -1, 20),
    fem.Layer(np.eye(2), 1, 0),
    fem.Layer(np.eye(2), 1, 20, 1),
])
def test_invalid_layers_fail_before_compilation(layer):
    with pytest.raises(ValueError):
        fem.run_fem([layer], compiler="compiler-that-must-not-be-invoked")


def test_invalid_wavelength_fails_before_compilation():
    with pytest.raises(ValueError):
        fem.run_fem([fem.Layer(np.eye(2), 1, 20)], wavelength=0,
                    compiler="compiler-that-must-not-be-invoked")
