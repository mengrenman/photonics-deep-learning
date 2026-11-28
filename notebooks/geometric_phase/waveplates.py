"""Jones models and independent normal-incidence slab references.

Time dependence is exp(-i omega t), lengths use one common physical unit, and Jones
vectors contain the laboratory electric-field components (Ex, Ey). Slab scattering
amplitudes refer to the entrance and exit faces, not to a vacuum-subtracted phase.
The two exterior half-spaces have the same real positive refractive index.
"""

from functools import lru_cache
import importlib.util
from pathlib import Path

import numpy as np


def rotation(theta):
    """Active real rotation of a transverse vector through theta radians."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def circular(sigma=1):
    """C_sigma = (1, i sigma)/sqrt(2); sigma must be +1 or -1."""
    if sigma not in (-1, 1):
        raise ValueError("sigma must be +1 or -1")
    return np.array([1, 1j * sigma], dtype=np.complex128) / np.sqrt(2)


def circular_basis():
    """Unitary change of basis with columns [C_plus, C_minus]."""
    return np.column_stack([circular(1), circular(-1)])


def general_rotated_jones(theta, t_a, t_b):
    """Rotate a diagonal eigenchannel response into the laboratory basis."""
    r = rotation(theta)
    return r @ np.diag(np.asarray([t_a, t_b], dtype=np.complex128)) @ r.T


def ideal_jones(theta, retardance, common_phase=0.0):
    """Lossless retarder with delta = phi_a - phi_b and mean phase common_phase."""
    return general_rotated_jones(theta,
                                 np.exp(1j * (common_phase + retardance / 2)),
                                 np.exp(1j * (common_phase - retardance / 2)))


def transmission_channels(jones, sigma=1):
    """Return (same-circular, converted-circular) field amplitudes for C_sigma input."""
    output = np.asarray(jones, dtype=np.complex128) @ circular(sigma)
    return np.vdot(circular(sigma), output), np.vdot(circular(-sigma), output)


def _slab_inputs(index, thickness, wavelength, exterior_index):
    if not (np.isfinite(thickness) and thickness >= 0):
        raise ValueError("thickness must be finite and nonnegative")
    if not (np.isfinite(wavelength) and wavelength > 0):
        raise ValueError("wavelength must be finite and positive")
    if not (np.isreal(exterior_index) and np.isfinite(exterior_index) and exterior_index > 0):
        raise ValueError("exterior_index must be real, finite, and positive")
    n = complex(index)
    if not (np.isfinite(n.real) and np.isfinite(n.imag) and n.real > 0 and n.imag >= 0):
        raise ValueError("index must have positive real part and nonnegative imaginary part")


def scalar_slab_rt(index, thickness, wavelength=1.0, exterior_index=1.0):
    """Exact electric-field (r, t) of a uniform nonmagnetic slab at normal incidence.

    Passive complex index is supported. The transmitted amplitude includes propagation
    from z=0 to z=thickness. Equal exterior indices make the powers |r|^2 and |t|^2.
    """
    _slab_inputs(index, thickness, wavelength, exterior_index)
    n = complex(index)
    interface_r = (exterior_index - n) / (exterior_index + n)
    propagation = np.exp(2j * np.pi * n * thickness / wavelength)
    denominator = 1 - interface_r**2 * propagation**2
    reflection = interface_r * (1 - propagation**2) / denominator
    transmission = (1 - interface_r**2) * propagation / denominator
    return reflection, transmission


@lru_cache(maxsize=1)
def _multilayer_module():
    path = Path(__file__).resolve().parents[1] / "omega_d" / "multilayer.py"
    spec = importlib.util.spec_from_file_location("geometric_phase_multilayer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the existing multilayer solver at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def berreman_jones(n_a, n_b, thickness, theta, wavelength=1.0,
                   exterior_index=1.0, eps_z=None):
    """Full-wave (R, T) of a rotated uniform anisotropic slab at normal incidence.

    Uses the existing four-component Maxwell/Berreman scattering solver. The material
    principal indices are n_a and n_b in the transverse plane; eps_z defaults to n_b^2.
    The return matrices map incident laboratory (Ex,Ey) to reflected/transmitted
    laboratory (Ex,Ey), at the slab faces. In particular, the native backward p-mode
    electric-field sign is retained in the conversion; it is not a power-only result.
    """
    for index in (n_a, n_b):
        _slab_inputs(index, thickness, wavelength, exterior_index)
    if not np.isfinite(theta):
        raise ValueError("theta must be finite")
    ml = _multilayer_module()
    eps = np.zeros((3, 3), dtype=np.complex128)
    eps[:2, :2] = general_rotated_jones(theta, complex(n_a)**2, complex(n_b)**2)
    eps[2, 2] = complex(n_b)**2 if eps_z is None else complex(eps_z)
    if not np.isfinite(eps[2, 2]) or abs(eps[2, 2]) == 0:
        raise ValueError("eps_z must be finite and nonzero")
    k0 = 2 * np.pi / wavelength
    exterior = ml.modes_iso4(float(exterior_index)**2, beta=0.0, k0=k0)
    layer = ml.modes_aniso(eps, beta=0.0, k0=k0)
    reflection, _, transmission, _ = ml.block_S(exterior, [(layer, thickness)], exterior)
    # Native channel order is (s=Ey, p=Hy), not Cartesian electric components.
    input_map = np.linalg.inv(exterior.Fp[:2, :])
    r_lab = exterior.Fm[:2, :] @ reflection @ input_map
    t_lab = exterior.Fp[:2, :] @ transmission @ input_map
    return r_lab, t_lab
