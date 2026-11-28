"""Fixed-basis Maxwell comparisons for uniform anisotropic layers.

This module wraps the existing Berreman scattering solver; it is not an additional
Maxwell implementation. The independent discretization is in cpp/vector_slab_fem.cpp.
Air occupies both exterior half-spaces, and all phases refer to the stack faces.
"""

import numpy as np

from waveplates import _multilayer_module, general_rotated_jones


def dielectric_tensor(n_a, n_b, theta=0.0, n_z=None):
    """Transverse rotated principal axes with a fixed longitudinal principal index."""
    indices = [complex(n_a), complex(n_b), complex(n_b if n_z is None else n_z)]
    if any(not np.isfinite(n) or n.real <= 0 or n.imag < 0 for n in indices):
        raise ValueError("Principal indices must be finite and passive with positive real parts")
    if not np.isfinite(theta):
        raise ValueError("theta must be finite")
    eps = np.zeros((3, 3), dtype=np.complex128)
    eps[:2, :2] = general_rotated_jones(theta, indices[0]**2, indices[1]**2)
    eps[2, 2] = indices[2]**2
    return eps


def stack_rt(layers, wavelength=1.0, incidence_angle=0.0):
    """Return (R,T) in orthonormal transverse electric amplitudes (p,s).

    Each layer is (epsilon_3x3, thickness). Propagation is along z at normal
    incidence; the incidence plane is xz. Incident/transmitted unit vectors are
    p=(cos(alpha),0,-sin(alpha)), s=(0,1,0). For reflected power we choose
    p=(cos(alpha),0,+sin(alpha)), s=(0,1,0), preserving tangential x signs.
    Thus at alpha=0 both matrices use the laboratory (Ex,Ey) convention of FEM.
    Reflection handedness must not be inferred from the transmitted circular labels.
    Equal air exteriors make squared norms power ratios in these transverse bases.
    """
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be finite and positive")
    if not np.isfinite(incidence_angle) or abs(incidence_angle) >= np.pi / 2:
        raise ValueError("incidence_angle must be inside (-pi/2,pi/2)")
    ml = _multilayer_module()
    beta = np.sin(incidence_angle)
    k0 = 2 * np.pi / wavelength
    exterior = ml.modes_iso4(1.0, beta=beta, k0=k0)
    modal_layers = []
    for epsilon, thickness in layers:
        epsilon = np.asarray(epsilon, dtype=np.complex128)
        if epsilon.shape != (3, 3) or not np.all(np.isfinite(epsilon)):
            raise ValueError("epsilon must be a finite 3x3 tensor")
        if not np.isfinite(thickness) or thickness <= 0:
            raise ValueError("thickness must be finite and positive")
        modal_layers.append((ml.modes_aniso(epsilon, beta=beta, k0=k0), thickness))
    reflection, _, transmission, _ = ml.block_S(exterior, modal_layers, exterior)
    # Tangential electric components are not unit p/s amplitudes at oblique incidence.
    tangential_from_transverse = np.diag([np.cos(incidence_angle), 1.0])
    incoming = np.linalg.solve(exterior.Fp[:2, :], tangential_from_transverse)
    r = np.linalg.solve(tangential_from_transverse, exterior.Fm[:2, :] @ reflection @ incoming)
    t = np.linalg.solve(tangential_from_transverse, exterior.Fp[:2, :] @ transmission @ incoming)
    return r, t
