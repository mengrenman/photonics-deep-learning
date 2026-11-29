"""Vacuum Yee-grid phase transport for saved diffraction amplitudes.

The input/output amplitudes keep the original continuum electric-to-flux basis.
Only exterior propagation between physical faces and monitor planes is changed.
The common exp(i*k0*height) empty-reference phase is retained, so a vacuum cell
still reports that physical vacuum phase. This does not correct material-grid
error, numerical impedance, finite-time error, or imperfect outgoing boundaries.
"""
from __future__ import annotations
import numpy as np


def vacuum_kz(k0, kx, ky, dx, dt):
    """Positive fundamental longitudinal wave number from Yee vacuum dispersion.

    Units have c=1 and omega=k0. The mesh spacing dx is the same in all three
    directions. kx/ky are physical transverse Fourier wave numbers. Evanescent,
    grazing, and aliased branches are rejected rather than silently continued.
    """
    k0, kx, ky = np.broadcast_arrays(np.asarray(k0, float), np.asarray(kx, float), np.asarray(ky, float))
    if not np.isfinite([dx, dt]).all() or min(dx, dt) <= 0:
        raise ValueError("Positive finite mesh spacing and time step are required")
    if not all(np.isfinite(a).all() for a in (k0, kx, ky)) or np.any(k0 <= 0):
        raise ValueError("Finite wave numbers and positive frequency are required")
    if np.any(k0*dt >= np.pi) or np.any(abs(kx)*dx >= np.pi) or np.any(abs(ky)*dx >= np.pi):
        raise ValueError("Use the unaliased fundamental temporal and transverse branches")
    longitudinal_sine_squared = ((dx/dt*np.sin(k0*dt/2))**2
                                 - np.sin(kx*dx/2)**2 - np.sin(ky*dx/2)**2)
    if np.any(longitudinal_sine_squared <= 0) or np.any(longitudinal_sine_squared >= 1):
        raise ValueError("The requested discrete longitudinal order is not strictly propagating")
    return 2/dx*np.arcsin(np.sqrt(longitudinal_sine_squared))


def phase_correction_factors(orders, resolution, dt, gap):
    """Multipliers converting continuum plane transport to discrete transport.

    With Delta_m=kappa_m-kz_m and Delta_0=kappa_0-k0, multiply reflected
    amplitudes by exp[-i(Delta_m+Delta_0)gap], and transmitted amplitudes by
    exp[+i(Delta_0-Delta_m)gap]. The unchanged common vacuum phase fixes the
    same empty-reference convention as the original diffraction driver.
    """
    if not np.isfinite([resolution, gap]).all() or resolution <= 0 or gap < 0:
        raise ValueError("Positive resolution and nonnegative finite gap are required")
    if not orders:
        raise ValueError("At least one exterior order is required")
    k0 = np.array([order["k0"] for order in orders], float)
    kx = np.array([order["kx"] for order in orders], float)
    ky = np.array([order["ky"] for order in orders], float)
    kz = np.array([order["kz"] for order in orders], float)
    if not np.isfinite(kz).all() or np.any(kz <= 0):
        raise ValueError("Continuum exterior orders must be strictly propagating")
    if not np.allclose(kz*kz+kx*kx+ky*ky, k0*k0, rtol=1e-12, atol=1e-12):
        raise ValueError("Inconsistent continuum vacuum order")
    if not np.all(k0 == k0[0]):
        raise ValueError("A scattering record must have one frequency")
    dx = 1/float(resolution)
    delta = vacuum_kz(k0, kx, ky, dx, dt)-kz
    delta0 = vacuum_kz(k0[0], 0., 0., dx, dt)-k0[0]
    return np.exp(-1j*(delta+delta0)*gap), np.exp(1j*(delta0-delta)*gap)


def correct_face_amplitudes(reflection, transmission, orders, resolution, dt, gap):
    """Return new matrices; never mutate the saved continuum-transport arrays."""
    reflection = np.asarray(reflection, complex)
    transmission = np.asarray(transmission, complex)
    shape = (len(orders), 2, 2)
    if reflection.shape != shape or transmission.shape != shape:
        raise ValueError("Matrices must have axes (order, output p/s, input x/y)")
    if not np.isfinite(reflection).all() or not np.isfinite(transmission).all():
        raise ValueError("Scattering matrices must be finite")
    rf, tf = phase_correction_factors(orders, resolution, dt, gap)
    return reflection*rf[:, None, None], transmission*tf[:, None, None]

