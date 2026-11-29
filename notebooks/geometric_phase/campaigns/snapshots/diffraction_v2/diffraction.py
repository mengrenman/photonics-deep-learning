"""Vacuum diffraction orders, transverse polarization, and face-referenced phases.

The convention is exp(-i omega t), with a plane wave exp(i k dot r), vacuum
impedance one, and normal incidence along +z. All returned scattering matrices
use incident laboratory x/y columns. Output amplitudes use a right-handed (p,s)
basis and include sqrt(kz/k0), so their squared norms are power fractions.

These are continuum Maxwell projections. Interpolated Yee-grid E/H fields do
not obey the continuum impedance relation exactly at finite resolution. The
E/H directional split and its reconstructed flux are diagnostics, not substitutes
for independent FDTD flux monitors or spatial and temporal convergence checks.
E-only extraction assumes the incident field has been subtracted in reflection
and that the remaining field is outgoing; PML-reflected contamination is not
removed by that assumption. Evanescent orders are not assigned far-field power.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Order(NamedTuple):
    """A propagating order; kz is the positive longitudinal wave number."""

    mx: int
    my: int
    kx: float
    ky: float
    kz: float
    k0: float


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _check_order(order):
    values = np.asarray((order.kx, order.ky, order.kz, order.k0), float)
    if not np.all(np.isfinite(values)) or order.k0 <= 0 or order.kz / order.k0 <= 1e-9:
        raise ValueError("A finite, nongrazing propagating vacuum order is required")
    if not np.isclose(np.dot(values[:3], values[:3]), order.k0**2, rtol=1e-10, atol=0):
        raise ValueError("The order must satisfy the vacuum dispersion relation")


def _direction(direction):
    if direction not in (-1, 1):
        raise ValueError("direction must be +1 or -1")
    return int(direction)


def _components(values, count):
    values = np.asarray(values, dtype=np.complex128)
    if values.ndim < 1 or values.shape[0] != count or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected finite amplitudes with leading dimension {count}")
    return values


def propagating_orders(period, wavelength=1.0, *, grazing_tolerance=1e-9):
    """Enumerate normal-incidence vacuum orders, sorted by (mx,my).

    A cutoff with abs(1 - (kx**2+ky**2)/k0**2) <= grazing_tolerance raises:
    the flux normalization and channel count are ill-conditioned there. The
    tolerance acts on squared normalized transverse wave number, not angle.
    """
    period = np.asarray(period, dtype=float)
    wavelength = _positive(wavelength, "wavelength")
    if period.shape != (2,) or not np.all(np.isfinite(period)) or np.any(period <= 0):
        raise ValueError("period must contain two finite positive lengths")
    if not np.isfinite(grazing_tolerance) or not 0 < grazing_tolerance < 1:
        raise ValueError("grazing_tolerance must lie inside (0,1)")
    k0 = 2 * np.pi / wavelength
    limits = np.ceil(period / wavelength).astype(int)
    orders = []
    for mx in range(-limits[0], limits[0] + 1):
        for my in range(-limits[1], limits[1] + 1):
            kx, ky = 2 * np.pi * np.array([mx, my]) / period
            q2 = (kx / k0)**2 + (ky / k0)**2
            if abs(1 - q2) <= grazing_tolerance:
                raise ValueError(f"Order ({mx},{my}) is at or too close to grazing cutoff")
            if q2 < 1:
                orders.append(Order(mx, my, float(kx), float(ky),
                                    float(k0 * np.sqrt(1 - q2)), float(k0)))
    return tuple(orders)


def fourier_project(fields, x, y, weights, orders):
    """Project fields at their actual coordinates onto the specified orders.

    x and y are one-dimensional coordinate arrays, weights has shape (nx,ny),
    and fields has shape (nx,ny,...). For this study the trailing dimensions
    are (4,) or (4,2), ordered Ex,Ey,Hx,Hy and optionally incident x/y columns.
    The result has shape (number_of_orders,...). Dividing by sum(weights)
    yields field amplitudes rather than area-integrated fields. Nonnegative
    endpoint or nonuniform quadrature weights are supported; coordinates are
    never reconstructed from array indices or nominal cell dimensions.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    weights = np.asarray(weights, float)
    fields = np.asarray(fields, dtype=np.complex128)
    if x.ndim != 1 or y.ndim != 1 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x and y must be finite one-dimensional coordinate arrays")
    if weights.shape != (x.size, y.size) or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be a finite (nx,ny) array")
    if np.any(weights < 0) or not weights.sum() > 0:
        raise ValueError("Quadrature weights must be nonnegative with positive total")
    if fields.ndim < 2 or fields.shape[:2] != weights.shape or not np.all(np.isfinite(fields)):
        raise ValueError("Finite fields must have leading dimensions (nx,ny)")
    orders = tuple(orders)
    if not orders:
        raise ValueError("At least one propagating order is required")
    for order in orders:
        _check_order(order)
    kx = np.array([order.kx for order in orders])
    ky = np.array([order.ky for order in orders])
    phase = np.exp(-1j * (kx[:, None, None] * x[None, :, None]
                         + ky[:, None, None] * y[None, None, :]))
    return np.tensordot(phase * (weights / weights.sum())[None], fields,
                        axes=((1, 2), (0, 1)))


def transverse_basis(order, direction=1):
    """Return real unit-vector columns (p,s), with p cross s = khat.

    p lies in the incidence plane. Its tangential radial axis is chosen with
    the first nonzero x/y coordinate positive, fixing the otherwise arbitrary
    sign between opposite orders. The zero-order axis is x. In the xz plane:
    p=(qz,0,-direction*qx), s=(0,direction,0), where q=k/k0. In particular,
    the reflected zero-order basis is (x,-y), not the incident laboratory basis.
    """
    _check_order(order)
    direction = _direction(direction)
    transverse = np.array([order.kx, order.ky], float)
    magnitude = np.linalg.norm(transverse)
    if magnitude == 0:
        radial = np.array([1.0, 0.0])
    else:
        radial = transverse / magnitude
        first = radial[0] if radial[0] != 0 else radial[1]
        if first < 0:
            radial = -radial
    signed_transverse = np.dot(transverse, radial) / order.k0
    qz = order.kz / order.k0
    p = np.array([qz * radial[0], qz * radial[1], -direction * signed_transverse])
    s = direction * np.array([-radial[1], radial[0], 0.0])
    return np.column_stack((p, s))


def electric_amplitudes(e_xy, order, direction=1):
    """Recover outgoing transverse E amplitudes from leading (Ex,Ey) data."""
    e_xy = _components(e_xy, 2)
    basis = transverse_basis(order, direction)
    return np.linalg.solve(basis[:2], e_xy.reshape(2, -1)).reshape(e_xy.shape)


def directional_amplitudes(eh_xy, order):
    """Split leading Ex,Ey,Hx,Hy data into (+z,-z) transverse E amplitudes.

    Uses the continuum vacuum relation H=khat cross E in impedance-one units.
    The two outputs have leading (p,s) dimensions. A finite-grid mismatch with
    E-only extraction is useful evidence, but can include Yee interpolation,
    numerical dispersion, and imperfect outgoing boundaries.
    """
    eh_xy = _components(eh_xy, 4)
    blocks = []
    for direction in (1, -1):
        electric = transverse_basis(order, direction)
        khat = np.array([order.kx, order.ky, direction * order.kz]) / order.k0
        magnetic = np.cross(khat, electric.T).T
        blocks.append(np.vstack((electric[:2], magnetic[:2])))
    modes = np.column_stack(blocks)
    split = np.linalg.solve(modes, eh_xy.reshape(4, -1)).reshape(eh_xy.shape)
    return split[:2], split[2:]


def normal_flux(eh_xy):
    """Continuum time-averaged +z flux: Re(Ex Hy* - Ey Hx*)/2.

    For one unit transverse-amplitude vacuum mode this is direction*kz/(2*k0).
    FDTD flux monitors additionally account for native grid staggering.
    """
    eh_xy = _components(eh_xy, 4)
    return 0.5 * np.real(eh_xy[0] * eh_xy[3].conj() - eh_xy[1] * eh_xy[2].conj())


def transport_amplitudes(amplitudes, order, direction, from_z, to_z):
    """Move transverse amplitudes between planes without changing their basis."""
    _check_order(order)
    direction = _direction(direction)
    if not np.all(np.isfinite([from_z, to_z])):
        raise ValueError("Plane positions must be finite")
    amplitudes = _components(amplitudes, 2)
    return amplitudes * np.exp(1j * direction * order.kz * (to_z - from_z))


def flux_amplitudes(amplitudes, order, incident_amplitude=1.0):
    """Normalize outgoing E to normal-incidence vacuum power amplitudes."""
    _check_order(order)
    amplitudes = _components(amplitudes, 2)
    incident_amplitude = np.asarray(incident_amplitude, complex)
    if not np.all(np.isfinite(incident_amplitude)) or np.any(incident_amplitude == 0):
        raise ValueError("Incident reference amplitudes must be finite and nonzero")
    return np.sqrt(order.kz / order.k0) * amplitudes / incident_amplitude


def face_amplitudes(e_xy, order, *, direction, monitor_z, face_z,
                    incident_amplitude, incident_z, input_face_z):
    """Return power amplitudes relative to the incident field at the input face.

    incident_amplitude is a normally incident reference E amplitude measured
    at incident_z. Using the same-output empty reference in transmission
    cancels common finite-grid vacuum transport; using the front reference
    instead agrees only in the continuum limit of the exterior propagation.
    """
    if not np.all(np.isfinite([incident_z, input_face_z])):
        raise ValueError("Incident reference positions must be finite")
    output = transport_amplitudes(electric_amplitudes(e_xy, order, direction), order,
                                  direction, monitor_z, face_z)
    input_at_face = np.asarray(incident_amplitude) * np.exp(1j * order.k0 * (input_face_z - incident_z))
    return flux_amplitudes(output, order, input_at_face)


def face_scattering(front_coeff, back_coeff, reference_fields, orders, height, gap):
    """Return (R,T), each shaped (order,output_p_s,input_x_y), at device faces.

    front_coeff and back_coeff have shape (order,4,2), using Ex,Ey,Hx,Hy;
    E-only arrays (order,2,2) are also accepted. reference_fields has shape
    (front_or_back,4,2), or (2,2,2) for E only. Subtract its front E field only
    from the zero reflected order. Each column is divided by its matching
    incident x/y component at the same monitor before deembedding phases.

    R uses exp[-i(kz+k0)*gap]. T uses exp[i*k0*height+i*(k0-kz)*gap]. The
    latter deliberately uses the back empty reference, preserving the earlier
    zero-order cancellation of common numerical vacuum propagation. This is
    distinct from transporting a front reference with a continuum k0 on a
    finite Yee grid; remaining order-dependent dispersion must converge.
    """
    orders = tuple(orders)
    front = np.asarray(front_coeff, complex)
    back = np.asarray(back_coeff, complex)
    reference = np.asarray(reference_fields, complex)
    for values in (front, back):
        if (values.ndim != 3 or values.shape[0] != len(orders)
                or values.shape[1] not in (2, 4) or values.shape[2] != 2
                or not np.all(np.isfinite(values))):
            raise ValueError("Plane coefficients must have shape (orders,2 or 4,2) and be finite")
    if reference.shape not in ((2, 2, 2), (2, 4, 2)) or not np.all(np.isfinite(reference)):
        raise ValueError("Reference fields must be finite with shape (2,2 or 4,2)")
    if not np.all(np.isfinite([height, gap])) or height < 0 or gap < 0:
        raise ValueError("height and gap must be finite and nonnegative")
    if not orders or sum(order.mx == order.my == 0 for order in orders) != 1:
        raise ValueError("Exactly one zero order is required")
    if len({(order.mx, order.my) for order in orders}) != len(orders):
        raise ValueError("Diffraction orders must not be duplicated")
    if not all(np.isclose(order.k0, orders[0].k0, rtol=1e-12, atol=0) for order in orders):
        raise ValueError("All orders must have the same vacuum wavelength")
    reflection, transmission = [], []
    for i, order in enumerate(orders):
        reflected = front[i, :2].copy()
        if order.mx == order.my == 0:
            reflected -= reference[0, :2]
        reflection.append(face_amplitudes(
            reflected, order, direction=-1, monitor_z=-height / 2 - gap,
            face_z=-height / 2, incident_amplitude=np.diag(reference[0, :2]),
            incident_z=-height / 2 - gap, input_face_z=-height / 2))
        transmission.append(face_amplitudes(
            back[i, :2], order, direction=1, monitor_z=height / 2 + gap,
            face_z=height / 2, incident_amplitude=np.diag(reference[1, :2]),
            incident_z=height / 2 + gap, input_face_z=-height / 2))
    return np.asarray(reflection), np.asarray(transmission)


def circular(sigma):
    """Local helicity sigma: (p+i*sigma*s)/sqrt(2), with i*khat cross E=sigma*E."""
    if sigma not in (-1, 1):
        raise ValueError("sigma must be +1 or -1")
    return np.array([1.0, 1j * sigma]) / np.sqrt(2)


def helicity_amplitudes(amplitudes, *, axis=0):
    """Project a transverse (p,s) axis onto local (+,-) helicity amplitudes."""
    values = np.moveaxis(np.asarray(amplitudes, complex), axis, 0)
    values = _components(values, 2)
    basis = np.column_stack((circular(1), circular(-1)))
    result = (basis.conj().T @ values.reshape(2, -1)).reshape(values.shape)
    return np.moveaxis(result, 0, axis)


def helicity_scattering(scattering):
    """Convert (...,output_p_s,input_x_y) matrices to output/input (+,-) bases."""
    scattering = np.asarray(scattering, complex)
    if scattering.ndim < 2 or scattering.shape[-2:] != (2, 2) or not np.all(np.isfinite(scattering)):
        raise ValueError("Scattering matrices must be finite with trailing shape (2,2)")
    basis = np.column_stack((circular(1), circular(-1)))
    return basis.conj().T @ scattering @ basis
