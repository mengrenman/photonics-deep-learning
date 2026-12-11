"""Angular harmonics and exact vacuum propagation for the second notebook.

The convention is H_z(r, phi, t) = Re[sum_m c_m(r) exp(i*m*phi-i*omega*t)].
Boundary coefficients are c_m(R). The exterior is homogeneous vacuum, k = k0,
and each harmonic is outgoing. Electric fields are returned as E/Z0 in the
same magnetic-field units as H_z. Coordinates use a common length unit L0;
wave numbers use its inverse. The notebooks set L0 = lambda0 and k0 = 2*pi.

These functions specify an exterior field by its boundary trace; they do not
solve for an interior source, a material device, or an imaging measurement.
Only float64 and complex128 arithmetic is used. Stable spectral fluxes reuse
the exact cylindrical Wronskian from Notebook 01.
"""

import numpy as np

from evanescent import cylindrical_current, cylindrical_profile


def _real_vector(values, name):
    if np.iscomplexobj(values):
        if np.any(np.imag(values) != 0):
            raise ValueError(f"{name} must be real")
        values = np.real(values)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a one-dimensional finite real array")
    return values


def _modes(coeff, orders, *, vector=False):
    orders = _real_vector(orders, "orders")
    if orders.size == 0 or np.any(orders != np.rint(orders)):
        raise ValueError("orders must contain at least one integer angular order")
    if np.any(np.abs(orders) >= 2**53):
        raise ValueError("orders must be exactly representable float64 integers")
    orders = orders.astype(np.int64)
    if np.unique(orders).size != orders.size:
        raise ValueError("orders must contain distinct angular orders")
    coeff = np.asarray(coeff, dtype=np.complex128)
    if coeff.ndim < 1 or coeff.shape[-1] != orders.size:
        raise ValueError("The last coefficient axis must match orders")
    if vector and coeff.ndim != 1:
        raise ValueError("Boundary coefficients must be a one-dimensional array")
    if not np.all(np.isfinite(coeff)):
        raise ValueError("coefficients must be finite")
    return coeff, orders


def _geometry(k, R):
    k, R = float(k), float(R)
    if not np.isfinite(k) or k <= 0 or not np.isfinite(R) or R <= 0:
        raise ValueError("k and R must be finite and positive")
    return k, R


def angular_orders(M):
    """Return the integer vector [-M, ..., M] for a nonnegative cutoff M."""
    value = float(M)
    if not np.isfinite(value) or value < 0 or value != np.rint(value):
        raise ValueError("M must be a nonnegative integer")
    if value >= 2**53:
        raise ValueError("M must be an exactly representable float64 integer")
    return np.arange(-int(value), int(value) + 1, dtype=np.int64)


def project_uniform(values, M):
    """Project samples at phi_j = 2*pi*j/N onto orders -M through M.

    Returns a coefficient vector in ``angular_orders(M)`` order. The discrete
    convention is a_m = sum_j values_j*exp(-i*m*phi_j)/N. N >= 2*M+1 prevents
    duplicate retained Fourier bins; it does not remove aliasing from an
    undersampled non-band-limited boundary field. Check sampling separately.
    """
    orders = angular_orders(M)
    values = np.asarray(values, dtype=np.complex128)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("values must be a one-dimensional finite sample array")
    if values.size < orders.size:
        raise ValueError("The sample count must be at least 2*M+1")
    transformed = np.fft.fft(values) / values.size
    return np.asarray(transformed[orders % values.size], dtype=np.complex128)


def reconstruct(coeff, orders, phi):
    """Evaluate sum_m coeff[..., m]*exp(i*m*phi), retaining batch axes."""
    coeff, orders = _modes(coeff, orders)
    phi = _real_vector(phi, "phi")
    basis = np.exp(1j * orders[:, None] * phi[None, :])
    return np.asarray(np.einsum("...m,mp->...p", coeff, basis), dtype=np.complex128)


def rotate_coefficients(coeff, orders, alpha):
    """Actively rotate by alpha: the new field is f(phi-alpha).

    An angular harmonic exp(i*m*phi) acquires exp(-i*m*alpha). Angles are in
    radians; alpha is a scalar. Leading coefficient batch axes are preserved.
    """
    coeff, orders = _modes(coeff, orders)
    alpha = float(alpha)
    if not np.isfinite(alpha):
        raise ValueError("alpha must be finite")
    return np.asarray(coeff * np.exp(-1j * orders * alpha), dtype=np.complex128)


def propagate_modes(r, coeff, orders, k, R):
    """Return outgoing radial coefficients and derivatives, shape (nr, nm).

    Each boundary coefficient is multiplied by H_m^(1)(k*r)/H_m^(1)(k*R).
    r is a one-dimensional radius array with r >= R. Negative integer orders
    share the same normalized radial profile as their positive counterparts.
    """
    coeff, orders = _modes(coeff, orders, vector=True)
    k, R = _geometry(k, R)
    r = _real_vector(r, "r")
    if np.any(r < R):
        raise ValueError("All exterior radii must satisfy r >= R")
    field = np.empty((r.size, orders.size), dtype=np.complex128)
    derivative = np.empty_like(field)
    for order in np.unique(np.abs(orders)):
        profile, dprofile = cylindrical_profile(r, int(order), k, R)
        columns = np.abs(orders) == order
        field[:, columns] = profile[:, None] * coeff[None, columns]
        derivative[:, columns] = dprofile[:, None] * coeff[None, columns]
    return field, derivative


def exterior_fields(r, phi, coeff, orders, k, R):
    """Return H_z, E_r/Z0, E_phi/Z0, each with shape (nr, nphi).

    Maxwell's equations with exp(-i*omega*t) give E_r/Z0 = -m*c_m/(k*r)
    and E_phi/Z0 = -i*c_m'/k for each vacuum harmonic. Interference among
    harmonics is retained, including locally inward Poynting flow when present.
    """
    coeff, orders = _modes(coeff, orders, vector=True)
    k, R = _geometry(k, R)
    r = _real_vector(r, "r")
    c, dc = propagate_modes(r, coeff, orders, k, R)
    hz = reconstruct(c, orders, phi)
    er = reconstruct(-orders[None, :] * c / (k * r[:, None]), orders, phi)
    ephi = reconstruct(-1j * dc / k, orders, phi)
    return hz, er, ephi


def _weighted_currents(coeff, orders, k, R):
    coeff, orders = _modes(coeff, orders, vector=True)
    k, R = _geometry(k, R)
    current_by_order = {int(m): cylindrical_current(int(m), k, R)
                        for m in np.unique(np.abs(orders))}
    currents = np.asarray([current_by_order[int(abs(m))] for m in orders],
                          dtype=np.float64)
    return np.abs(coeff)**2 * currents, orders, k


def radial_power_spectral(coeff, orders, k, R):
    """Return the radius-independent outward power pi/k*sum_m |a_m|^2*J_m.

    Here J_m = r*Im(conj(u_m)*u_m') for u_m(R) = 1. The physical power per
    axial length is this value times Z0*H_ref^2*L0. This stable expression is
    the full-circle integral of 0.5*Re[(E_phi/Z0)*conj(H_z)]*r dphi.
    """
    weighted, _, k = _weighted_currents(coeff, orders, k, R)
    return float(np.pi / k * np.sum(weighted, dtype=np.float64))


def angular_flux_spectral(coeff, orders, k, R):
    """Return outward total axial angular-momentum flux pi/k^2*sum m|a_m|^2*J_m.

    The physical flux per axial length is this value times mu0*H_ref^2*L0^2.
    It follows from minus the Maxwell stress: integral -r^2*T_phi,r dphi,
    where normalized T_phi,r = 0.5*Re[(E_phi/Z0)*conj(E_r/Z0)]. Positive m
    carries positive outward z-angular momentum. For one mode, the physical
    angular-momentum-flux to power ratio is m/omega. This is the total flux;
    the scalar H_z expansion alone does not define a spin/orbital split.
    """
    weighted, orders, k = _weighted_currents(coeff, orders, k, R)
    return float(np.pi / k**2 * np.sum(orders * weighted, dtype=np.float64))
