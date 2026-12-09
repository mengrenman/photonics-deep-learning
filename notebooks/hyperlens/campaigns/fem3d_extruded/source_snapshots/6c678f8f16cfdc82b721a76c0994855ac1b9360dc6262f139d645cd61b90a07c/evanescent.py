"""Exact exterior fields used by the first hyperlens notebook.

All coordinates use a common length unit, and ``k`` and ``k0`` use its inverse.
The notebook takes the vacuum wavelength as one, so k0 = 2*pi. Fields have time
dependence exp(-i*omega*t).
These functions evaluate specified solutions, not a resonance or imaging solver.

The cylindrical solution is a driven, outgoing H_z harmonic with beta = 0,
normalized to one on the cylinder. No interior material is implied by specifying
its boundary trace. Its radial current is r*Im(conj(H_z)*dH_z/dr). For a
nonmagnetic exterior, physical power per axial length is this current times
pi/(omega*epsilon), including the squared magnetic-field amplitude unit.

The fiber example is an actual source-free TE01 eigenmode of a lossless step-index
fiber. It has H_z, E_phi, and H_r components, exp(i*beta*z) axial dependence, and
H_z(a) = 1. ``fields`` returns H_z, E_phi/Z0, H_r. The flux functions return the
time-averaged Poynting components divided by Z0 and by the squared magnetic-field
amplitude unit. The labels TE01 and H_z describe axial fiber propagation; they
must not be confused with the repository's two-dimensional E_z/TM convention.

Only float64 and complex128 arithmetic is used. Exponentially small cylindrical
currents are evaluated from the exact Bessel Wronskian, because subtracting
nearly collinear complex fields can lose a tiny imaginary part.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import hankel1e, jn_zeros, jv, kve


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _order(m):
    value = float(m)
    if not np.isfinite(value) or value != np.rint(value):
        raise ValueError("m must be an integer angular order for a complete cylinder")
    return abs(int(value))


def _coordinates(values, lower, name):
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < lower):
        raise ValueError(f"{name} must contain finite coordinates >= {lower}")
    return values


def planar_profile(x, k, b):
    """Return normalized exp(-q*x) and its derivative, q = sqrt(b^2-k^2).

    The complete H_z field is exp(i*b*s-q*x), with s tangent to the plane and
    x >= 0 normal to it. This function requires a genuinely evanescent b > k.
    """
    k, b = _positive(k, "k"), _positive(b, "b")
    if b <= k:
        raise ValueError("b must exceed k for the planar field to be evanescent")
    x = _coordinates(x, 0.0, "x")
    q = np.sqrt((b - k) * (b + k))
    field = np.asarray(np.exp(-q * x), dtype=np.complex128)
    return field, -q * field


def cylindrical_profile(r, m, k, R):
    """Return H_m^(1)(k*r)/H_m^(1)(k*R) and its radial derivative.

    r >= R and real k > 0 describe a lossless homogeneous exterior. Exponential
    scaling removes the common oscillatory factor before forming the ratio.
    Very large orders can still exceed float64 Bessel evaluation; those cases
    fail explicitly instead of returning a seemingly physical nonfinite field.
    """
    m, k, R = _order(m), _positive(k, "k"), _positive(R, "R")
    r = _coordinates(r, R, "r")
    z, z0 = k * r, k * R
    denominator = hankel1e(m, z0)
    if not np.isfinite(denominator) or denominator == 0:
        raise FloatingPointError("Boundary Hankel value is outside the finite float64 range")
    hm = hankel1e(m, z)
    hm_next = hankel1e(m + 1, z)
    phase = np.exp(1j * (z - z0))
    field = np.asarray((hm / denominator) * phase, dtype=np.complex128)
    derivative = np.asarray(k * ((m / z) * hm - hm_next) / denominator * phase,
                            dtype=np.complex128)
    if not np.all(np.isfinite(field)) or not np.all(np.isfinite(derivative)):
        raise FloatingPointError("Hankel profile is outside the finite float64 range")
    return field, derivative


def cylindrical_log_current(m, k, R):
    """Natural logarithm of the exact positive integrated radial current.

    This uses Im(conj(H_m)*dH_m/dr) = 2/(pi*r), not subtraction of nearly
    collinear complex numbers. It remains useful when exponentiation underflows.
    """
    m, k, R = _order(m), _positive(k, "k"), _positive(R, "R")
    boundary = hankel1e(m, k * R)
    if not np.isfinite(boundary) or boundary == 0:
        raise FloatingPointError("Boundary Hankel value is outside the finite float64 range")
    return float(np.log(2.0 / np.pi) - 2.0 * np.log(np.abs(boundary)))


def cylindrical_current(m, k, R):
    """Return constant r*Im(conj(u)*du/dr), with u(R) = 1.

    A result of zero can mean float64 underflow, not exact confinement. Use
    ``cylindrical_log_current`` when comparing extremely small leakage values.
    """
    return float(np.exp(cylindrical_log_current(m, k, R)))


def wkb_action(m, k, R):
    """Leading angular-momentum barrier action from R to |m|/k.

    I = integral_R^(|m|/k) sqrt(m^2/r^2-k^2) dr. The corresponding leading
    tunneling factor is exp(-2*I); matching and polarization set its prefactor.
    The turning radius |m|/k is the leading large-order expression, not an
    exact discontinuity in a Hankel solution.
    """
    m, k, R = _order(m), _positive(k, "k"), _positive(R, "R")
    if m <= k * R:
        raise ValueError("The angular-momentum barrier requires |m| > k*R")
    ratio = k * R / m
    return float(m * (np.arccosh(1.0 / ratio) - np.sqrt((1.0 - ratio) * (1.0 + ratio))))


@dataclass(frozen=True)
class TE01Mode:
    """Exact, lossless step-index-fiber TE01 mode, normalized by H_z(a) = 1."""

    a: float
    ncore: float
    nclad: float
    k0: float
    u: float
    w: float
    beta: float
    q: float
    kcore: float
    kout: float
    V: float

    def _mask(self, r, side):
        r = _coordinates(r, 0.0, "r")
        if side == "auto":
            core = r <= self.a
        elif side == "core":
            if np.any(r > self.a):
                raise ValueError("The core branch requires r <= a")
            core = np.ones(r.shape, dtype=bool)
        elif side == "cladding":
            if np.any(r < self.a):
                raise ValueError("The cladding branch requires r >= a")
            core = np.zeros(r.shape, dtype=bool)
        else:
            raise ValueError("side must be 'auto', 'core', or 'cladding'")
        return r, core

    def profile(self, r, side="auto"):
        """Return H_z(r) and dH_z/dr; side selects the trace at r = a."""
        r, core = self._mask(r, side)
        h = np.empty(r.shape, dtype=np.complex128)
        dh = np.empty(r.shape, dtype=np.complex128)
        denominator = jv(0, self.u)
        rc = r[core]
        h[core] = jv(0, self.u * rc / self.a) / denominator
        dh[core] = -(self.u / self.a) * jv(1, self.u * rc / self.a) / denominator
        rr = r[~core]
        scale = np.exp(-self.q * (rr - self.a)) / kve(0, self.w)
        h[~core] = kve(0, self.q * rr) * scale
        dh[~core] = -self.q * kve(1, self.q * rr) * scale
        return h, dh

    def fields(self, r, side="auto"):
        """Return H_z, E_phi/Z0, H_r with axial factor exp(i*beta*z) omitted."""
        r, core = self._mask(r, side)
        h, dh = self.profile(r, side)
        # The transverse Helmholtz coefficient changes sign in the cladding.
        g = np.where(core, (self.u / self.a)**2, -self.q**2)
        ephi = -1j * self.k0 * dh / g
        hr = 1j * self.beta * dh / g
        return h, ephi, hr

    def radial_flux(self, r, side="auto"):
        """Return S_r/(Z0*H_ref^2); it vanishes for this exact guided mode."""
        h, ephi, _ = self.fields(r, side)
        return 0.5 * np.real(ephi * np.conj(h))

    def axial_flux(self, r, side="auto"):
        """Return S_z/(Z0*H_ref^2), positive for beta > 0."""
        _, ephi, hr = self.fields(r, side)
        return -0.5 * np.real(ephi * np.conj(hr))

    def interface_residuals(self):
        """Relative field jumps across r = a, with a unit absolute scale floor."""
        inner = self.fields(self.a, side="core")
        outer = self.fields(self.a, side="cladding")
        names = ("Hz", "Ephi_over_Z0", "Hr")
        return {name: float(np.abs(a - b) / max(1.0, float(np.abs(a)), float(np.abs(b))))
                for name, a, b in zip(names, inner, outer)}


def solve_te01(a=0.75, ncore=1.5, nclad=1.0, k0=2.0 * np.pi):
    """Solve the first TE radial branch without a weak-guidance approximation.

    The TE01 cutoff is V = j_(0,1). The root lies between j_(0,1) and
    min(V, j_(1,1)). A pole-free form of the characteristic equation is used:
    w*[K0(w)/K1(w)]*J1(u) + u*J0(u) = 0, where w^2 = V^2-u^2.
    Modified-Bessel ratios use exponential scaling. This routine returns the
    first TE branch even if higher branches also exist for a larger V.
    """
    a, ncore = _positive(a, "a"), _positive(ncore, "ncore")
    nclad, k0 = _positive(nclad, "nclad"), _positive(k0, "k0")
    if ncore <= nclad:
        raise ValueError("A dielectric step-index guide requires ncore > nclad")
    V = k0 * a * np.sqrt((ncore - nclad) * (ncore + nclad))
    j01, j11 = float(jn_zeros(0, 1)[0]), float(jn_zeros(1, 1)[0])
    if V <= j01 * (1.0 + 1e-12):
        raise ValueError("TE01 requires V above its j_(0,1) cutoff by a resolvable margin")

    def characteristic(u):
        w = np.sqrt(max(0.0, (V - u) * (V + u)))
        ratio_term = 0.0 if w == 0.0 else w * kve(0, w) / kve(1, w)
        return ratio_term * jv(1, u) + u * jv(0, u)

    u = float(brentq(characteristic, j01, min(V, j11), xtol=2e-14, rtol=1e-14))
    w = float(np.sqrt((V - u) * (V + u)))
    q = w / a
    kout, kcore = k0 * nclad, k0 * ncore
    beta = float(np.hypot(kout, q))
    return TE01Mode(a=a, ncore=ncore, nclad=nclad, k0=k0, u=u, w=w,
                    beta=beta, q=q, kcore=kcore, kout=kout, V=float(V))
