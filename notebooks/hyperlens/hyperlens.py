"""Exact radial channels of a finite, homogeneous anisotropic annulus.

The shell a <= r <= b has constant cylindrical tensor components eps_r and
eps_phi; both the core and exterior are vacuum. The field is H_z(r) exp(i*m*phi)
with exp(-i*omega*t) time dependence, mu_r = 1, and k0 in inverse length units.
This is a monochromatic local constitutive model, not a layered-material or
broadband material model. Complex permittivities must be passive (Im eps >= 0).

The radial state is h = H_z and q = r*h'/eps_phi. In x = ln(r), its equations
are h_x = eps_phi*q and q_x = (m^2/eps_r-k0^2*r^2)*h. Each channel is normalized
by its outgoing exterior boundary value h(b) = 1. The Wronskian supplies the
small imaginary part of q(b), avoiding cancellation in a Hankel derivative.

Coordinates use a common length unit L0; the notebooks use L0 = lambda0 and
k0 = 2*pi. Electric fields are E/Z0, in the same amplitude units as H_z.
Current Im(conj(h)*q) multiplied by pi/k0 is outward power per axial length
in units Z0*H_ref^2*L0. All arithmetic is float64 or complex128.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import hankel1, h1vp, jv, jvp

from evanescent import cylindrical_current, cylindrical_profile


def _positive(value, name, *, allow_infinite=False):
    value = float(value)
    if value <= 0 or np.isnan(value) or (not allow_infinite and not np.isfinite(value)):
        raise ValueError(f"{name} must be positive and finite")
    return value


def _order(m):
    value = float(m)
    if not np.isfinite(value) or value != np.rint(value) or abs(value) >= 2**53:
        raise ValueError("m must be an exactly representable integer angular order")
    return int(value)


def _permittivity(value, name):
    value = complex(value)
    if not np.isfinite(value) or value == 0 or value.imag < 0:
        raise ValueError(f"{name} must be finite, nonzero, and passive")
    return value


def _coordinates(r, lower):
    if np.iscomplexobj(r):
        if np.any(np.imag(r) != 0):
            raise ValueError("r must be real")
        r = np.real(r)
    r = np.asarray(r, dtype=np.float64)
    if not np.all(np.isfinite(r)) or np.any(r < lower):
        raise ValueError(f"r must contain finite radii >= {lower}")
    return r


def _finite_complex(value, name):
    value = np.asarray(value, dtype=np.complex128)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class ShellMode:
    """One outgoing annulus channel with h(b) = 1, before choosing a drive.

    ``transfer_dirichlet`` maps the imposed h(a) to the outgoing h(b).
    ``source_coefficients`` instead fixes a core-source Hankel coefficient.
    These are physically different drive conditions. ``inner_current`` is a
    direct numerical flux diagnostic; it can lose relative accuracy when large
    nearly standing fields cancel. ``outer_current`` uses the exact Wronskian.
    """

    m: int
    k0: float
    a: float
    b: float
    eps_r: complex
    eps_phi: complex
    rtol: float
    atol: float
    method: str
    max_step: float
    h_inner: complex
    q_inner: complex
    transfer_dirichlet: complex
    outer_current: float
    inner_current: float
    nfev: int
    matching_denominator: complex
    matching_condition: float
    _solution: object = field(repr=False, compare=False)

    def profile(self, r):
        """Return h(r), q(r) in the shell and exterior, preserving input shape."""
        r = _coordinates(r, self.a)
        radii = r.reshape(-1)
        shell = radii <= self.b
        h = np.empty(radii.shape, dtype=np.complex128)
        q = np.empty_like(h)
        if np.any(shell):
            h[shell], q[shell] = self._solution.sol(np.log(radii[shell]))
        if np.any(~shell):
            hout, dhout = cylindrical_profile(radii[~shell], self.m, self.k0, self.b)
            h[~shell], q[~shell] = hout, radii[~shell] * dhout
        if not np.all(np.isfinite(h)) or not np.all(np.isfinite(q)):
            raise FloatingPointError("The evaluated shell profile is not finite")
        return h.reshape(r.shape), q.reshape(r.shape)

    def fields(self, r, side="auto"):
        """Return H_z, E_r/Z0, E_phi/Z0, with exp(i*m*phi) omitted.

        The default trace at b is the shell trace. ``side='exterior'`` permits
        the vacuum trace at b; ``side='shell'`` restricts queries to [a,b].
        H_z, E_phi, and D_r are continuous there, while E_r generally jumps.
        """
        r = _coordinates(r, self.a)
        if side == "auto":
            shell = r <= self.b
        elif side == "shell":
            if np.any(r > self.b):
                raise ValueError("The shell trace requires a <= r <= b")
            shell = np.ones(r.shape, dtype=bool)
        elif side == "exterior":
            if np.any(r < self.b):
                raise ValueError("The exterior trace requires r >= b")
            shell = np.zeros(r.shape, dtype=bool)
        else:
            raise ValueError("side must be 'auto', 'shell', or 'exterior'")
        h, q = self.profile(r)
        eps_r = np.where(shell, self.eps_r, 1.0)
        er = -self.m * h / (self.k0 * eps_r * r)
        ephi = -1j * q / (self.k0 * r)
        return h, er, ephi

    def source_coefficients(self, S):
        """Match a fixed core-source coefficient, returning outer C and core B.

        In the source-free part of the vacuum core, h = S*H_|m|^(1)(k0*r)
        + B*J_|m|(k0*r). The shell/exterior field is C times this object's
        profile. S can be a scalar or an array. Fixed S does not fix the power
        supplied by the source: interference with B changes its net work.
        The exact vacuum identity is used when both shell components are one.
        Otherwise B's numerator can lose absolute accuracy at high order;
        matching_condition diagnoses the denominator only. Source work inferred
        from Re(conj(S)*B) needs a separate cancellation/convergence check.
        """
        S = _finite_complex(S, "S")
        order, z = abs(self.m), self.k0 * self.a
        if self.eps_r == 1.0 and self.eps_phi == 1.0:
            # Analytically identical media have no reflected regular component.
            C = S * hankel1(order, self.k0 * self.b)
            if not np.all(np.isfinite(C)):
                raise FloatingPointError("The vacuum source amplitude is not finite")
            return np.asarray(C, dtype=np.complex128), np.zeros_like(S)
        incident = hankel1(order, z)
        qincident = z * h1vp(order, z)
        C = (2j / np.pi) * S / self.matching_denominator
        B = S * (self.h_inner * qincident - self.q_inner * incident) \
            / self.matching_denominator
        if not np.all(np.isfinite(C)) or not np.all(np.isfinite(B)):
            raise FloatingPointError("Core-source matching produced a nonfinite amplitude")
        return np.asarray(C, dtype=np.complex128), np.asarray(B, dtype=np.complex128)

    def output_current(self, outer_amplitude=1.0):
        """Return stable exterior current J_b*|C|^2 for an outer amplitude C."""
        C = _finite_complex(outer_amplitude, "outer_amplitude")
        return np.asarray(self.outer_current * np.abs(C)**2, dtype=np.float64)

    def power_balance(self, outer_amplitude=1.0):
        """Return input/output power and their difference for an outer amplitude.

        This difference is a flux diagnostic, not an independent absorption
        calculation. Integrate ``absorption_density`` over ln(r) to check loss.
        Near a strong elliptic barrier, direct input flux can lose precision.
        """
        C = _finite_complex(outer_amplitude, "outer_amplitude")
        scale = np.pi / self.k0 * np.abs(C)**2
        incoming = scale * self.inner_current
        outgoing = scale * self.outer_current
        return {"input_power": incoming, "output_power": outgoing,
                "absorbed_power": incoming - outgoing}

    def absorption_density(self, r):
        """Return nonnegative current loss per dln(r) for the normalized mode.

        The integrand is Im(eps_phi)*|q|^2 +
        m^2*Im(eps_r)/|eps_r|^2*|h|^2. Multiplying its log-radius integral by
        pi/k0 and |C|^2 yields absorbed power in the same units as power_balance.
        """
        r = _coordinates(r, self.a)
        if np.any(r > self.b):
            raise ValueError("Absorption is evaluated only within the shell")
        h, q = self.profile(r)
        return (self.eps_phi.imag * np.abs(q)**2
                + self.m**2 * self.eps_r.imag / abs(self.eps_r)**2 * np.abs(h)**2)


def solve_shell_mode(m, k0, a, b, eps_r, eps_phi, rtol=1e-10, atol=1e-12,
                     method="DOP853", max_step=0.05):
    """Integrate one outgoing shell channel inward in log radius.

    ``max_step`` is a step in ln(r), not in r. ``rtol`` and ``atol`` control
    the two complex state components. ``matching_condition`` records the
    cancellation factor of the fixed-source matching denominator; a finite
    solution is not, by itself, evidence of convergence near a resonance.
    """
    m = _order(m)
    k0, a, b = _positive(k0, "k0"), _positive(a, "a"), _positive(b, "b")
    if b <= a:
        raise ValueError("The outer radius b must exceed a")
    eps_r = _permittivity(eps_r, "eps_r")
    eps_phi = _permittivity(eps_phi, "eps_phi")
    rtol, atol = _positive(rtol, "rtol"), _positive(atol, "atol")
    if rtol >= 1:
        raise ValueError("rtol must be smaller than one")
    max_step = _positive(max_step, "max_step", allow_infinite=True)
    if method not in {"DOP853", "RK45", "RK23", "BDF"}:
        raise ValueError("method must support complex states: DOP853, RK45, RK23, or BDF")

    _, exterior_derivative = cylindrical_profile(b, m, k0, b)
    outer_current = cylindrical_current(m, k0, b)
    outer_q = complex(b * float(np.real(exterior_derivative)), outer_current)

    def rhs(x, y):
        r = np.exp(x)
        return np.asarray([eps_phi * y[1], (m*m / eps_r - k0*k0*r*r) * y[0]],
                          dtype=np.complex128)

    solution = solve_ivp(rhs, (np.log(b), np.log(a)),
                         np.asarray([1.0 + 0j, outer_q], dtype=np.complex128),
                         method=method, rtol=rtol, atol=atol,
                         max_step=max_step, dense_output=True)
    if not solution.success or not np.all(np.isfinite(solution.y)):
        raise RuntimeError(f"The shell ODE did not converge: {solution.message}")
    h_inner, q_inner = map(complex, solution.y[:, -1])
    if h_inner == 0:
        raise FloatingPointError("The inner Dirichlet transfer denominator is zero")
    transfer = 1.0 / h_inner
    order, z = abs(m), k0 * a
    regular, qregular = jv(order, z), z * jvp(order, z)
    denominator = complex(regular * q_inner - qregular * h_inner)
    if not np.isfinite(denominator) or denominator == 0 or not np.isfinite(transfer):
        raise FloatingPointError("A shell matching denominator is zero or nonfinite")
    condition = float((abs(regular * q_inner) + abs(qregular * h_inner))
                      / abs(denominator))
    return ShellMode(m=m, k0=k0, a=a, b=b, eps_r=eps_r, eps_phi=eps_phi,
                     rtol=rtol, atol=atol, method=method, max_step=max_step,
                     h_inner=h_inner, q_inner=q_inner,
                     transfer_dirichlet=complex(transfer), outer_current=outer_current,
                     inner_current=float(np.imag(np.conj(h_inner) * q_inner)),
                     nfev=solution.nfev, matching_denominator=denominator,
                     matching_condition=condition, _solution=solution)
