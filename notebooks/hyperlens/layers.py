"""Concentric isotropic layers for the two-dimensional H_z Maxwell problem.

The conventions match hyperlens.py: exp(-i omega t), mu_r=1, vacuum core and
exterior, h=H_z/H_ref, q=r h'/eps, and electric field E/(Z0 H_ref). Power per
axial length is in Z0 H_ref**2 L0, with k0 expressed in inverse L0.

Each layer is integrated separately in x=ln(r), with continuous h and q.
State vectors are renormalized at every interface and their real logarithmic
scale is retained. No unscaled transfer-matrix product is formed. This controls
exponential amplitude growth; it does not remove genuine resonance conditioning
or the cancellation of an extremely small net flux between large fields.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.special import hankel1, h1vp, jv, jvp

from evanescent import cylindrical_current, cylindrical_profile


def _real_positive(value, name):
    if np.iscomplexobj(value) and np.imag(value) != 0:
        raise ValueError(f"{name} must be real")
    value = float(np.real(value))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _integer(value, name, minimum=None):
    if np.iscomplexobj(value) and np.imag(value) != 0:
        raise ValueError(f"{name} must be an integer")
    value = float(np.real(value))
    if not np.isfinite(value) or value != np.rint(value) or abs(value) >= 2**53:
        raise ValueError(f"{name} must be an exactly representable integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _eps(value):
    value = np.asarray(value, dtype=np.complex128)
    if np.any(~np.isfinite(value)) or np.any(value == 0) or np.any(value.imag < 0):
        raise ValueError("Permittivities must be finite, nonzero, and passive")
    return value


def _scaled(value, log_scale, amplitude=1.0):
    """Apply a real logarithmic scale after combining a scalar amplitude."""
    value = np.asarray(value, dtype=np.complex128)
    amplitude = complex(amplitude)
    if not np.isfinite(amplitude):
        raise ValueError("The field amplitude must be finite")
    if amplitude == 0:
        return np.zeros_like(value)
    exponent = float(log_scale) + np.log(abs(amplitude))
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        result = value * (amplitude / abs(amplitude)) * np.exp(exponent)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("Requested field exceeds complex128 dynamic range")
    return result


def effective_tensor(eps_a, eps_b, fill_a=0.5):
    """Return the leading local (eps_r, eps_phi) for radial lamination.

    fill_a is the fraction of each radial period occupied by A, not an annular
    area fraction. This is a small-period constitutive approximation; it is not
    an exact finite-stack tensor or a guarantee of a resolved image.
    """
    ea, eb = complex(_eps(eps_a)), complex(_eps(eps_b))
    f = float(fill_a)
    if not np.isfinite(f) or not 0 <= f <= 1:
        raise ValueError("fill_a must lie in [0,1]")
    inverse = f / ea + (1-f) / eb
    if inverse == 0:
        raise ValueError("The harmonic average has a pole")
    return complex(1/inverse), complex(f*ea+(1-f)*eb)


def make_bilayer_stack(a, b, periods, eps_a, eps_b, fill_a=0.5,
                       termination="A"):
    """Return radial edges and isotropic eps for A/B or B/A unit cells.

    Both terminations have exactly the same radial fill, radii, period count,
    and constituents. A is the first material encountered moving outward for
    termination='A'; B is first for 'B'. The number of layers is 2*periods.
    """
    a, b = _real_positive(a, "a"), _real_positive(b, "b")
    n = _integer(periods, "periods", 1)
    ea, eb = complex(_eps(eps_a)), complex(_eps(eps_b))
    f = float(fill_a)
    if b <= a or not np.isfinite(f) or not 0 < f < 1:
        raise ValueError("Require b>a and 0<fill_a<1")
    if termination not in {"A", "B"}:
        raise ValueError("termination must be 'A' or 'B'")
    cell = np.linspace(a, b, n+1, dtype=np.float64)
    edges = np.empty(2*n+1, dtype=np.float64)
    edges[::2] = cell
    fraction = f if termination == "A" else 1-f
    edges[1::2] = cell[:-1] + fraction*np.diff(cell)
    pair = [ea, eb] if termination == "A" else [eb, ea]
    return edges, np.tile(np.asarray(pair, dtype=np.complex128), n)


@dataclass(frozen=True)
class LayeredMode:
    """One outgoing channel normalized to h(b)=1 before selecting a drive.

    profile and fields accept an outer amplitude so the amplitude is combined
    with each segment's logarithmic scale before exponentiation. Their default
    normalization, source coefficients, and power units match ShellMode.
    """

    m: int
    k0: float
    edges: np.ndarray
    eps: np.ndarray
    rtol: float
    atol: float
    method: str
    max_step: float
    h_inner: complex
    q_inner: complex
    transfer_dirichlet: complex
    outer_current: float
    inner_current: float
    matching_denominator: complex
    matching_condition: float
    nfev: int
    log_scale_range: tuple
    _segments: tuple = field(repr=False, compare=False)
    _inner_scaled: np.ndarray = field(repr=False, compare=False)
    _inner_log_scale: float = field(repr=False, compare=False)
    _denominator_scaled: complex = field(repr=False, compare=False)

    @property
    def a(self):
        return float(self.edges[0])

    @property
    def b(self):
        return float(self.edges[-1])

    def _radii(self, r):
        if np.iscomplexobj(r):
            if np.any(np.imag(r) != 0):
                raise ValueError("Radii must be real")
            r = np.real(r)
        r = np.asarray(r, dtype=np.float64)
        if np.any(~np.isfinite(r)) or np.any(r < self.a):
            raise ValueError("Profile queries require finite r>=a")
        return r

    def profile(self, r, outer_amplitude=1.0):
        """Return continuous h,q for r>=a, preserving the radius-array shape."""
        r = self._radii(r)
        rr = r.ravel()
        out = np.empty((2, len(rr)), dtype=np.complex128)
        indices = np.searchsorted(self.edges, rr, side="right")-1
        indices[rr == self.b] = len(self.eps)-1
        for i in np.unique(indices[rr <= self.b]):
            mask = (indices == i) & (rr <= self.b)
            sol, log_scale = self._segments[i]
            out[:, mask] = _scaled(sol.sol(np.log(rr[mask])), log_scale, outer_amplitude)
        exterior = rr > self.b
        if np.any(exterior):
            h, dh = cylindrical_profile(rr[exterior], self.m, self.k0, self.b)
            out[:, exterior] = complex(outer_amplitude)*np.asarray([h, rr[exterior]*dh])
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("The evaluated layered profile is not finite")
        return out[0].reshape(r.shape), out[1].reshape(r.shape)

    def permittivity(self, r, side="outer"):
        """Select the inner/outer material trace at exact interface radii."""
        r = self._radii(r)
        if side not in {"inner", "outer"}:
            raise ValueError("side must be 'inner' or 'outer'")
        index = np.searchsorted(self.edges, r, side="left" if side == "inner" else "right")-1
        inside = (index >= 0) & (index < len(self.eps))
        return np.where(inside, self.eps[np.clip(index, 0, len(self.eps)-1)], 1.0)

    def fields(self, r, side="outer", outer_amplitude=1.0):
        """Return H_z,E_r/Z0,E_phi/Z0, omitting exp(i*m*phi).

        At interfaces H_z and E_phi are continuous; D_r=eps*E_r is continuous.
        E_r normally jumps. side chooses its material value at exact interfaces.
        """
        r = self._radii(r)
        h, q = self.profile(r, outer_amplitude)
        return h, -self.m*h/(self.k0*self.permittivity(r, side)*r), -1j*q/(self.k0*r)

    def source_coefficients(self, S):
        """Return outer C and regular core B for h_core=S*H_|m|+B*J_|m|.

        Fixed S permits source work to change through device backaction. As in
        NB03, B and direct core flux can lose absolute accuracy for high orders
        even when C is resolved. matching_condition diagnoses the denominator,
        not the cancellation in B's numerator. Use independent loss accounting.
        """
        S = np.asarray(S, dtype=np.complex128)
        if not np.all(np.isfinite(S)):
            raise ValueError("S must be finite")
        order, z = abs(self.m), self.k0*self.a
        if np.all(self.eps == 1.0):
            return S*hankel1(order, self.k0*self.b), np.zeros_like(S)
        hs, qs = self._inner_scaled
        D = self._denominator_scaled
        C = (2j/np.pi)*S/D * np.exp(-self._inner_log_scale)
        incident, qi = hankel1(order, z), z*h1vp(order, z)
        B = S*(hs*qi-qs*incident)/D
        if not np.all(np.isfinite(C)) or not np.all(np.isfinite(B)):
            raise FloatingPointError("Source matching exceeds complex128 dynamic range")
        return np.asarray(C, dtype=np.complex128), np.asarray(B, dtype=np.complex128)

    def output_current(self, outer_amplitude=1.0):
        """Stable outgoing current; multiply by pi/k0 for integrated power."""
        C = np.asarray(outer_amplitude, dtype=np.complex128)
        if not np.all(np.isfinite(C)):
            raise ValueError("The outer amplitude must be finite")
        return np.asarray(self.outer_current*np.abs(C)**2, dtype=np.float64)

    def layer_absorption(self, outer_amplitude=1.0, quadrature_order=24):
        """Return positive absorbed power in each layer, inner to outer.

        Independent Gauss-Legendre integration is performed within every layer
        in ln(r), without crossing discontinuous permittivity interfaces.
        Increase quadrature_order to measure integration error separately.
        """
        count = _integer(quadrature_order, "quadrature_order", 2)
        nodes, weights = leggauss(count)
        result = np.zeros(len(self.eps), dtype=np.float64)
        for i, ((sol, log_scale), eps) in enumerate(zip(self._segments, self.eps)):
            if eps.imag == 0:
                continue
            lo, hi = np.log(self.edges[i:i+2])
            xx = (lo+hi)/2 + (hi-lo)/2*nodes
            h, q = _scaled(sol.sol(xx), log_scale, outer_amplitude)
            density = eps.imag*(np.abs(q)**2+self.m**2*np.abs(h)**2/abs(eps)**2)
            result[i] = np.pi/self.k0*(hi-lo)/2*np.dot(weights, density)
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("Layer absorption is not finite")
        return result

    def power_balance(self, outer_amplitude=1.0, quadrature_order=24):
        """Return radiated, Joule-absorbed, and stable total input power.

        input_power is output plus an independently evaluated volume integral.
        direct_input_power evaluates Im(h* q) at a as a cancellation-sensitive
        diagnostic; neither calculation independently verifies core source work.
        """
        C = complex(outer_amplitude)
        loss = self.layer_absorption(C, quadrature_order)
        output = float(np.pi/self.k0*self.output_current(C))
        h, q = self.profile(self.a, C)
        direct = float(np.pi/self.k0*np.imag(np.conj(h)*q))
        return {"output_power": output, "layer_absorbed_power": loss,
                "absorbed_power": float(loss.sum()), "input_power": output+float(loss.sum()),
                "direct_input_power": direct}

    def interface_residuals(self):
        """Independent one-sided dense-output h,q traces at internal interfaces.

        The residual is scaled by the larger state magnitude at each interface.
        Continuity is imposed by construction; this detects implementation or
        interpolation mistakes and must accompany independent solution tests.
        """
        result = []
        for i in range(1, len(self.eps)):
            left, ll = self._segments[i-1]
            right, lr = self._segments[i]
            shared = max(ll, lr)
            xx = np.log(self.edges[i])
            yl = _scaled(left.sol(xx), ll-shared)
            yr = _scaled(right.sol(xx), lr-shared)
            scale = max(np.max(abs(yl)), np.max(abs(yr)), 1e-300)
            result.append(np.abs(yl-yr)/scale)
        return np.asarray(result, dtype=np.float64).reshape(-1, 2)


def solve_layered_mode(m, k0, edges, eps, rtol=1e-10, atol=1e-12,
                       method="DOP853", max_step=0.05):
    """Integrate a piecewise isotropic outgoing radial channel inward.

    edges has n+1 increasing radii, eps has n passive constituent values, and
    max_step is in ln(r). The returned normalization agrees with NB03. Request
    a smaller max_step/tolerance and a separate radial method near resonances.
    """
    m, k0 = _integer(m, "m"), _real_positive(k0, "k0")
    if np.iscomplexobj(edges) and np.any(np.imag(edges) != 0):
        raise ValueError("Layer edges must be real")
    edges = np.array(np.real(edges), dtype=np.float64, copy=True)
    eps = np.array(_eps(eps), dtype=np.complex128, copy=True)
    if (edges.ndim != 1 or eps.ndim != 1 or len(eps) < 1 or len(edges) != len(eps)+1
            or np.any(~np.isfinite(edges)) or edges[0] <= 0 or np.any(np.diff(edges) <= 0)):
        raise ValueError("Require n passive layers and n+1 positive increasing edges")
    rtol, atol = _real_positive(rtol, "rtol"), _real_positive(atol, "atol")
    max_step = _real_positive(max_step, "max_step")
    if rtol >= 1 or method not in {"DOP853", "RK45", "RK23", "BDF"}:
        raise ValueError("Require rtol<1 and a supported complex ODE method")
    a, b = float(edges[0]), float(edges[-1])
    _, derivative = cylindrical_profile(b, m, k0, b)
    current = cylindrical_current(m, k0, b)
    y = np.asarray([1.0+0j, complex(b*float(np.real(derivative)), current)], dtype=np.complex128)
    log_scale, nfev = 0.0, 0
    segments = [None]*len(eps)
    scales = [0.0]
    for i in range(len(eps)-1, -1, -1):
        norm = float(np.max(np.abs(y)))
        if not np.isfinite(norm) or norm == 0:
            raise FloatingPointError("Layer state cannot be normalized")
        y /= norm
        log_scale += np.log(norm)
        scales.append(log_scale)
        ei = eps[i]

        def rhs(x, state):
            return np.asarray([ei*state[1], (m*m/ei-k0*k0*np.exp(2*x))*state[0]],
                              dtype=np.complex128)

        sol = solve_ivp(rhs, (np.log(edges[i+1]), np.log(edges[i])), y,
                        method=method, rtol=rtol, atol=atol,
                        max_step=max_step, dense_output=True)
        if not sol.success or not np.all(np.isfinite(sol.y)):
            raise RuntimeError(f"Layer {i} ODE failed: {sol.message}")
        segments[i] = (sol, float(log_scale))
        y = sol.y[:, -1].copy()
        nfev += sol.nfev
    norm = float(np.max(abs(y)))
    y /= norm
    log_scale += np.log(norm)
    scales.append(log_scale)
    hi, qi = map(complex, _scaled(y, log_scale))
    if y[0] == 0:
        raise FloatingPointError("The Dirichlet matching denominator is zero")
    transfer = complex(_scaled(1/y[0], -log_scale))
    z = k0*a
    ja, qja = jv(abs(m), z), z*jvp(abs(m), z)
    denominator = complex(ja*y[1]-qja*y[0])
    if denominator == 0 or not np.isfinite(denominator):
        raise FloatingPointError("The source matching denominator is zero or unresolved")
    condition = float((abs(ja*y[1])+abs(qja*y[0]))/abs(denominator))
    edges.setflags(write=False)
    eps.setflags(write=False)
    y.setflags(write=False)
    return LayeredMode(
        m=m, k0=k0, edges=edges, eps=eps, rtol=rtol, atol=atol,
        method=method, max_step=max_step, h_inner=hi, q_inner=qi,
        transfer_dirichlet=transfer, outer_current=current,
        inner_current=float(np.imag(np.conj(hi)*qi)),
        matching_denominator=complex(_scaled(denominator, log_scale)),
        matching_condition=condition, nfev=nfev,
        log_scale_range=(float(min(scales)), float(max(scales))),
        _segments=tuple(segments), _inner_scaled=y,
        _inner_log_scale=float(log_scale), _denominator_scaled=denominator)
