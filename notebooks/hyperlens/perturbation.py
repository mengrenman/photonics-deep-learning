"""First-order shape response of concentric isotropic H_z interfaces.

The perturbed interfaces are r_j + delta*w_j*cos(N*(phi-angle)). The returned
derivatives are with respect to delta, at delta=0; this is not a nonlinear
solver. Fields use exp(-i omega t), h=H_z/H_star, q=r*h'/epsilon, and the
power units of layers.py. The source coefficients multiply outgoing core
Hankel functions. Exterior coefficients normalize the outgoing Hankel basis at
the original b; after deformation this is a basis reference, not necessarily
an observation circle lying entirely in vacuum.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.special import jv, jvp

from layers import solve_layered_mode


@dataclass
class _Regular:
    edges: np.ndarray
    segments: tuple
    normalization: float
    initial: np.ndarray

    def profile(self, radii):
        r = np.asarray(radii, float)
        if np.any(r < self.edges[0]) or np.any(r > self.edges[-1]):
            raise ValueError("Regular-state samples must lie within the original annulus.")
        flat = r.ravel()
        index = np.clip(np.searchsorted(self.edges, flat, side="right")-1, 0, len(self.segments)-1)
        state = np.empty((2, flat.size), complex)
        for i in np.unique(index):
            mask = index == i
            state[:, mask] = self.segments[i].sol(np.log(flat[mask]))
        return state[0].reshape(r.shape), state[1].reshape(r.shape)


def _regular_solution(order, k0, edges, eps, rtol, atol, max_step):
    z = k0*edges[0]
    y = np.array([jv(order, z), z*jvp(order, z)], complex)
    normalization = float(np.max(abs(y)))
    if normalization == 0:
        raise FloatingPointError("Regular core state underflowed.")
    y /= normalization
    initial, segments = y.copy(), []
    for i, epsilon in enumerate(eps):
        def rhs(x, state):
            return np.array([epsilon*state[1],
                             (order**2/epsilon-k0**2*np.exp(2*x))*state[0]], complex)
        solution = solve_ivp(rhs, np.log(edges[i:i+2]), y, method="DOP853",
                             rtol=rtol, atol=atol, max_step=max_step, dense_output=True)
        if not solution.success:
            raise RuntimeError(solution.message)
        segments.append(solution)
        y = solution.y[:, -1]
    return _Regular(edges, tuple(segments), normalization, initial)


class CorrugatedStack:
    """Linearized interface response on a declared finite angular basis.

    Matrices map fixed core source amplitudes S to outer field amplitudes C
    and reflected regular-core coefficients B. Radial solves are shared by
    opposite signed orders; the shape coupling retains their signed labels.
    Interface weights permit a separate single-interface validation control.
    """

    def __init__(self, orders, k0, edges, eps, harmonic, angle=0., weights=None,
                 rtol=2e-11, atol=2e-13, max_step=.025):
        raw = np.asarray(orders)
        if (raw.ndim != 1 or len(raw) == 0 or np.any(raw != np.rint(raw))
                or len(np.unique(raw)) != len(raw)):
            raise ValueError("Orders must be a nonempty vector of distinct integers.")
        self.orders = raw.astype(int)
        if harmonic != int(harmonic) or harmonic < 0:
            raise ValueError("The harmonic must be nonnegative; zero is a radial-shift control.")
        self.harmonic, self.angle, self.k0 = int(harmonic), float(angle), float(k0)
        self.edges, self.eps = np.asarray(edges, float), np.asarray(eps, complex)
        self.weights = np.ones(len(self.edges)) if weights is None else np.asarray(weights, float)
        if self.weights.shape != self.edges.shape or not np.all(np.isfinite(self.weights)):
            raise ValueError("One finite displacement weight is required per interface.")
        self.modes, self.regular = {}, {}
        for order in np.unique(abs(self.orders)):
            mode = solve_layered_mode(order, k0, edges, eps, rtol=rtol, atol=atol, max_step=max_step)
            self.modes[int(order)] = mode
            self.regular[int(order)] = _regular_solution(order, k0, self.edges, self.eps,
                                                         rtol, atol, max_step)
        count, interfaces = len(self.orders), len(self.edges)
        self.circular_outer = np.empty(count, complex)
        self.circular_core = np.empty(count, complex)
        self.base_h, self.base_q = np.empty((count, interfaces), complex), np.empty((count, interfaces), complex)
        self.jump_h = np.zeros((count, count, interfaces), complex)
        self.jump_q = np.zeros_like(self.jump_h)
        self.outer_contributions = np.zeros_like(self.jump_h)
        self.regular_contributions = np.zeros_like(self.jump_h)
        eps_full = np.r_[1+0j, self.eps, 1+0j]
        jump_eps, jump_inverse = np.diff(eps_full), np.diff(1/eps_full)
        for i, m in enumerate(self.orders):
            mode = self.modes[abs(int(m))]
            c, b = mode.source_coefficients(1.)
            self.circular_outer[i], self.circular_core[i] = c, b
            self.base_h[i], self.base_q[i] = mode.profile(self.edges, c)
        for out_index, n in enumerate(self.orders):
            mode, regular = self.modes[abs(int(n))], self.regular[abs(int(n))]
            uh, uq = mode.profile(self.edges)
            vh, vq = regular.profile(self.edges)
            denominator = regular.initial[0]*mode.q_inner-regular.initial[1]*mode.h_inner
            for in_index, m in enumerate(self.orders):
                difference = int(n-m)
                if abs(difference) != self.harmonic:
                    continue
                fourier_shape = (1. if self.harmonic == 0 else .5)*np.exp(-1j*difference*self.angle)*self.weights
                dh = -fourier_shape*jump_eps*self.base_q[in_index]/self.edges
                dq = -fourier_shape*m*n*jump_inverse*self.base_h[in_index]/self.edges
                self.jump_h[out_index, in_index] = dh
                self.jump_q[out_index, in_index] = dq
                self.outer_contributions[out_index, in_index] = (vh*dq-vq*dh)/denominator
                self.regular_contributions[out_index, in_index] = (uh*dq-uq*dh)/denominator
        self.outer_derivative = self.outer_contributions.sum(axis=-1)
        self.core_derivative = self.regular_contributions.sum(axis=-1)
        for i, m in enumerate(self.orders):
            self.core_derivative[i] /= self.regular[abs(int(m))].normalization
        self.currents = np.array([self.modes[abs(int(m))].outer_current for m in self.orders])

    @property
    def b(self):
        return float(self.edges[-1])

    def coefficients(self, source, delta=0.):
        source = np.asarray(source, complex)
        if source.shape != self.orders.shape or not np.all(np.isfinite(source)):
            raise ValueError("One finite source amplitude is required for each angular order.")
        return (self.circular_outer*source+delta*(self.outer_derivative@source),
                self.circular_core*source+delta*(self.core_derivative@source))

    def correction_profile(self, radii, source, side="outer"):
        """Return h1,q1 in each original layer, with declared interface traces."""
        r = np.atleast_1d(np.asarray(radii, float))
        if r.ndim != 1 or side not in {"inner", "outer"}:
            raise ValueError("Use a one-dimensional radius vector and inner/outer trace.")
        source = np.asarray(source, complex)
        cc = np.einsum("nmj,m->nj", self.outer_contributions, source)
        aa = np.einsum("nmj,m->nj", self.regular_contributions, source)
        left = self.edges[None, :] <= r[:, None] if side == "outer" else self.edges[None, :] < r[:, None]
        h, q = np.empty((len(self.orders), len(r)), complex), np.empty((len(self.orders), len(r)), complex)
        for i, n in enumerate(self.orders):
            uh, uq = self.modes[abs(int(n))].profile(r)
            vh, vq = self.regular[abs(int(n))].profile(r)
            c = left@cc[i]
            a = (~left)@aa[i]
            h[i], q[i] = uh*c+vh*a, uq*c+vq*a
        return h, q

    def power_variations(self, source, quadrature_order=32, angular_samples=None):
        """Independently integrate the first variation of Joule loss.

        Returns zeroth and first coefficients, not an all-orders energy budget.
        Moving-interface terms use both material traces of the base field.
        The source is fixed, so its work changes through the regular core field.
        """
        source = np.asarray(source, complex)
        c0, b0 = self.coefficients(source)
        c1, b1 = self.outer_derivative@source, self.core_derivative@source
        source0 = float(2/self.k0*np.sum(abs(source)**2+np.real(source.conj()*b0)))
        source1 = float(2/self.k0*np.real(np.vdot(source, b1)))
        output0 = float(np.pi/self.k0*np.sum(self.currents*abs(c0)**2))
        output1 = float(2*np.pi/self.k0*np.real(np.sum(self.currents*c0.conj()*c1)))
        nodes, weights = leggauss(quadrature_order)
        loss0, loss1_bulk = 0., 0.
        for j, epsilon in enumerate(self.eps):
            if epsilon.imag == 0:
                continue
            lo, hi = np.log(self.edges[j:j+2])
            xx = (hi+lo)/2+(hi-lo)/2*nodes
            r = np.exp(xx)
            h0, q0 = np.empty((len(source), len(r)), complex), np.empty((len(source), len(r)), complex)
            for i, m in enumerate(self.orders):
                h0[i], q0[i] = self.modes[abs(int(m))].profile(r, c0[i])
            h1, q1 = self.correction_profile(r, source)
            factor = self.orders[:, None]**2/abs(epsilon)**2
            d0 = epsilon.imag*np.sum(abs(q0)**2+factor*abs(h0)**2, axis=0)
            d1 = epsilon.imag*np.real(np.sum(q0.conj()*q1+factor*h0.conj()*h1, axis=0))
            loss0 += np.pi/self.k0*(hi-lo)/2*np.dot(weights, d0)
            loss1_bulk += 2*np.pi/self.k0*(hi-lo)/2*np.dot(weights, d1)
        count = 4*int(np.max(abs(self.orders)))+2*self.harmonic+9 if angular_samples is None else int(angular_samples)
        phi = 2*np.pi*np.arange(count)/count
        waves = np.exp(1j*np.outer(phi, self.orders))
        shape = np.cos(self.harmonic*(phi-self.angle))
        h_boundary = self.base_h*source[:, None]
        q_boundary = self.base_q*source[:, None]
        q_phi = waves@q_boundary
        angular_h = waves@(self.orders[:, None]*h_boundary)
        eps_full = np.r_[1+0j, self.eps, 1+0j]
        loss1_surface = 0.
        for j, radius in enumerate(self.edges):
            ei, eo = eps_full[j:j+2]
            density = ((ei.imag-eo.imag)*abs(q_phi[:, j])**2
                       +(ei.imag/abs(ei)**2-eo.imag/abs(eo)**2)*abs(angular_h[:, j])**2)
            loss1_surface += self.weights[j]*np.pi/(self.k0*radius)*np.mean(shape*density)
        loss1 = loss1_bulk+loss1_surface
        return {"source_0": source0, "source_1": source1, "output_0": output0,
                "output_1": output1, "absorption_0": float(loss0), "absorption_1": float(loss1),
                "absorption_1_bulk": float(loss1_bulk), "absorption_1_surface": float(loss1_surface),
                "balance_0": float(source0-output0-loss0),
                "balance_1": float(source1-output1-loss1)}
