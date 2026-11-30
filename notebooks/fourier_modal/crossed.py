"""Fourier modal method for crossed gratings: a rectangular inclusion in a rectangular cell.

Conventions as in fmm.py, with the second period along y. Orders are (p, q), p = -Mx..Mx along x and
q = -My..My along y, stored with q as the slow index: i = (q + My) * (2 Mx + 1) + (p + Mx). The
fields are Psi = (Ex, Ey, Hx, Hy) with H multiplied by the impedance of vacuum, so that
curl E = i k0 H and curl H = -i k0 eps E. A layer has E' = i P H and H' = i Q E.

The three ways of writing D = eps E in Fourier space ('rule'):
  'laurent'  D_x = [[eps]] E_x and D_y = [[eps]] E_y (Laurent's rule everywhere),
  'inverse'  D_x = [[1/eps]]^-1 E_x and D_y = [[1/eps]]^-1 E_y (the inverse rule everywhere),
  'li'       D_x by the inverse rule along x and Laurent's rule along y, D_y the other way round
             (Li 1997, for edges parallel to the axes).
E_z = [[eps]]^-1 D_z in all three: E_z is tangential to every wall and continuous, so Laurent's rule
applies to D_z = eps E_z, and E_z is obtained by inverting that Laurent matrix.
"""
import numpy as np
from fmm import Modes, block_S, sqrt_branch, lamellar_coeffs, toeplitz, K0, TWO_PI


class Cell:
    """Rectangular cell (px, py) with a centered rectangular inclusion (ax, ay) of eps_in in eps_out."""

    def __init__(self, px, py, ax, ay, eps_in, eps_out):
        if not (0 < ax <= px and 0 < ay <= py):
            raise ValueError("the inclusion must fit in the cell (an inclusion as wide as the cell is allowed)")
        self.px, self.py, self.ax, self.ay = px, py, ax, ay
        self.eps_in, self.eps_out = eps_in, eps_out
        self.fx, self.fy = ax / px, ay / py


def wavevectors(cell, kx0, ky0, Mx, My, k0=K0):
    p, q = np.arange(-Mx, Mx + 1), np.arange(-My, My + 1)
    kx = kx0 + TWO_PI * p / cell.px
    ky = ky0 + TWO_PI * q / cell.py
    KX, KY = np.meshgrid(kx, ky)                     # rows: q, columns: p
    return KX.ravel(), KY.ravel()


def _blocks_2d(Cq, nq):
    """Assemble the (nq*np) x (nq*np) matrix with block (q, q') = Cq[q - q'] (Cq indexed from -(nq-1))."""
    q = np.arange(nq)
    return np.block([[Cq[a - b + nq - 1] for b in q] for a in q])


def laurent_2d(cell, f_in, f_out, Mx, My):
    """[[f]] for f = f_in on the inclusion and f_out elsewhere."""
    nx, ny = 2 * Mx + 1, 2 * My + 1
    cx = lamellar_coeffs(1.0, 0.0, cell.fx, 2 * Mx)
    cy = lamellar_coeffs(1.0, 0.0, cell.fy, 2 * My)
    px, py = np.arange(nx), np.arange(ny)
    Tx = cx[px[:, None] - px[None, :] + 2 * Mx]
    Cq = [(f_in - f_out) * cy[k] * Tx + (f_out if k == 2 * My else 0.0) * np.eye(nx) for k in range(4 * My + 1)]
    return _blocks_2d(Cq, ny)


def li_x(cell, Mx, My):
    """D_x operator of Li (1997): inverse rule along x within each line y = const, Laurent along y."""
    nx, ny = 2 * Mx + 1, 2 * My + 1
    C_in = np.linalg.inv(toeplitz(1 / cell.eps_in, 1 / cell.eps_out, cell.fx, Mx))
    C_out = cell.eps_out * np.eye(nx)
    cy = lamellar_coeffs(1.0, 0.0, cell.fy, 2 * My)
    Cq = [(C_in - C_out) * cy[k] + (C_out if k == 2 * My else 0.0) for k in range(4 * My + 1)]
    return _blocks_2d(Cq, ny)


def li_y(cell, Mx, My):
    """D_y operator of Li (1997): inverse rule along y within each line x = const, Laurent along x."""
    nx, ny = 2 * Mx + 1, 2 * My + 1
    D_in = np.linalg.inv(toeplitz(1 / cell.eps_in, 1 / cell.eps_out, cell.fy, My))
    D_out = cell.eps_out * np.eye(ny)
    cx = lamellar_coeffs(1.0, 0.0, cell.fx, 2 * Mx)
    out = np.zeros((nx * ny, nx * ny), complex)
    for a in range(nx):                               # x-order index p
        for b in range(nx):
            k = a - b + 2 * Mx
            blk = (D_in - D_out) * cx[k] + (D_out if a == b else 0.0)
            out[a::nx, b::nx] = blk                   # rows (q, p=a), columns (q', p'=b)
    return out


def layer_PQ(eps_x, eps_y, eps_z_inv, KX, KY, k0=K0):
    """P and Q of a layer from the operators D_x = eps_x E_x, D_y = eps_y E_y, E_z = eps_z_inv D_z."""
    Kx, Ky = np.diag(KX), np.diag(KY)
    n = len(KX)
    I = np.eye(n)
    Ei = eps_z_inv
    P = np.block([[Kx @ Ei @ Ky, k0 ** 2 * I - Kx @ Ei @ Kx], [Ky @ Ei @ Ky - k0 ** 2 * I, -Ky @ Ei @ Kx]]) / k0
    Q = np.block([[-Kx @ Ky, Kx @ Kx - k0 ** 2 * eps_y], [k0 ** 2 * eps_x - Ky @ Ky, Ky @ Kx]]) / k0
    return P, Q


def layer_modes(P, Q):
    lam, W = np.linalg.eig(P @ Q)
    order = np.argsort(-lam.real)
    lam, W = lam[order], W[:, order]
    lam = np.where(np.abs(lam.imag) < 1e-11 * np.abs(lam), lam.real + 0j, lam)
    g = sqrt_branch(lam)
    V = np.linalg.solve(P, W * g)
    return Modes(np.vstack([W, V]), g, np.vstack([W, -V]), -g), lam


def uniform_modes(eps, KX, KY, k0=K0):
    """Modes of a uniform medium with E_x and E_y of each order as the basis (W = 1, which is
    legitimate because P Q is (k0^2 eps - kx^2 - ky^2) times the identity in a uniform medium)."""
    n = len(KX)
    P, Q = layer_PQ(eps * np.eye(n), eps * np.eye(n), np.eye(n) / eps, KX, KY, k0)
    g = sqrt_branch(k0 ** 2 * eps - KX ** 2 - KY ** 2)
    if np.any(np.abs(g) < 1e-9 * k0):
        raise ValueError("an order is exactly grazing (gamma = 0) in a uniform medium: P is singular")
    G = np.concatenate([g, g])
    V = np.linalg.solve(P, np.diag(G))
    I = np.eye(2 * n)
    return Modes(np.vstack([I, V]), G, np.vstack([I, -V]), -G)


def grating_modes(cell, KX, KY, Mx, My, rule="li", k0=K0):
    Ez_inv = np.linalg.inv(laurent_2d(cell, cell.eps_in, cell.eps_out, Mx, My))
    if rule == "laurent":
        ex = ey = laurent_2d(cell, cell.eps_in, cell.eps_out, Mx, My)
    elif rule == "inverse":
        ex = ey = np.linalg.inv(laurent_2d(cell, 1 / cell.eps_in, 1 / cell.eps_out, Mx, My))
    else:
        ex, ey = li_x(cell, Mx, My), li_y(cell, Mx, My)
    return layer_modes(*layer_PQ(ex, ey, Ez_inv, KX, KY, k0))


def solve(cell, depth, eps_a, eps_b, theta, phi, pol, Mx, My, rule="li", k0=K0):
    """Efficiencies of a crossed grating layer between cover eps_a and substrate eps_b.

    Incidence from the cover at polar angle theta and azimuth phi; pol 's' has E perpendicular to the
    plane of incidence, 'p' has it in the plane. Cover and substrate must be lossless dielectrics;
    the inclusion and its surroundings may absorb. Returns dict with the efficiency arrays R and T
    (per order, flattened), the absorbed fraction A = 1 - sum R - sum T, and the wavevectors."""
    for e in (eps_a, eps_b):
        if not (np.isreal(e) and np.real(e) > 0):
            raise ValueError("cover and substrate must be lossless dielectrics")
    na = np.sqrt(eps_a)
    kx0, ky0 = k0 * na * np.sin(theta) * np.cos(phi), k0 * na * np.sin(theta) * np.sin(phi)
    KX, KY = wavevectors(cell, kx0, ky0, Mx, My, k0)
    n = len(KX)
    Ma, Mb = uniform_modes(eps_a, KX, KY, k0), uniform_modes(eps_b, KX, KY, k0)
    Mg, lam = grating_modes(cell, KX, KY, Mx, My, rule, k0)
    S = block_S(Ma, [(Mg, depth)], Mb)
    c = n // 2
    a_in = np.zeros(2 * n, complex)
    if pol == "s":
        a_in[c], a_in[n + c] = -np.sin(phi), np.cos(phi)
    else:
        a_in[c], a_in[n + c] = np.cos(phi), np.sin(phi)

    def flux(Mo, amp, forward):
        F = Mo.Fp if forward else Mo.Fm
        E, H = F[:2 * n] @ amp, F[2 * n:] @ amp
        return (E[:n] * H[n:].conj() - E[n:] * H[:n].conj()).real      # per order: Re(Ex Hy* - Ey Hx*)
    s_in = flux(Ma, a_in, True)[c]
    r, t = S[0] @ a_in, S[2] @ a_in
    Rf, Tf = -flux(Ma, r, False) / s_in, flux(Mb, t, True) / s_in
    ga = sqrt_branch(k0 ** 2 * eps_a - KX ** 2 - KY ** 2)
    gb = sqrt_branch(k0 ** 2 * eps_b - KX ** 2 - KY ** 2)
    Rf = np.where(np.abs(ga.imag) < 1e-12 * k0, Rf, 0.0)
    Tf = np.where(np.abs(gb.imag) < 1e-12 * k0, Tf, 0.0)
    return dict(R=Rf, T=Tf, A=1 - Rf.sum() - Tf.sum(), KX=KX, KY=KY, lam=lam, S=S)
