"""Fourier modal method and exact modal method for lamellar gratings, written to compare them.

Shared by the notebooks in notebooks/fourier_modal. Nothing here is tuned for speed.

Conventions
-----------
Time dependence exp(-i omega t). Lengths are in free-space wavelengths, k0 = 2 pi. The grating is
periodic along x with period `period`, invariant along y, and the layers are stacked along z. Light
comes from the cover (z < 0) in the xz plane with kx0 = k0 beta0. Diffraction orders are
m = -M..M with kx_m = kx0 + 2 pi m / period.

Polarizations: "s" has E along the grooves (u = E_y), "p" has H along the grooves (u = H_y); the
grating literature calls them TE and TM. In both cases the variables continuous across a horizontal
interface are u and v = (du/dz)/w with w = 1 for s and w = eps for p, so that v is proportional to
H_x (s) or E_x (p).

A lamellar period holds a ridge of permittivity eps_r and width fill * period centered at x = 0, and
a groove of permittivity eps_g.

The scattering-matrix routines (Modes, bstar, bS_interface, block_S) are those of
notebooks/omega_d/multilayer.py, copied so that this folder stands on its own.
"""
import numpy as np

TWO_PI = 2 * np.pi
K0 = TWO_PI


# --------------------------------------------------------------------------------------------------
# Scattering matrices (as in notebooks/omega_d/multilayer.py)
# --------------------------------------------------------------------------------------------------

class Modes:
    """Modes of a z-invariant region: Psi(z) = Fp exp(i qp z) a+ + Fm exp(i qm z) a-."""

    def __init__(self, Fp, qp, Fm, qm):
        self.Fp, self.Fm = np.asarray(Fp, complex), np.asarray(Fm, complex)
        self.qp, self.qm = np.asarray(qp, complex), np.asarray(qm, complex)
        self.n = self.Fp.shape[1]

    @property
    def F(self):
        return np.hstack([self.Fp, self.Fm])


def bstar(A, B):
    """Redheffer star product for n-channel two-ports given as (X11, X12, X21, X22) of n x n blocks."""
    a11, a12, a21, a22 = A
    b11, b12, b21, b22 = B
    I = np.eye(a22.shape[0])
    D1 = np.linalg.solve(I - b11 @ a22, np.hstack([b11 @ a21, b12]))
    D2 = np.linalg.solve(I - a22 @ b11, np.hstack([a21, a22 @ b12]))
    n = a21.shape[1]
    return (a11 + a12 @ D1[:, :n], a12 @ D1[:, n:], b21 @ D2[:, :n], b22 + b21 @ D2[:, n:])


def bS_interface(L, R):
    """Scattering matrix of the interface between regions with modes L (entrance side) and R."""
    n = L.n
    X = np.linalg.solve(np.hstack([L.Fm, -R.Fp]), np.hstack([-L.Fp, R.Fm]))
    return (X[:n, :n], X[:n, n:], X[n:, :n], X[n:, n:])


def block_S(Ma, layers, Mb):
    """Scattering matrix (R, T', T, R') of the stack; layers is [(Modes, d), ...]."""
    S, prev = None, Ma
    for M, d in layers:
        I = bS_interface(prev, M)
        S = I if S is None else bstar(S, I)
        Z = np.zeros((M.n, M.n))
        S = bstar(S, (Z, np.diag(np.exp(-1j * M.qm * d)), np.diag(np.exp(1j * M.qp * d)), Z))
        prev = M
    I = bS_interface(prev, Mb)
    return I if S is None else bstar(S, I)


# --------------------------------------------------------------------------------------------------
# Fourier series of a lamellar profile
# --------------------------------------------------------------------------------------------------

def orders(M):
    return np.arange(-M, M + 1)


def kx_orders(beta0, period, M, k0=K0):
    return k0 * beta0 + TWO_PI * orders(M) / period


def lamellar_coeffs(f_ridge, f_groove, fill, n):
    """Fourier coefficients f_m, m = -n..n, of a profile equal to f_ridge on |x| < fill*period/2."""
    m = orders(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(m == 0, fill, np.sin(np.pi * m * fill) / (np.pi * np.where(m == 0, 1, m)))
    return (f_ridge - f_groove) * c + f_groove * (m == 0)


def toeplitz(f_ridge, f_groove, fill, M):
    """[[f]]: the (2M+1) x (2M+1) matrix f_{m-n} of the lamellar profile."""
    c = lamellar_coeffs(f_ridge, f_groove, fill, 2 * M)
    m = orders(M)
    return c[m[:, None] - m[None, :] + 2 * M]


# --------------------------------------------------------------------------------------------------
# Modes in the Fourier basis
# --------------------------------------------------------------------------------------------------

def sqrt_branch(z):
    """sqrt with Im >= 0, and Re >= 0 on the real axis."""
    q = np.sqrt(np.asarray(z, complex))
    flip = (q.imag < 0) | ((q.imag == 0) & (q.real < 0))
    return np.where(flip, -q, q)


def homogeneous_modes(eps, kx, pol="s", k0=K0):
    """Plane waves of a uniform medium, one per order, with unit u amplitude."""
    q = sqrt_branch(k0 ** 2 * eps - kx ** 2)
    eta = q if pol == "s" else q / eps
    I = np.eye(len(kx))
    return Modes(np.vstack([I, np.diag(1j * eta)]), q, np.vstack([I, np.diag(-1j * eta)]), -q)


def fmm_operator(eps_r, eps_g, fill, period, beta0, M, pol="s", rule="II", k0=K0):
    """(A, B) with u'' = -A u and v = B u' for the Fourier amplitudes of u in a lamellar layer.

    s: A = k0^2 [[eps]] - Kx^2, B = 1.
    p: dz u = P v and E_z ~ Q dx u, A = P (k0^2 - Kx Q Kx), B = P^-1, where
       rule[0] chooses P: 'L' Laurent [[eps]], 'I' inverse [[1/eps]]^-1  (D_x = eps E_x)
       rule[1] chooses Q: 'L' Laurent [[1/eps]], 'I' inverse [[eps]]^-1  (E_z = dx u / eps)
       'II' is the formulation of Lalanne-Morris, Granet-Guizal and Li (1996); 'LI' is the
       conventional one (as written by Moharam, Grann, Pommet and Gaylord, 1995); 'LL' uses the
       Laurent product everywhere. The rule is ignored for s."""
    if pol == "p" and rule not in ("II", "IL", "LI", "LL"):
        raise ValueError("rule must be one of 'II', 'IL', 'LI', 'LL'")
    kx = kx_orders(beta0, period, M, k0)
    Kx = np.diag(kx)
    E = toeplitz(eps_r, eps_g, fill, M)
    if pol == "s":
        return k0 ** 2 * E - Kx ** 2, np.eye(2 * M + 1)
    Einv = toeplitz(1 / eps_r, 1 / eps_g, fill, M)
    P = E if rule[0] == "L" else np.linalg.inv(Einv)
    Q = Einv if rule[1] == "L" else np.linalg.inv(E)
    A = P @ (k0 ** 2 * np.eye(2 * M + 1) - Kx @ Q @ Kx)
    return A, np.linalg.inv(P)


def modes_from_operator(A, B, real=False):
    """Modes u = W exp(+-i gamma z), v = +-B W i gamma, with gamma^2 the eigenvalues of A.

    "Forward" means Im gamma > 0, or gamma > 0 when gamma is real: the direction in which the phase
    advances or the mode decays. For a lossless layer with an indefinite B (p polarization with a
    sign-changing eps) this need not be the direction of power flow; that is harmless here because
    every layer is finite and carries both exp(+i gamma z) and exp(-i gamma z). Eigenvalues whose
    imaginary part is below 1e-11 |lambda| are taken as real, so that rounding does not decide the
    direction of a propagating mode; a physical loss that small is lost with it.

    With real=True all eigenvalues are taken as real. That is for operators whose exact eigenvalues
    are real but which are not Hermitian, such as a lossless cover or substrate in the stretched
    coordinate of `asr_grating`: there a degenerate pair (two orders with the same |kx|, as at the
    Littrow mount) can pick up an imaginary part far above rounding, and its sign would decide the
    direction of a mode in a semi-infinite medium, where it matters."""
    lam, W = np.linalg.eig(A)
    order = np.argsort(-lam.real)
    lam, W = lam[order], W[:, order]
    if real:
        lam = lam.real + 0j
    else:
        # an imaginary part at the level of rounding would decide the direction of a propagating mode
        lam = np.where(np.abs(lam.imag) < 1e-11 * np.abs(lam), lam.real + 0j, lam)
    g = sqrt_branch(lam)
    V = B @ W * (1j * g)
    return Modes(np.vstack([W, V]), g, np.vstack([W, -V]), -g), lam


def fmm_modes(eps_r, eps_g, fill, period, beta0, M, pol="s", rule="II", k0=K0):
    """Modes of a lamellar layer by the Fourier modal method; returns (Modes, eigenvalues gamma^2)."""
    return modes_from_operator(*fmm_operator(eps_r, eps_g, fill, period, beta0, M, pol, rule, k0))


# --------------------------------------------------------------------------------------------------
# Exact modes of a lamellar layer
# --------------------------------------------------------------------------------------------------

def _region(lam, eps, w, pol, k0):
    """kappa, eta and the weight for one region, and the three entire functions of the region."""
    kap = sqrt_branch(k0 ** 2 * eps - lam)
    wt = 1.0 if pol == "s" else eps
    c = np.cos(kap * w)
    with np.errstate(invalid="ignore", divide="ignore"):
        sk = np.where(np.abs(kap * w) < 1e-8, w * (1 - (kap * w) ** 2 / 6), np.sin(kap * w) / np.where(kap == 0, 1, kap))
    return kap, wt, c, sk                      # sin(kap w) / kap = sk, kap sin(kap w) = kap^2 sk


def monodromy(lam, eps_r, eps_g, fill, period, pol="s", k0=K0):
    """Transfer matrix over one period for (X, X'/w), starting at the left edge of the ridge."""
    w1, w2 = fill * period, (1 - fill) * period
    k1, a1, c1, s1 = _region(lam, eps_r, w1, pol, k0)
    k2, a2, c2, s2 = _region(lam, eps_g, w2, pol, k0)
    T1 = (c1, a1 * s1, -k1 ** 2 * s1 / a1, c1)
    T2 = (c2, a2 * s2, -k2 ** 2 * s2 / a2, c2)
    A, B, C, D = T1
    E, F, G, H = T2
    return (E * A + F * C, E * B + F * D, G * A + H * C, G * B + H * D)


def _region_scaled(lam, eps, w, pol, k0):
    """As _region, with cos(kap w) and sin(kap w)/kap multiplied by exp(-|Im kap w|). For
    |Im kap w| > 600, where cos and sin would overflow, they are formed from exponentials of modulus
    at most one; below that, cos and sin are used as they are (the exponential form would lose
    digits to cancellation for small kap w)."""
    kap = sqrt_branch(k0 ** 2 * eps - lam)
    wt = 1.0 if pol == "s" else eps
    t = kap * w
    m = np.abs(np.imag(t))
    big = m > 600
    tb, ts = np.where(big, t, 0), np.where(big, 0, t)
    ep, em = np.exp(1j * tb - m), np.exp(-1j * tb - m)  # moduli exp(-Im t - m) and exp(Im t - m)
    c = np.where(big, 0.5 * (ep + em), np.cos(ts) * np.exp(-m))
    sin_t = np.where(big, (ep - em) / 2j, np.sin(ts) * np.exp(-m))
    with np.errstate(invalid="ignore", divide="ignore"):
        sk = np.where(np.abs(t) < 1e-8, w * (1 - t ** 2 / 6) * np.exp(-m), sin_t / np.where(kap == 0, 1, kap))
    return kap, wt, c, sk, m


def dispersion(lam, eps_r, eps_g, fill, period, beta0, pol="s", k0=K0, scaled=True):
    """D(lam) = tr(monodromy)/2 - cos(kx0 period), an entire function of lam = gamma^2.

    With scaled=True it is multiplied by exp(-(|Im kap_1| w1 + |Im kap_2| w2)), a positive factor
    that does not change its zeros or its phase, and computed without overflow for any lam: the
    scaled D stays of order one. Without scaling the pieces overflow once
    |Im kap_1| w1 + |Im kap_2| w2 exceeds about 700, and D is then nan."""
    w1, w2 = fill * period, (1 - fill) * period
    if scaled:
        k1, a1, c1, s1, m1 = _region_scaled(lam, eps_r, w1, pol, k0)
        k2, a2, c2, s2, m2 = _region_scaled(lam, eps_g, w2, pol, k0)
        cos_term = np.cos(k0 * beta0 * period) * np.exp(-(m1 + m2))
    else:
        k1, a1, c1, s1 = _region(lam, eps_r, w1, pol, k0)
        k2, a2, c2, s2 = _region(lam, eps_g, w2, pol, k0)
        cos_term = np.cos(k0 * beta0 * period)
    half = 0.5 * (a2 / a1 * k1 ** 2 * s1 * s2 + a1 / a2 * s1 * k2 ** 2 * s2)
    return c1 * c2 - half - cos_term


def real_modes(eps_r, eps_g, fill, period, beta0, n_modes, pol="s", k0=K0, per_half_wave=60):
    """The n_modes largest eigenvalues lam of a lossless dielectric lamellar layer, by bracketing sign
    changes of D on a grid in t = sqrt(lam_max - lam) and refining with brentq.

    Near a band edge two roots can lie closer together than the grid step, with no sign change
    between grid points. So at every local minimum of |D| on the grid where D keeps its sign, the
    extremum of D between the two neighboring grid points is located by a bounded scalar
    minimization, and if D changes sign there, the two roots on either side of it are refined too.

    Limits: when kx0 * period is within about 1e-3 of a multiple of pi (normal incidence, or the
    Littrow mount with one period per wavelength) the roots at band edges can be double, or so close
    that their sign change is lost to rounding, so this raises ValueError; use complex_modes there.
    Compare the number of roots found with the FMM eigenvalues at large M (notebook 01 does)."""
    from scipy.optimize import brentq, minimize_scalar
    if abs(np.sin(k0 * beta0 * period)) < 1e-3:
        raise ValueError("kx0 * period is close to a multiple of pi: double roots possible")
    lam_max = k0 ** 2 * max(eps_r, eps_g)
    f = lambda t: dispersion(lam_max - t * t, eps_r, eps_g, fill, period, beta0, pol, k0).real
    step = np.pi / (period * per_half_wave)
    t_limit = 4 * np.pi * (n_modes + 10) / period + 2 * k0 * np.sqrt(max(eps_r, eps_g))
    ts, vs, roots, i = [0.0], [f(0.0)], [], 0
    while len(roots) < n_modes:
        if ts[-1] > t_limit:
            raise RuntimeError("found %d of %d roots up to t = %g" % (len(roots), n_modes, ts[-1]))
        for _ in range(200):
            ts.append(len(ts) * step)
            vs.append(f(ts[-1]))
        while i < len(ts) - 2:              # interval [i, i+1], and the three points i, i+1, i+2
            a, b, c = vs[i], vs[i + 1], vs[i + 2]
            if a == 0:
                roots.append(ts[i])
            elif a * b < 0:
                roots.append(brentq(f, ts[i], ts[i + 1], xtol=1e-15, rtol=1e-15))
            if a * b > 0 and b * c > 0 and abs(b) <= abs(a) and abs(b) <= abs(c):
                s = np.sign(b)
                m = minimize_scalar(lambda x: s * f(x), bounds=(ts[i], ts[i + 2]), method="bounded",
                                    options={"xatol": 1e-15 * max(1.0, ts[i + 2])})
                if s * f(m.x) < 0:          # a pair of roots inside one grid step of the extremum
                    roots.append(brentq(f, ts[i], m.x, xtol=1e-15, rtol=1e-15))
                    roots.append(brentq(f, m.x, ts[i + 2], xtol=1e-15, rtol=1e-15))
            i += 1
    roots = np.sort(roots)
    roots = roots[np.concatenate([[True], np.diff(roots) > 1e-13 * np.maximum(1.0, roots[1:])])][:n_modes]
    return lam_max - roots ** 2


def winding_number(f, corners, n_init=1025, tol=0.3, max_points=2000000):
    """Number of zeros of an analytic f inside the polygon `corners` (counterclockwise), from the
    change of arg f along its edges. Each edge starts with n_init samples, and a step is halved
    until its phase change is below tol and |f| changes by less than a factor 2 across it. A phase
    change of a whole turn between two samples is invisible to this test, so the result is only as
    good as the initial sampling: compare two values of n_init (complex_modes does). Returns nan
    if f vanishes at a sample point or is not finite there."""
    total, npts = 0.0, 0
    for a, b in zip(corners, corners[1:] + corners[:1]):
        s = list(np.linspace(0, 1, n_init))
        vals = [f(a + (b - a) * x) for x in s]
        i = 0
        while i < len(s) - 1:
            if vals[i] == 0 or not np.isfinite(vals[i]) or not np.isfinite(vals[i + 1]):
                return np.nan                    # a zero on the contour, or an overflow: undefined
            ratio = vals[i + 1] / vals[i]
            if (abs(np.angle(ratio)) > tol or not 0.5 < abs(ratio) < 2) and s[i + 1] - s[i] > 1e-13:
                m = 0.5 * (s[i] + s[i + 1])
                s.insert(i + 1, m)
                vals.insert(i + 1, f(a + (b - a) * m))
                npts += 1
                if npts > max_points:
                    raise RuntimeError("winding number: too many points")
                continue
            total += np.angle(ratio)
            i += 1
        npts += n_init
    return total / TWO_PI


def polish_roots(f, guesses, tol=1e-13, maxit=80, ftol=1e-9):
    """Secant iteration from each guess. A root is accepted when the step falls below
    tol * max(1, |z|) and |f| there is below ftol (meant for functions of order one, such as the
    scaled dispersion function). Returns (roots, failed): the accepted roots, with roots closer than
    1e-9 max(1, |z|) merged, and the guesses from which no root was accepted."""
    out, failed = [], []
    for g in guesses:
        z0 = g
        z1 = z0 * (1 + 1e-7) + 1e-7
        f0, f1 = f(z0), f(z1)
        ok = False
        for _ in range(maxit):
            if f1 == f0:
                ok = f1 == 0
                break
            z2 = z1 - f1 * (z1 - z0) / (f1 - f0)
            z0, f0, z1, f1 = z1, f1, z2, f(z2)
            if abs(z1 - z0) <= tol * max(1.0, abs(z1)):
                ok = bool(abs(f1) <= ftol)
                break
        if not ok:
            failed.append(g)
        elif all(abs(z1 - r) > 1e-9 * max(1.0, abs(r)) for r in out):
            out.append(z1)
    return np.array(out), np.array(failed)


def complex_modes(f, n_modes, seeds, hi, y_max, width, strip=8, grid=(16, 6), max_rounds=8):
    """The n_modes zeros of f with the largest real part below `hi`, found and certified strip by
    strip, moving to the left.

    Each strip is the box lo < Re < hi, |Im| < y_max. The number of zeros in it is the winding
    number of f around it, computed with two different initial samplings that must agree; a box ten
    times as tall must give the same number (otherwise y_max is doubled). Zeros are polished from
    `seeds`, then from grids of starting points in the strip, until the number found equals the
    winding number. The strip width adapts to hold about `strip` zeros. The result is certified only
    for Re < hi and, in each strip, |Im| < 10 y_max; zeros to the right of hi must be excluded
    separately. Returns (zeros sorted by decreasing real part, list of (lo, hi, y_max, winding))."""
    pool = list(polish_roots(f, seeds)[0])
    certified, report = [], []
    while len(certified) < n_modes:
        lo = hi - width
        box = lambda y: [complex(lo, -y), complex(hi, -y), complex(hi, y), complex(lo, y)]
        wr = winding_number(f, box(y_max))
        wr2 = winding_number(f, box(y_max), n_init=1291)
        if not (np.isfinite(wr) and np.isfinite(wr2)) or abs(wr - round(wr)) > 0.05 or round(wr) != round(wr2):
            width *= 0.97                                    # a zero on or near the edge, or aliasing: move the edge
            continue
        w = int(round(wr))
        if w > 3 * strip:
            width *= 0.5
            continue
        wt = winding_number(f, box(10 * y_max))
        if not np.isfinite(wt) or int(round(wt)) != w:
            y_max *= 2
            continue
        inside = lambda r: lo < r.real <= hi and abs(r.imag) < y_max
        found = []
        for r in pool:
            if inside(r) and all(abs(r - q) > 1e-9 * max(1.0, abs(q)) for q in found):
                found.append(r)
        rounds = 0
        while len(found) < w and rounds < max_rounds:
            rounds += 1
            gx = np.linspace(lo, hi, grid[0] * rounds + 1)
            gy = np.linspace(-y_max, y_max, grid[1] * rounds + 1)
            extra, _ = polish_roots(f, (gx[:, None] + 1j * gy[None, :]).ravel())
            for r in extra:
                if inside(r) and all(abs(r - q) > 1e-9 * max(1.0, abs(q)) for q in found):
                    found.append(r)
        if len(found) != w:
            raise RuntimeError("strip [%g, %g]: winding %d, found %d" % (lo, hi, w, len(found)))
        certified += found
        report.append((lo, hi, y_max, w))
        hi = lo
        if w < strip // 2:
            width *= 1.6
        elif w > 2 * strip:
            width /= 1.6
    certified = np.array(sorted(certified, key=lambda r: -r.real))
    return certified[:n_modes], report


def _bounded_amplitudes(lam, eps_r, eps_g, fill, period, beta0, pol="s", k0=K0):
    """Amplitudes (a1, b1, a2, b2) of the exact Bloch mode with eigenvalue lam, written in each region
    j (ridge, then groove) as X = a_j exp(i kap_j s) + b_j exp(i kap_j (w_j - s)), 0 <= s <= w_j.

    With Im kap >= 0 both exponentials are bounded by one on the region, and so are all entries of
    the 4 x 4 system (continuity of X and X'/w at the wall between the regions, the Bloch condition
    at the end of the period); the null vector is taken from its singular value decomposition. This
    avoids carrying (X, X') across a region with cos and sin, which loses about |Im kap| w / ln 10
    digits in a metal. Returns (amplitudes, singular values, kap, widths)."""
    w = (fill * period, (1 - fill) * period)
    eps = (eps_r, eps_g)
    kap = [complex(sqrt_branch(k0 ** 2 * e - lam)) for e in eps]
    if min(abs(k * ww) for k, ww in zip(kap, w)) < 1e-8:
        raise ValueError("lam is at the cutoff of a region (kap = 0): not supported")
    wt = [1.0 if pol == "s" else e for e in eps]
    eta = [k / a for k, a in zip(kap, wt)]
    P = [np.exp(1j * k * ww) for k, ww in zip(kap, w)]
    ph = np.exp(1j * k0 * beta0 * period)
    G = np.array([[P[0], 1, -1, -P[1]],                                          # X at the wall
                  [eta[0] * P[0], -eta[0], -eta[1], eta[1] * P[1]],              # X'/w at the wall
                  [-ph, -ph * P[0], P[1], 1],                                    # X, Bloch condition
                  [-ph * eta[0], ph * eta[0] * P[0], eta[1] * P[1], -eta[1]]],   # X'/w, Bloch condition
                 complex)
    G = G / np.abs(G).max(axis=1, keepdims=True)
    _, sv, Vh = np.linalg.svd(G)
    if sv[-2] < 1e-8 * sv[0]:
        raise ValueError("two-dimensional Bloch eigenspace (a closed gap): not supported")
    return Vh[-1].conj(), sv, kap, w


def _fourier_bounded(kap, a, b, x0, w, kx, period):
    """(1/period) int_0^w (a exp(i kap s) + b exp(i kap (w - s))) exp(-i kx (x0 + s)) ds for each kx."""
    c1, c2 = kap - kx, kap + kx
    small1, small2 = np.abs(c1 * w) < 1e-6, np.abs(c2 * w) < 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        J1 = np.where(small1, w * (1 + 0.5j * c1 * w), (np.exp(1j * c1 * w) - 1) / (1j * np.where(small1, 1.0, c1)))
        J2 = np.where(small2, np.exp(1j * kap * w) * w * (1 - 0.5j * c2 * w),
                      (np.exp(-1j * kx * w) - np.exp(1j * kap * w)) / (-1j * np.where(small2, 1.0, c2)))
    return (a * J1 + b * J2) * np.exp(-1j * kx * x0) / period


def exact_mode_fourier(lam, eps_r, eps_g, fill, period, beta0, M, pol="s", k0=K0):
    """Fourier coefficients (orders -M..M) of the exact transverse mode X(x) and of X/w(x), from the
    bounded amplitudes of _bounded_amplitudes and closed-form integrals."""
    (a1, b1, a2, b2), _, kap, w = _bounded_amplitudes(lam, eps_r, eps_g, fill, period, beta0, pol, k0)
    kx = kx_orders(beta0, period, M, k0)
    F1 = _fourier_bounded(kap[0], a1, b1, -w[0] / 2, w[0], kx, period)
    F2 = _fourier_bounded(kap[1], a2, b2, w[0] / 2, w[1], kx, period)
    X = F1 + F2
    Xw = X if pol == "s" else F1 / eps_r + F2 / eps_g
    return X, Xw


def exact_mode_on_grid(lam, eps_r, eps_g, fill, period, beta0, x, pol="s", k0=K0):
    """The exact transverse mode X at points x of one period, -fill*period/2 <= x < period - fill*period/2,
    from the same bounded amplitudes (arbitrary normalization)."""
    (a1, b1, a2, b2), _, kap, w = _bounded_amplitudes(lam, eps_r, eps_g, fill, period, beta0, pol, k0)
    x = np.asarray(x, float)
    s1, s2 = x + w[0] / 2, x - w[0] / 2
    X1 = a1 * np.exp(1j * kap[0] * s1) + b1 * np.exp(1j * kap[0] * (w[0] - s1))
    X2 = a2 * np.exp(1j * kap[1] * s2) + b2 * np.exp(1j * kap[1] * (w[1] - s2))
    return np.where(s1 <= w[0], X1, X2)


def exact_modes(lams, eps_r, eps_g, fill, period, beta0, M, pol="s", k0=K0):
    """Modes object of a lamellar layer built from exact transverse modes with eigenvalues lams,
    projected on the Fourier orders -M..M (len(lams) should be 2M+1)."""
    cols = [exact_mode_fourier(l, eps_r, eps_g, fill, period, beta0, M, pol, k0) for l in lams]
    X = np.array([c[0] for c in cols]).T
    Xw = np.array([c[1] for c in cols]).T
    nrm = np.abs(X).max(axis=0)
    X, Xw = X / nrm, Xw / nrm
    lams = np.asarray(lams, complex)
    lams = np.where(np.abs(lams.imag) < 1e-11 * np.abs(lams), lams.real + 0j, lams)
    g = sqrt_branch(lams)
    return Modes(np.vstack([X, 1j * g * Xw]), g, np.vstack([X, -1j * g * Xw]), -g)


# --------------------------------------------------------------------------------------------------
# Diffraction efficiencies
# --------------------------------------------------------------------------------------------------

def efficiencies(S, eps_a, eps_b, kx, pol="s", k0=K0, inc=None):
    """Reflected and transmitted efficiencies of every order for unit incidence in order `inc`
    (the central order by default); evanescent orders get zero. The cover must be a lossless
    dielectric. For an absorbing substrate (complex eps_b) no order propagates and every
    transmitted efficiency is zero; the power absorbed in the layers and the substrate together is
    then 1 - sum(Re)."""
    if not (np.isreal(eps_a) and np.real(eps_a) > 0):
        raise ValueError("the cover must be a lossless dielectric")
    R, T = S[0], S[2]
    n = len(kx)
    inc = n // 2 if inc is None else inc
    qa, qb = sqrt_branch(k0 ** 2 * eps_a - kx ** 2), sqrt_branch(k0 ** 2 * eps_b - kx ** 2)
    wa, wb = (1.0, 1.0) if pol == "s" else (eps_a, eps_b)
    pa, pb = (qa / wa).real, (qb / wb).real
    prop_a, prop_b = np.abs(qa.imag) < 1e-12 * k0, np.abs(qb.imag) < 1e-12 * k0
    if not (prop_a[inc] and pa[inc] > 0):
        raise ValueError("the incident order does not propagate in the cover")
    Re = np.where(prop_a, np.abs(R[:, inc]) ** 2 * pa / pa[inc], 0.0)
    Tr = np.where(prop_b, np.abs(T[:, inc]) ** 2 * pb / pa[inc], 0.0)
    return Re, Tr


def grating(eps_a, eps_r, eps_g, eps_b, fill, period, depth, beta0, M, pol="s", rule="II", k0=K0,
            method="fmm", lams=None):
    """Scattering matrix and efficiencies of one lamellar layer between cover and substrate.

    method 'fmm' uses fmm_modes; method 'emm' uses exact_modes with the eigenvalues `lams`."""
    kx = kx_orders(beta0, period, M, k0)
    Ma, Mb = homogeneous_modes(eps_a, kx, pol, k0), homogeneous_modes(eps_b, kx, pol, k0)
    if method == "fmm":
        Mg, lam = fmm_modes(eps_r, eps_g, fill, period, beta0, M, pol, rule, k0)
    else:
        Mg, lam = exact_modes(lams[:2 * M + 1], eps_r, eps_g, fill, period, beta0, M, pol, k0), lams
    S = block_S(Ma, [(Mg, depth)], Mb)
    return S, efficiencies(S, eps_a, eps_b, kx, pol, k0), lam


# --------------------------------------------------------------------------------------------------
# Adaptive spatial resolution (a change of the coordinate along x)
# --------------------------------------------------------------------------------------------------

class Stretch:
    """The map x(u) of Granet (1999) on one period: on each segment [u_j, u_j + w_j] between two
    edges, x = u - eta w_j / (2 pi) sin(2 pi (u - u_j) / w_j), so that x'(u) = 1 - eta cos(...),
    which is 1 - eta at the edges. eta = 0 is the identity. The edges are those of the lamellar
    period: the ridge occupies |x| < fill * period / 2."""

    def __init__(self, fill, period, eta):
        w1 = fill * period
        self.period, self.eta = period, eta
        self.starts = np.array([-w1 / 2, w1 / 2])
        self.widths = np.array([w1, period - w1])

    def segment(self, j, t):
        """x(u), x'(u) and u at u = starts[j] + t * widths[j], 0 <= t <= 1."""
        w = self.widths[j]
        u = self.starts[j] + t * w
        return u - self.eta * w / TWO_PI * np.sin(TWO_PI * t), 1 - self.eta * np.cos(TWO_PI * t), u

    def nodes(self, q):
        """Gauss-Legendre nodes on each segment: list of (u, x(u), x'(u), weights)."""
        t, w = np.polynomial.legendre.leggauss(q)
        t, w = 0.5 * (t + 1), 0.5 * w
        out = []
        for j in range(2):
            x, xp, u = self.segment(j, t)
            out.append((u, x, xp, w * self.widths[j]))
        return out


def stretch_coeffs(stretch, g, n, q=None):
    """Fourier coefficients c_m, m = -n..n, in u of the periodic function g(j, x, x') given segment by
    segment (j = 0 ridge, 1 groove), by Gauss-Legendre quadrature on each segment. For eta close to
    one, 1/x' is sharply peaked at the walls and q must grow; at eta = 1 it is not integrable and the
    coefficients of 1/x' do not exist."""
    q = q or max(400, 6 * n)
    m = orders(n)
    c = np.zeros(2 * n + 1, complex)
    for j, (u, x, xp, w) in enumerate(stretch.nodes(q)):
        c += (np.exp(-1j * TWO_PI * np.outer(m, u) / stretch.period) * (w * g(j, x, xp))).sum(axis=1)
    return c / stretch.period


def stretch_toeplitz(stretch, g, M, q=None):
    c = stretch_coeffs(stretch, g, 2 * M, q)
    m = orders(M)
    return c[m[:, None] - m[None, :] + 2 * M]


def plane_wave_projectors(stretch, kx, q=None):
    """(P, Q) for the plane waves exp(i kx_m x(u)) of the Bloch orders kx:
    P[n, m] is the u-Fourier coefficient of order n of plane wave m, and Q[m, n] is the amplitude of
    plane wave m in the field exp(i kx_n u), (1/period) int exp(i kx_n u - i kx_m x(u)) x'(u) du."""
    n = len(kx)
    q = q or max(400, 6 * n)
    P = np.zeros((n, n), complex)
    Q = np.zeros((n, n), complex)
    for u, x, xp, w in stretch.nodes(q):
        P += (np.exp(-1j * np.outer(kx, u)) * w) @ np.exp(1j * np.outer(x, kx))
        Q += (np.exp(-1j * np.outer(kx, x)) * (w * xp)) @ np.exp(1j * np.outer(u, kx))
    return P / stretch.period, Q / stretch.period


def asr_operator(stretch, eps, M, kx, pol, k0=K0, q=None):
    """(A, B) of a lamellar layer with permittivities eps = (ridge, groove) in the stretched
    coordinate u, with Li's rules for p; a uniform layer has eps = (e, e)."""
    K = np.diag(kx)
    Xp = stretch_toeplitz(stretch, lambda j, x, xp: xp, M, q)
    XE = stretch_toeplitz(stretch, lambda j, x, xp: xp * eps[j], M, q)
    if pol == "s":
        Xi = stretch_toeplitz(stretch, lambda j, x, xp: 1 / xp, M, q)
        return np.linalg.solve(Xp, k0 ** 2 * XE - K @ Xi @ K), np.eye(len(kx))
    Einv = stretch_toeplitz(stretch, lambda j, x, xp: 1 / eps[j] + 0 * x, M, q)
    P = np.linalg.inv(Einv)
    return P @ np.linalg.solve(Xp, k0 ** 2 * Xp - K @ np.linalg.solve(XE, K)), Einv


def asr_grating(eps_a, eps_r, eps_g, eps_b, fill, period, depth, beta0, M, pol, eta, k0=K0, q=None):
    """Lamellar grating by the Fourier modal method in the stretched coordinate u (Li's rules for p),
    after Granet (1999): every layer, cover and substrate included, is solved in u. The incident
    plane wave is written in the cover modes, and reflected and transmitted fields are projected on
    plane waves with the projector Q, so that efficiencies are those of the plane-wave orders. Q P is
    the identity only on the low orders, so for eta > 0 even a uniform slab and the energy balance
    are reproduced only up to a truncation error. The cover must be a lossless dielectric, and
    transmitted efficiencies are zero for an absorbing substrate, as in `efficiencies`. The operator
    of a lossless uniform medium in u has real eigenvalues (it is similar to a Hermitian matrix,
    because [[x']] is Hermitian and positive definite) but is not itself Hermitian, so for the cover
    and a lossless substrate the
    eigenvalues are taken as real (see `modes_from_operator`). The grating layer itself is left on
    the default path: for p polarization its operator in u is not similar to a Hermitian matrix,
    and a few strongly evanescent eigenvalues of a lossless layer can come out complex (at the
    Littrow mount, for instance); that is harmless, because a finite layer carries both signs of
    gamma. Returns (S, (Re, Tr), eigenvalues of the grating layer); S is in the basis of the
    u-modes."""
    if not (np.isreal(eps_a) and np.real(eps_a) > 0):
        raise ValueError("the cover must be a lossless dielectric")
    if not abs(beta0) < np.sqrt(np.real(eps_a)):
        raise ValueError("the incident order does not propagate in the cover")
    st = Stretch(fill, period, eta)
    kx = kx_orders(beta0, period, M, k0)
    Ma, _ = modes_from_operator(*asr_operator(st, (eps_a, eps_a), M, kx, pol, k0, q), real=True)
    Mg, lam = modes_from_operator(*asr_operator(st, (eps_r, eps_g), M, kx, pol, k0, q))
    Mb, _ = modes_from_operator(*asr_operator(st, (eps_b, eps_b), M, kx, pol, k0, q), real=bool(np.isreal(eps_b)))
    S = block_S(Ma, [(Mg, depth)], Mb)
    P, Q = plane_wave_projectors(st, kx, q)
    n = len(kx)
    a_in = np.linalg.solve(Ma.Fp[:n], P[:, n // 2])
    r = Q @ (Ma.Fm[:n] @ (S[0] @ a_in))
    t = Q @ (Mb.Fp[:n] @ (S[2] @ a_in))
    qa, qb = sqrt_branch(k0 ** 2 * eps_a - kx ** 2), sqrt_branch(k0 ** 2 * eps_b - kx ** 2)
    wa, wb = (1.0, 1.0) if pol == "s" else (eps_a, eps_b)
    pa, pb = (qa / wa).real, (qb / wb).real
    prop_a, prop_b = np.abs(qa.imag) < 1e-12 * k0, np.abs(qb.imag) < 1e-12 * k0
    Re = np.where(prop_a, np.abs(r) ** 2 * pa / pa[n // 2], 0.0)
    Tr = np.where(prop_b, np.abs(t) ** 2 * pb / pa[n // 2], 0.0)
    return S, (Re, Tr), lam


# --------------------------------------------------------------------------------------------------
# Field singularity at a corner
# --------------------------------------------------------------------------------------------------

def wedge_exponents(eps_in, eps_out, alpha, n_scan=4000):
    """Exponents nu, 0 < Re nu < 1, of the quasi-static potential r^nu f(theta) at the tip of a wedge
    of opening angle alpha and permittivity eps_in in a medium eps_out; the in-plane electric field
    goes as r^(nu - 1). With a = nu alpha / 2 and b = nu (pi - alpha / 2) the conditions are
        even (f symmetric about the bisector): eps_in sin(a) cos(b) + eps_out cos(a) sin(b) = 0,
        odd:                                   eps_in cos(a) sin(b) + eps_out sin(a) cos(b) = 0.
    Roots are bracketed on real nu with the real parts of the permittivities and refined with the
    complex ones, so a root without a counterpart on the real axis of the real-part problem (as for
    eps_in near -eps_out, the plasmonic range) is missed. Returns {'even': [...], 'odd': [...]}."""
    import mpmath as mp
    from scipy.optimize import brentq

    def conds(ei, eo):
        ev = lambda v: ei * mp.sin(v * alpha / 2) * mp.cos(v * (mp.pi - alpha / 2)) + eo * mp.cos(v * alpha / 2) * mp.sin(v * (mp.pi - alpha / 2))
        od = lambda v: ei * mp.cos(v * alpha / 2) * mp.sin(v * (mp.pi - alpha / 2)) + eo * mp.sin(v * alpha / 2) * mp.cos(v * (mp.pi - alpha / 2))
        return {"even": ev, "odd": od}
    real = conds(complex(eps_in).real, complex(eps_out).real)
    full = conds(eps_in, eps_out)
    grid = np.linspace(1e-3, 1 - 1e-6, n_scan)
    out = {}
    for name in ("even", "odd"):
        f = lambda v: float(mp.re(real[name](v)))
        vals = np.array([f(v) for v in grid])
        roots = []
        for i in np.nonzero(vals[:-1] * vals[1:] < 0)[0]:
            v0 = brentq(f, grid[i], grid[i + 1], xtol=1e-14)
            r = complex(mp.findroot(full[name], mp.mpc(v0)))
            if 1e-3 < r.real < 1 - 1e-9:
                roots.append(r)
        out[name] = roots
    return out
