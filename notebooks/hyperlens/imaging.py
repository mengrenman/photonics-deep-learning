"""Declared far-field collection and square-law imaging for cylindrical waves.

The ideal polarization-matching optic preserves the transverse field norm.
Its sine-coordinate pupil and Fourier map are specified in EXPERIMENT_CONTRACT.md.
No local radial flux is clipped or relabeled as intensity. Units match hyperlens.py.
"""
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import hankel1, jv
from scipy.signal import find_peaks
from scipy.optimize import minimize_scalar


def source_spectrum(orders, k0, radius, angles, amplitudes=None):
    """Outgoing core Hankel coefficients for magnetic line-source amplitudes."""
    m = np.asarray(orders, dtype=int)
    angles = np.atleast_1d(angles).astype(float)
    amplitudes = np.ones(len(angles), complex) if amplitudes is None else np.asarray(amplitudes, complex)
    if amplitudes.shape != angles.shape:
        raise ValueError("angles and amplitudes must have equal shapes")
    return jv(abs(m), k0*radius)*np.sum(
        amplitudes[:, None]*np.exp(-1j*angles[:, None]*m), axis=0)


def source_work(incident, reflected, k0):
    """Total work of the coherent source vector, including device backaction."""
    s, b = np.asarray(incident), np.asarray(reflected)
    return float(2/k0*np.sum(abs(s)**2+np.real(np.conj(s)*b)))


def fixed_work_scale(work, target=1., uncertainty=0.):
    if not np.isfinite(work) or work <= max(0., 5*uncertainty) or target <= 0:
        raise ValueError("positive source work resolved above uncertainty is required")
    return float(np.sqrt(target/work))


@dataclass
class Collection:
    orders: np.ndarray
    k0: float
    b: float
    half_aperture: float
    focus_x: float
    pixel_edges: np.ndarray
    pupil_theta: np.ndarray
    pupil_weights: np.ndarray
    pupil_basis: np.ndarray
    detector_basis: np.ndarray
    pixel_weights: np.ndarray
    sample_u: np.ndarray

    def measure(self, outer_coefficients):
        """Return physical pixel powers, pupil power, and captured window power."""
        c = np.asarray(outer_coefficients, complex)
        if c.shape != self.orders.shape or not np.all(np.isfinite(c)):
            raise ValueError("one finite outer coefficient per angular order is required")
        pupil = self.pupil_basis@c
        psi = (self.detector_basis@c).reshape(len(self.pixel_edges)-1, -1)
        pixel = np.sum(abs(psi)**2*self.pixel_weights, axis=1)/(np.pi*self.k0)
        pupil_power = float(np.sum(self.pupil_weights*abs(pupil)**2)/(np.pi*self.k0))
        return {"pixels": pixel, "pupil_power": pupil_power,
                "detector_power": float(np.sum(pixel)), "psi": psi, "pupil": pupil}


def collection_operator(orders, k0, b, half_aperture=np.pi/3, focus_x=.85,
                        pixel_edges=None, pupil_order=256, pixel_order=3):
    """Construct Gauss-quadrature collection matrix, independent of device/source.

    Outer coefficients multiply H_|m|(k*r)/H_|m|(k*b). The corresponding
    far-field amplitude includes exp(-i*pi*|m|/2)/H_|m|(k*b). Quadrature weights
    implement the norm-preserving change from theta to s=sin(theta).
    """
    m = np.asarray(orders, int)
    if not 0 < half_aperture < np.pi/2 or k0 <= 0 or b <= 0:
        raise ValueError("positive k0,b and aperture between zero and pi/2 are required")
    edges = np.linspace(-6, 6, 602) if pixel_edges is None else np.asarray(pixel_edges, float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("pixel edges must be strictly increasing")
    x, w = leggauss(pupil_order)
    theta, wt = half_aperture*x, half_aperture*w
    factor = np.exp(-.5j*np.pi*abs(m))/hankel1(abs(m), k0*b)
    pupil = np.exp(1j*np.outer(theta,m))*factor
    xp, wp = leggauss(pixel_order)
    centers, widths = (edges[:-1]+edges[1:])/2, np.diff(edges)
    u = centers[:,None]+widths[:,None]*xp/2
    pixel_weights = widths[:,None]*wp/2
    phase = np.exp(1j*k0*(u.ravel()[:,None]*np.sin(theta)
                         +focus_x*np.cos(theta)))
    transform = np.sqrt(k0/(2*np.pi))*phase*(wt*np.sqrt(np.cos(theta)))
    detector = transform@pupil
    return Collection(m, k0, b, half_aperture, focus_x, edges, theta, wt,
                      pupil, detector, pixel_weights, u)


def best_single_source(pixels, templates, angles):
    """Least-squares single-source fit with free nonnegative brightness.

    Template columns hold pixel powers at the supplied source angles. The
    returned residual is noise-free and does not specify a statistical test.
    """
    y, t = np.asarray(pixels, float), np.asarray(templates, float)
    if t.ndim != 2 or t.shape[0] != y.size:
        raise ValueError("template rows must match image pixels")
    norm = np.sum(t*t, axis=0)
    brightness = np.maximum(0., y@t/np.maximum(norm, np.finfo(float).tiny))
    residuals = np.linalg.norm(y[:,None]-t*brightness, axis=0)
    index = int(np.argmin(residuals))
    return {"angle": float(np.asarray(angles)[index]), "brightness": float(brightness[index]),
            "relative_residual": float(residuals[index]/max(np.linalg.norm(y),1e-300)),
            "image": t[:,index]*brightness[index]}


def refine_single_source(pixels, templates, angles, template_at, *, periodic=False):
    """Refine every bracketed angular minimum of the declared single-source fit.

    A coarse grid locates basins; bounded scalar minimization removes the nearest-
    template restriction. Endpoints remain candidates. The source radius and
    collection optics stay fixed, as required by the declared alternative model.
    """
    y=np.asarray(pixels,float);angles=np.asarray(angles,float)
    def evaluate(angle):
        t=np.asarray(template_at(float(angle)),float)
        brightness=max(0.,float(y@t/max(t@t,1e-300)))
        error=float(np.linalg.norm(y-brightness*t)/max(np.linalg.norm(y),1e-300))
        return error,brightness,t
    grid=[evaluate(angle)[0] for angle in angles]
    if periodic:
        if len(angles)<3 or np.any(np.diff(angles)<=0) or angles[-1]-angles[0]>=2*np.pi:
            raise ValueError('periodic angles must increase without a duplicate endpoint')
        minima=[i for i in range(len(angles)) if grid[i]<=grid[(i-1)%len(angles)] and grid[i]<=grid[(i+1)%len(angles)]]
    else:minima=[i for i in range(1,len(angles)-1) if grid[i]<=grid[i-1] and grid[i]<=grid[i+1]]
    candidates=[float(angles[0]),float(angles[-1]),float(angles[np.argmin(grid)])]
    for index in minima:
        lower=angles[index-1] if index>0 else angles[-1]-2*np.pi
        upper=angles[index+1] if index<len(angles)-1 else angles[0]+2*np.pi
        fit=minimize_scalar(lambda angle:evaluate(angle)[0],method='bounded',
                            bounds=(lower,upper),options={'xatol':1e-10})
        if fit.success:candidates.append(float(fit.x))
    angle=min(candidates,key=lambda a:evaluate(a)[0])
    if periodic:angle=float((angle-angles[0])%(2*np.pi)+angles[0])
    error,brightness,t=evaluate(angle)
    return dict(angle=angle,brightness=brightness,relative_residual=error,image=brightness*t,
                grid_to_refined_change=float(min(grid)-error),angular_minima_refined=len(minima))


def visual_resolution(pixels, centers, expected_positions):
    """Operational two-peak criterion; not a universal diffraction limit."""
    y, u = np.asarray(pixels, float), np.asarray(centers, float)
    expected = np.sort(np.asarray(expected_positions, float))
    separation = float(expected[1]-expected[0])
    peaks, _ = find_peaks(y)
    result = {"resolved_visual": False, "contrast": 0.,
              "calibrated_separation": separation, "peak_positions": []}
    if separation <= 2*np.max(np.diff(u)) or len(peaks) < 2:
        return result
    chosen = [int(peaks[np.argmin(abs(u[peaks]-position))]) for position in expected]
    left, right = sorted(chosen)
    if left == right or min(y[left],y[right]) <= 0:
        return result
    contrast = float(1-np.min(y[left:right+1])/min(y[left],y[right]))
    positions = u[[left,right]]
    result.update(contrast=contrast, peak_positions=positions.tolist(),
                  resolved_visual=bool(contrast >= .2 and
                    np.max(abs(positions-expected)) <= separation/4))
    return result
