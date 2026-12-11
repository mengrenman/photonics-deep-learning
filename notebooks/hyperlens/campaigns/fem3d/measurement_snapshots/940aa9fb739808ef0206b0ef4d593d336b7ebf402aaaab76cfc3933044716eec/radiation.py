"""Vacuum vector radiation from a closed surface, with exp(-i omega t).

Fields use E/Z0 and H. Power is conventional phasor power, including one-half.
The returned amplitude F satisfies E(r n)/Z0 ~ exp(i k r) F(n)/r.
All sources and material interfaces must be enclosed; the surface is in vacuum.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss


def solid_angle_quadrature(order=24, angles=48, axis='z', half_angle=np.pi):
    """Directions and weights for a sphere or circular cone about +x or +z."""
    if axis not in ('x','z') or not 0 < half_angle <= np.pi:
        raise ValueError('Choose axis x or z and a cone half-angle in (0, pi]')
    u,w=leggauss(order)
    lower=np.cos(half_angle)
    u=(1+lower)/2+(1-lower)*u/2
    w=w*(1-lower)/2
    phi=np.arange(angles)*2*np.pi/angles
    r=np.sqrt(1-u*u)
    directions=np.column_stack((np.repeat(r,angles)*np.tile(np.cos(phi),order),
                                np.repeat(r,angles)*np.tile(np.sin(phi),order),
                                np.repeat(u,angles)))
    if axis=='x':
        directions=directions[:,[2,0,1]]
    weights=np.repeat(w,angles)*2*np.pi/angles
    return directions,weights


def far_field(points,normals,weights,electric,magnetic,directions,k=2*np.pi):
    """Equivalent electric/magnetic currents with outward surface normals."""
    points,normals,electric,magnetic,directions=map(np.asarray,
        (points,normals,electric,magnetic,directions))
    weights=np.asarray(weights)
    if points.shape!=normals.shape or electric.shape!=points.shape or magnetic.shape!=points.shape:
        raise ValueError('Surface points, normals, and vector fields must share shape (N,3)')
    if directions.ndim!=2 or directions.shape[1]!=3 or not np.allclose(np.linalg.norm(directions,axis=1),1):
        raise ValueError('Observation directions must be unit vectors')
    electric_current=np.cross(normals,magnetic)*weights[:,None]
    magnetic_current=-np.cross(normals,electric)*weights[:,None]
    amplitude=np.empty(directions.shape,dtype=complex)
    for first in range(0,len(directions),64):
        n=directions[first:first+64]
        phase=np.exp(-1j*k*(n@points.T))
        j,m=phase@electric_current,phase@magnetic_current
        transverse=j-n*np.sum(n*j,axis=1)[:,None]
        amplitude[first:first+64]=1j*k/(4*np.pi)*(transverse-np.cross(n,m))
    return amplitude


def radiation_density(amplitude):
    """Positive radiated power per solid angle, not finite-radius radial flux."""
    return .5*np.sum(abs(np.asarray(amplitude))**2,axis=-1)


def relative_vector_error(actual,reference,weights):
    """Solid-angle-weighted vector L2 difference with one global denominator."""
    numerator=np.sum(weights*np.sum(abs(actual-reference)**2,axis=-1))
    denominator=np.sum(weights*np.sum(abs(reference)**2,axis=-1))
    return float(np.sqrt(numerator/denominator))


def closed_surface_power(normals,weights,electric,magnetic):
    density=.5*np.real(np.cross(electric,np.conj(magnetic)))
    return float(np.sum(np.asarray(weights)*np.sum(density*normals,axis=1)))


def gaussian_magnetic_far_field(directions,spec,quadrature=40):
    """Exact Fourier radiation of the declared bounded z-directed Gaussian."""
    directions=np.asarray(directions)
    k=2*np.pi*spec['frequency']
    t,w=leggauss(quadrature)
    transform=np.exp(-1j*k*directions[:,0]*spec['rho'])
    for axis,extent,sigma in zip(range(3),
            [spec['source_extent']]*2+[spec['source_zextent']],
            [spec['source_sigma']]*2+[spec['source_zsigma']]):
        coordinates=t*extent
        weights=w*extent*np.exp(-.5*(coordinates/sigma)**2)
        transform*=np.exp(-1j*k*directions[:,axis,None]*coordinates)@weights
    return -1j*k/(4*np.pi)*transform[:,None]*np.cross(directions,[0,0,1])
