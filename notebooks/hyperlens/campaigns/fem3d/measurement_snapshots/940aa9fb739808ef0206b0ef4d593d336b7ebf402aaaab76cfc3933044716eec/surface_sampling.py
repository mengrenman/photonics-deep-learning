"""Composite quadrature for closed vacuum cylinders, independent of a field solver."""
import numpy as np
from numpy.polynomial.legendre import leggauss


def panel_gauss(lower,upper,panels,order=4):
    if panels<1 or order<1 or upper<=lower:raise ValueError('Invalid panel quadrature')
    nodes,weights=leggauss(order)
    edges=np.linspace(lower,upper,panels+1)
    half=np.diff(edges)/2
    center=(edges[1:]+edges[:-1])/2
    return (center[:,None]+half[:,None]*nodes).ravel(),(half[:,None]*weights).ravel()


def cylinder_panels(radius,halfheight,axial_panels=16,radial_panels=16,
                    angular_panels=32,order=4,angular_shift=0.):
    """Return points, outward normals, area weights, and face IDs.

    Face0 is the side, face1 the lower cap, and face2 the upper cap. Shift is a
    fraction of one angular panel, useful for an independent periodic sampling.
    The Gauss nodes lie inside panels, avoiding the shared circle at cap edges.
    """
    if radius<=0 or halfheight<=0:raise ValueError('A cylinder must have positive size')
    phi,wp=panel_gauss(0,2*np.pi,angular_panels,order)
    phi=(phi+angular_shift*2*np.pi/angular_panels)%(2*np.pi)
    z,wz=panel_gauss(-halfheight,halfheight,axial_panels,order)
    r,wr=panel_gauss(0,radius,radial_panels,order)
    cp,sp=np.cos(phi),np.sin(phi)
    count=len(phi)
    points=[np.column_stack((np.tile(radius*cp,len(z)),np.tile(radius*sp,len(z)),np.repeat(z,count)))]
    normals=[np.column_stack((np.tile(cp,len(z)),np.tile(sp,len(z)),np.zeros(len(z)*count)))]
    weights=[(radius*wz[:,None]*wp).ravel()]
    labels=[np.zeros(len(z)*count,dtype=np.int8)]
    for label,sign in [(1,-1),(2,1)]:
        points.append(np.column_stack(((r[:,None]*cp).ravel(),(r[:,None]*sp).ravel(),np.full(len(r)*count,sign*halfheight))))
        normal=np.zeros((len(r)*count,3));normal[:,2]=sign
        normals.append(normal)
        weights.append((r[:,None]*wr[:,None]*wp).ravel())
        labels.append(np.full(len(r)*count,label,dtype=np.int8))
    return np.concatenate(points),np.concatenate(normals),np.concatenate(weights),np.concatenate(labels)
