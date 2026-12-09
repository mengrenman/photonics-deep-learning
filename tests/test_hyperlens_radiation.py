"""Equivalent-current transforms checked by independently known dipole fields."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'notebooks/hyperlens'))
from radiation import (far_field,solid_angle_quadrature,radiation_density,
                       closed_surface_power,relative_vector_error)
from surface_sampling import cylinder_panels


def magnetic_dipole(points,center,moment,k):
    d=points-center;r=np.linalg.norm(d,axis=1);n=d/r[:,None]
    g=np.exp(1j*k*r)/(4*np.pi*r)
    h=1j*k*g[:,None]*((1+1j/(k*r)-1/(k*r)**2)[:,None]*moment+
        (-1-3j/(k*r)+3/(k*r)**2)[:,None]*n*(n@moment)[:,None])
    e=-g[:,None]*(1j*k-1/r)[:,None]*np.cross(n,moment)
    return e,h


@pytest.mark.parametrize('radius',[.9,1.4])
def test_complex_dipole_field_and_power_on_two_surfaces(radius):
    k=2*np.pi;center=np.array([.13,-.07,.05]);moment=np.array([.3,.4j,1.])
    normals,weights=solid_angle_quadrature(32,64)
    points=radius*normals;weights=weights*radius**2
    e,h=magnetic_dipole(points,center,moment,k)
    directions,solid_weights=solid_angle_quadrature(13,26)
    result=far_field(points,normals,weights,e,h,directions,k)
    exact=-1j*k/(4*np.pi)*np.exp(-1j*k*(directions@center))[:,None]*np.cross(directions,moment)
    assert np.max(abs(result-exact))/np.max(abs(exact)) < 2e-12
    power=k*k*np.vdot(moment,moment).real/(12*np.pi)
    assert np.sum(radiation_density(result)*solid_weights)==pytest.approx(power,rel=2e-12)
    assert closed_surface_power(normals,weights,e,h)==pytest.approx(power,rel=2e-12)
    assert np.max(abs(np.sum(result*directions,axis=1))) < 1e-14


def test_spherical_cone_solid_angle():
    for axis in ['x','z']:
        _,weights=solid_angle_quadrature(12,24,axis=axis,half_angle=np.pi/3)
        assert weights.sum()==pytest.approx(np.pi,rel=2e-14)


def test_vector_error_uses_physical_solid_angle_weights():
    directions,weights=solid_angle_quadrature(12,24)
    reference=np.cross(directions,[0,0,1.])
    perturbed=np.cross(directions,[.07,0,1.])
    # Orthogonal dipole moments have equal integrated radiative norms.
    assert relative_vector_error(perturbed,reference,weights)==pytest.approx(.07,rel=2e-14)


@pytest.mark.parametrize('radius,halfheight,shift',[(1.2,.6,0.),(1.6,.9,.5)])
def test_composite_cylinder_dipole_radiation(radius,halfheight,shift):
    k=2*np.pi;center=np.array([.13,-.07,.05]);moment=np.array([.3,.4j,1.])
    points,normals,weights,_=cylinder_panels(radius,halfheight,12,12,24,6,shift)
    e,h=magnetic_dipole(points,center,moment,k)
    directions,solid_weights=solid_angle_quadrature(13,26)
    actual=far_field(points,normals,weights,e,h,directions,k)
    exact=-1j*k/(4*np.pi)*np.exp(-1j*k*(directions@center))[:,None]*np.cross(directions,moment)
    assert relative_vector_error(actual,exact,solid_weights)<1e-10
    power=k*k*np.vdot(moment,moment).real/(12*np.pi)
    assert closed_surface_power(normals,weights,e,h)==pytest.approx(power,rel=1e-10)
