"""Independent dispersion/phase and admission invariants; no field stepping."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

PATH=Path(__file__).resolve().parents[1]/"notebooks/geometric_phase/yee_exterior.py"
SPEC=importlib.util.spec_from_file_location("yee_exterior",PATH)
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def orders():
    k0=2*np.pi
    return [dict(mx=m,my=0,k0=k0,kx=2*np.pi*m/2.2,ky=0.,
                 kz=np.sqrt(k0*k0-(2*np.pi*m/2.2)**2)) for m in range(-2,3)]


@pytest.mark.parametrize("resolution",(20,40,60,80))
@pytest.mark.parametrize("courant",(.25,.5))
def test_discrete_plane_wave_satisfies_maxwell_difference_dispersion(resolution,courant):
    dx=1/resolution;dt=courant*dx;k0=2*np.pi
    for order in orders():
        kz=MODULE.vacuum_kz(k0,order["kx"],order["ky"],dx,dt)
        temporal=np.sin(k0*dt/2)**2/dt**2
        spatial=(np.sin(order["kx"]*dx/2)**2+np.sin(order["ky"]*dx/2)**2+np.sin(kz*dx/2)**2)/dx**2
        assert temporal==pytest.approx(spatial,rel=5e-15)


def test_normal_incidence_numeric_phase_approaches_continuum_quadratically():
    errors=[abs(MODULE.vacuum_kz(2*np.pi,0.,0.,1/r,.5/r)-2*np.pi) for r in (40,80,160)]
    assert 3.9<errors[0]/errors[1]<4.1
    assert 3.9<errors[1]/errors[2]<4.1


def test_oblique_negative_and_positive_orders_share_longitudinal_phase():
    kz=MODULE.vacuum_kz(2*np.pi,np.array([-5.,5.]),0.,.025,.0125)
    np.testing.assert_array_equal(kz,kz[::-1])


def test_synthetic_monitor_translation_reconstructs_common_face():
    rng=np.random.default_rng(2306)
    reference=[rng.normal(size=(5,2,2))+1j*rng.normal(size=(5,2,2)) for _ in range(2)]
    order=orders();r=40;dt=.5/r
    kappa=np.array([MODULE.vacuum_kz(o["k0"],o["kx"],o["ky"],1/r,dt) for o in order])
    delta=kappa-np.array([o["kz"] for o in order]);delta0=kappa[2]-order[2]["k0"]
    for gap in (.6,.8,1.):
        reported=[reference[0]*np.exp(1j*(delta+delta0)*gap)[:,None,None],
                  reference[1]*np.exp(1j*(delta-delta0)*gap)[:,None,None]]
        corrected=MODULE.correct_face_amplitudes(*reported,order,r,dt,gap)
        for actual,exact in zip(corrected,reference):
            np.testing.assert_allclose(actual,exact,rtol=1e-14,atol=1e-14)


def test_unit_phase_correction_preserves_power_operator_and_vacuum_identity():
    rng=np.random.default_rng(5);order=orders()
    matrices=[rng.normal(size=(5,2,2))+1j*rng.normal(size=(5,2,2)) for _ in range(2)]
    before=[a.copy() for a in matrices]
    corrected=MODULE.correct_face_amplitudes(*matrices,order,40,.0125,.8)
    for a,b,original in zip(matrices,corrected,before):
        np.testing.assert_array_equal(a,original)
        np.testing.assert_allclose(np.einsum("mai,maj->ij",a.conj(),a),
                                   np.einsum("mai,maj->ij",b.conj(),b),atol=1e-13)
    r=np.zeros((5,2,2),complex);t=r.copy();t[2]=np.exp(2j*np.pi*.43)*np.eye(2)
    a,b=MODULE.correct_face_amplitudes(r,t,order,40,.0125,1.)
    np.testing.assert_array_equal(a,r);np.testing.assert_array_equal(b,t)


@pytest.mark.parametrize("arguments",[
    (2*np.pi,0.,0.,0.,.01),
    (2*np.pi,0.,0.,.025,0.),
    (0.,0.,0.,.025,.0125),
    (2*np.pi,1000.,0.,.025,.0125),
    (2*np.pi,0.,0.,.025,1.),
    (2*np.pi,20.,0.,.025,.0125),
    (np.nan,0.,0.,.025,.0125),
])
def test_invalid_or_nonpropagating_branch_rejected(arguments):
    with pytest.raises(ValueError):MODULE.vacuum_kz(*arguments)


def test_wrong_scattering_shape_rejected():
    with pytest.raises(ValueError,match="axes"):
        MODULE.correct_face_amplitudes(np.eye(2),np.eye(2),orders(),40,.0125,.6)

