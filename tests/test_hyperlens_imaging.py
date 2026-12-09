"""Independent collection, source, and discrimination controls."""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.special import hankel1
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"notebooks/hyperlens"))
from imaging import (collection_operator, source_spectrum, source_work,
                     fixed_work_scale, best_single_source, refine_single_source, visual_resolution)
from materials import constituents, effective_tensor


def test_far_field_matches_displaced_green_function():
    m=np.arange(-30,31); k=2*np.pi; b=3.; rho=.85; angle=.23
    operator=collection_operator(m,k,b,pupil_order=90,pixel_edges=np.linspace(-2,2,20))
    c=source_spectrum(m,k,rho,[angle])*hankel1(abs(m),k*b)
    exact=np.exp(-1j*k*rho*np.cos(operator.pupil_theta-angle))
    assert np.max(abs(operator.pupil_basis@c-exact)) < 1e-13


def test_central_source_collection_and_parseval_window():
    k=2*np.pi; alpha=np.pi/3
    op=collection_operator([0],k,3,half_aperture=alpha,focus_x=0,
                           pixel_edges=np.linspace(-80,80,4002),pupil_order=640)
    out=op.measure(np.array([hankel1(0,k*3)]))
    expected=2*alpha/(np.pi*k)
    assert out['pupil_power'] == pytest.approx(expected,rel=1e-13)
    assert 0 < expected-out['detector_power'] < .003*expected
    assert np.min(out['pixels']) >= 0


def test_coherent_source_work_includes_mutual_interference():
    m=np.arange(-40,41); k=2*np.pi; rho=.85
    s1=source_spectrum(m,k,rho,[-.13]);s2=source_spectrum(m,k,rho,[.13])
    coherent=source_work(s1+s2,np.zeros_like(s1),k)
    incoherent=source_work(s1,np.zeros_like(s1),k)+source_work(s2,np.zeros_like(s1),k)
    from scipy.special import j0
    assert coherent == pytest.approx(4/k*(1+j0(2*k*rho*np.sin(.13))),rel=1e-13)
    assert abs(coherent-incoherent) > .1
    factor=fixed_work_scale(coherent)
    assert source_work(factor*(s1+s2),np.zeros_like(s1),k) == pytest.approx(1.)
    with pytest.raises(ValueError):fixed_work_scale(1e-8,uncertainty=1e-7)


def test_single_source_brightness_fit_and_false_double_peak():
    u=np.linspace(-3,3,401)
    templates=np.exp(-(u[:,None]-np.array([-.4,0,.4]))**2/.1)
    fit=best_single_source(2.7*templates[:,1],templates,[-.4,0,.4])
    assert fit['relative_residual'] < 1e-14
    assert fit['brightness'] == pytest.approx(2.7)
    assert not visual_resolution(templates[:,1],u,[-.4,.4])['resolved_visual']
    pair=templates[:,0]+templates[:,2]
    assert visual_resolution(pair,u,[-.4,.4])['resolved_visual']


def test_constituent_passivity_and_frequency_units():
    f=np.linspace(.9,1.1,51)
    ag,al=constituents(f)
    assert np.all(ag.imag > 0) and np.all(al.imag == 0)
    # Stored public-library values, obtained before device sweeps.
    a,d=constituents()
    assert a == pytest.approx(-1.8782189399082014+.5930277400132316j,rel=3e-14)
    assert d == pytest.approx(2.6473288996955735,rel=3e-14)
    er,ep=effective_tensor(a,d)
    assert er.real < 0 < ep.real and er.imag > 0 and ep.imag > 0


def test_continuous_single_source_fit_recovers_off_grid_source():
    u=np.linspace(-2,2,201);angles=np.linspace(-.5,.5,21)
    template=lambda angle:np.exp(-((u-angle)/.21)**2)
    library=np.array([template(angle) for angle in angles]).T
    truth=2.3*template(.1379)
    fit=refine_single_source(truth,library,angles,template)
    assert fit['angle'] == pytest.approx(.1379,abs=1e-8)
    assert fit['brightness'] == pytest.approx(2.3,rel=1e-9)
    assert fit['relative_residual'] < 1e-7


def test_periodic_single_source_fit_crosses_angular_seam():
    u=np.linspace(-np.pi,np.pi,101,endpoint=False)
    angles=np.linspace(-np.pi,np.pi,17,endpoint=False)
    template=lambda angle:2+np.cos(u-angle)+.3*np.cos(2*u+2*angle)
    library=np.array([template(angle) for angle in angles]).T
    angle=np.pi-.0023
    fit=refine_single_source(1.7*template(angle),library,angles,template,periodic=True)
    assert abs(np.angle(np.exp(1j*(fit['angle']-angle)))) < 1e-7
    assert fit['relative_residual'] < 1e-7
