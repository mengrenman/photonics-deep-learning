"""Independent finite-source Green checks without importing the FDTD engine."""
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import hankel1
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"notebooks/hyperlens"))
from fdtd_validation import bounded_source_spectrum


@pytest.mark.parametrize("rho,sigma,extent",[(.45,.025,.1),(.25,.09,.16)])
def test_bounded_spectrum_against_direct_green_integral(rho,sigma,extent):
    """The broader truncated case makes a point-source approximation fail."""
    spec=dict(rho=rho,source_sigma=sigma,source_extent=extent)
    orders=np.arange(-40,41)
    spectrum=bounded_source_spectrum(orders,spec,32)
    theta=np.linspace(.073,2*np.pi+.073,57,endpoint=False)
    radius=1.6
    series=(spectrum*hankel1(abs(orders),2*np.pi*radius))@np.exp(1j*orders[:,None]*theta)
    q,w=leggauss(47)
    x,y=np.meshgrid(q*extent,q*extent,indexing='ij')
    weight=np.outer(w,w)*np.exp(-(x*x+y*y)/(2*sigma*sigma))
    weight/=weight.sum()
    distance=np.hypot(radius*np.cos(theta[:,None,None])-rho-x,
                      radius*np.sin(theta[:,None,None])-y)
    direct=np.sum(hankel1(0,2*np.pi*distance)*weight,axis=(1,2))
    assert np.max(abs(series-direct))/np.max(abs(direct)) < 2e-12
