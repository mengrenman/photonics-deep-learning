"""Geometric integral identities independent of any Maxwell field implementation."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'notebooks/hyperlens'))
from surface_sampling import cylinder_panels


@pytest.mark.parametrize('radius,halfheight,shift',[(1.1,.7,0.),(1.6,1.8,.5)])
def test_closed_cylinder_area_and_divergence(radius,halfheight,shift):
    points,normals,weights,faces=cylinder_panels(radius,halfheight,7,9,32,4,shift)
    expected=[4*np.pi*radius*halfheight,np.pi*radius**2,np.pi*radius**2]
    np.testing.assert_allclose([weights[faces==i].sum() for i in range(3)],expected,rtol=2e-14)
    np.testing.assert_allclose(np.linalg.norm(normals,axis=1),1,atol=2e-15)
    np.testing.assert_allclose(weights@normals,0,atol=5e-13)
    volume=2*np.pi*radius**2*halfheight
    # Divergence theorem applied separately to the nine coordinate-vector products.
    moment=np.einsum('n,ni,nj->ij',weights,points,normals)
    np.testing.assert_allclose(moment,volume*np.eye(3),rtol=2e-13,atol=5e-13)
