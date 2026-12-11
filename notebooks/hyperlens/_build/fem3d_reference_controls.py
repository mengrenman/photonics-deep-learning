"""Lightweight independent differential/symmetry controls for 3D references."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fem3d import default_spec,source_integral,vacuum_reference

spec=default_spec();k=2*np.pi
points=np.array([[1.45,.4,.6],[-1.5,.25,-.45],[.2,1.6,.7]])
electric,magnetic=vacuum_reference(points,spec,20)
derivative_rows=[]
for step in (1e-3,5e-4):
    de,dh=[],[]
    for axis in range(3):
        offset=np.zeros(3);offset[axis]=step
        ep,hp=vacuum_reference(points+offset,spec,20)
        em,hm=vacuum_reference(points-offset,spec,20)
        de.append((ep-em)/(2*step));dh.append((hp-hm)/(2*step))
    def curl(derivatives):
        return np.column_stack((derivatives[1][:,2]-derivatives[2][:,1],
            derivatives[2][:,0]-derivatives[0][:,2],derivatives[0][:,1]-derivatives[1][:,0]))
    row=dict(step=step,
        faraday_residual=float(np.linalg.norm(curl(de)-1j*k*magnetic)/(k*np.linalg.norm(magnetic))),
        ampere_residual=float(np.linalg.norm(curl(dh)+1j*k*electric)/(k*np.linalg.norm(electric))),
        divergence_E=float(np.linalg.norm(sum(de[j][:,j] for j in range(3)))/(k*np.linalg.norm(electric))),
        divergence_H=float(np.linalg.norm(sum(dh[j][:,j] for j in range(3)))/(k*np.linalg.norm(magnetic))))
    derivative_rows.append(row)

symmetry_rows=[]
for axis,eparity,hparity in ((1,[-1,1,-1],[1,-1,1]),(2,[1,1,-1],[-1,-1,1])):
    reflected=points.copy();reflected[:,axis]*=-1
    er,hr=vacuum_reference(reflected,spec,20)
    symmetry_rows.append(dict(axis=axis,
        E_relative_error=float(np.linalg.norm(er-electric*np.asarray(eparity))/np.linalg.norm(electric)),
        H_relative_error=float(np.linalg.norm(hr-magnetic*np.asarray(hparity))/np.linalg.norm(magnetic))))

point_rows=[]
for sigma in (.001,.0005,.00025):
    test={**spec,'source_sigma':sigma,'source_zsigma':sigma,
          'source_extent':4*sigma,'source_zextent':4*sigma}
    ee,hh=vacuum_reference(points,test,20)
    displacement=points-np.array([spec['rho'],0,0]);r=np.linalg.norm(displacement,axis=1)
    n=displacement/r[:,None];g=np.exp(1j*k*r)/(4*np.pi*r)
    aa=1+1j/(k*r)-1/(k*r)**2;bb=-1-3j/(k*r)+3/(k*r)**2
    direction=np.array([0.,0.,1.]);strength=source_integral(test)
    hp=1j*k*strength*g[:,None]*(aa[:,None]*direction+bb[:,None]*n*n[:,2,None])
    ep=-strength*g[:,None]*(1j*k-1/r)[:,None]*np.cross(n,direction)
    point_rows.append(dict(sigma=sigma,E_relative_error=float(np.linalg.norm(ee-ep)/np.linalg.norm(ep)),
                          H_relative_error=float(np.linalg.norm(hh-hp)/np.linalg.norm(hp))))

assert all(derivative_rows[1][key]<.26*derivative_rows[0][key]
           for key in ('faraday_residual','ampere_residual','divergence_E','divergence_H'))
assert max(row[key] for row in symmetry_rows for key in ('E_relative_error','H_relative_error'))<1e-12
assert all(point_rows[-1][key]<.26*point_rows[-2][key] for key in ('E_relative_error','H_relative_error'))
result=dict(status='passed',differential_maxwell=derivative_rows,vector_mirrors=symmetry_rows,
    small_source_limit=point_rows,
    scope='Exact external Green reference and its vector parities; no extra finite-element solve.',
    source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in (ROOT/'fem3d.py',Path(__file__))})
(ROOT/'results/fem3d_reference_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
