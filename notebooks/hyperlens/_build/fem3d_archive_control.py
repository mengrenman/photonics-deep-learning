"""Check archive reconstruction on a curved, multi-material complex HCurl field.

The deterministic random coefficient field is a serialization control, not a
Maxwell solution or a new physical simulation. No matrix is factored.
"""
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import ngsolve as ng

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fem3d import (default_spec,make_mesh,material_epsilon,sample,
                   save_solution_archive,load_solution_archive)


def run():
    resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30))
    ng.SetNumThreads(1)
    stem=ROOT/'results/fem3d_archive_control'
    if stem.with_suffix('.json').exists() or stem.with_suffix('.npz').exists():
        raise FileExistsError('Preserve the previous archive control')
    started=time.perf_counter()
    spec={**default_spec(), 'empty':False,'delta':.02,'N':2,'height':1.,
          'order':2,'curve_order':5,'maxh':.8,'layer_h':.4,'source_h':.06,
          'threads':1,'memory_limit_gib':8}
    mesh,_=make_mesh(spec)
    fes=ng.HCurl(mesh,order=spec['order'],complex=True,dirichlet='outer|sym_z')
    magnetic=ng.GridFunction(fes)
    rng=np.random.default_rng(20261210)
    magnetic.vec.FV().NumPy()[:]=rng.standard_normal(fes.ndof)+1j*rng.standard_normal(fes.ndof)
    epsilon=material_epsilon(mesh,spec)
    electric=1j/(2*np.pi*spec['frequency']*epsilon)*ng.curl(magnetic)
    r,phi,z=np.meshgrid([.3,.7,.9,1.1,1.3,1.6,2.2],
                        [.17,.6,1.1,1.8,2.4,2.9],[.1,.35],indexing='ij')
    points=np.column_stack(((r*np.cos(phi)).ravel(),(r*np.sin(phi)).ravel(),z.ravel()))
    points=np.concatenate([points,points*np.array([1,-1,1]),points*np.array([1,1,-1])])
    old_e=sample(electric,mesh,points,kind='E',mirror_symmetry=True)
    old_h=sample(magnetic,mesh,points,kind='H',mirror_symmetry=True)
    archive=save_solution_archive(mesh,fes,magnetic,spec,stem)
    restored=load_solution_archive(archive['metadata_path'])
    new_e=sample(restored['electric'],restored['mesh'],points,kind='E',mirror_symmetry=True)
    new_h=sample(restored['magnetic'],restored['mesh'],points,kind='H',mirror_symmetry=True)
    field_errors={key:float(np.linalg.norm(new-old)/np.linalg.norm(old))
                  for key,new,old in [('electric',new_e,old_e),('magnetic',new_h,old_h)]}
    coefficients=float(np.max(abs(magnetic.vec.FV().NumPy()-restored['magnetic'].vec.FV().NumPy())))
    volumes=[]
    for name in mesh.GetMaterials():
        if name=='pml':continue
        old=float(ng.Integrate(1,mesh,definedon=mesh.Materials(name),order=14))
        new=float(ng.Integrate(1,restored['mesh'],definedon=restored['mesh'].Materials(name),order=14))
        volumes.append(dict(material=name,relative_change=abs(new/old-1)))
    target=1e-6
    report=dict(schema='hyperlens-fem3d-archive-control-v1',all_passed=bool(
        max(field_errors.values())<target and coefficients==0 and
        max(row['relative_change'] for row in volumes)<target),
        target=target,field_relative_errors=field_errors,
        maximum_coefficient_difference=coefficients,volume_changes=volumes,
        samples=int(len(points)),ndof=int(fes.ndof),elements=int(mesh.ne),
        ngsolve_version=ng.__version__,archive=archive,
        elapsed_seconds=time.perf_counter()-started,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        control_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interpretation='Deterministic random complex HCurl field, not a Maxwell solution. '
                       'Includes every material, curved interfaces, mirror reconstruction, and PML points. '
                       'No solve or factorization; geometry text serialization is not bitwise exact.')
    with stem.with_suffix('.json').open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    np.savez_compressed(stem.with_suffix('.npz'),points=points,before_E=old_e,before_H=old_h,
                        after_E=new_e,after_H=new_h)
    print(json.dumps(report,indent=2))
    if not report['all_passed']:raise SystemExit(1)


if __name__=='__main__':run()
