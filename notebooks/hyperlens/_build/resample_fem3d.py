"""Sample wider, denser field slices from an archived solve without refactoring.

Run in the recorded NGSolve environment. The original numerical result remains
unchanged; the separate views contain no claim of improved Maxwell accuracy.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from solution_archive import recorded_solution


def resample(prefix,points=201,clearance=.35):
    import ngsolve as ng
    ng.SetNumThreads(1)
    prefix=Path(prefix).resolve()
    output=prefix.with_name(prefix.name+'_views')
    if any(output.with_suffix(s).exists() for s in ['.json','.npz']):
        raise FileExistsError('Preserve earlier views; choose a distinct source result')
    if points<3 or clearance<=0:raise ValueError('Positive clearance and at least three samples required')
    result,loaded,sample,dependencies=recorded_solution(prefix)
    spec=loaded['spec']
    x=np.linspace(-spec['b']-clearance,spec['b']+clearance,points)
    z=np.linspace(-spec['height']/2-clearance,spec['height']/2+clearance,points)
    pml_start=np.hypot(spec['b'],spec['height']/2)+spec['gap']
    arrays={}
    for plane,vertical in [('xy',x),('xz',z)]:
        xx,vv=np.meshgrid(x,vertical,indexing='ij')
        grid=np.column_stack((xx.ravel(),vv.ravel(),np.zeros(xx.size))) if plane=='xy' else np.column_stack((xx.ravel(),np.zeros(xx.size),vv.ravel()))
        inside=np.linalg.norm(grid,axis=1)<pml_start-.03
        in_source=((abs(grid[:,0]-spec['rho'])<=spec['source_extent'])&
                   (abs(grid[:,1])<=spec['source_extent'])&
                   (abs(grid[:,2])<=spec['source_zextent']))
        valid=inside&~in_source
        arrays[plane+'_x']=x
        arrays[plane+'_vertical']=vertical
        arrays[plane+'_valid']=valid.reshape(xx.shape)
        for kind,key in [('E','electric'),('H','magnetic')]:
            values=np.zeros((len(grid),3),dtype=complex)
            values[valid]=sample(loaded[key],loaded['mesh'],grid[valid],kind=kind,
                                 mirror_symmetry=spec['mirror_symmetry'])
            if not np.all(np.isfinite(values)):raise FloatingPointError('Nonfinite resampled field')
            arrays[plane+'_'+kind]=values.reshape((*xx.shape,3))
    paths=[*dependencies,ROOT/'solution_archive.py',Path(__file__)]
    np.savez_compressed(output.with_suffix('.npz'),**arrays)
    receipt=dict(schema='hyperlens-fem3d-views-v1',input=str(prefix.relative_to(ROOT)),
        input_status=result['status'],points_per_axis=points,clearance=clearance,
        mask='Bounded source support and points within0.03 of the PML onset are unplotted',
        interpretation='Resampling a stored phasor solution; no new solve or accuracy claim',
        arrays_sha256=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix',type=Path)
    parser.add_argument('--points',type=int,default=201)
    parser.add_argument('--clearance',type=float,default=.35)
    args=parser.parse_args()
    print(json.dumps(resample(args.prefix,args.points,args.clearance),indent=2))
