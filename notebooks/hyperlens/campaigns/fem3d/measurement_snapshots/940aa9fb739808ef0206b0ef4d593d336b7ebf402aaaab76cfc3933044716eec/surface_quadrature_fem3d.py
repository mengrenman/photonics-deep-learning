"""Converge closed-surface measurements while holding FEM coefficients fixed.

The manifest lists finite composite quadratures and explicit pair comparisons.
Every completed measurement is preserved. This is not a new Maxwell solve, and
passing this report alone cannot establish material-device accuracy.
"""
import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from radiation import far_field,radiation_density,relative_vector_error,solid_angle_quadrature
from surface_sampling import cylinder_panels


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(prefix,manifest_path,output):
    import ngsolve as ng
    from fem3d import load_solution_archive,sample
    ng.SetNumThreads(2)
    prefix,manifest_path,output=map(lambda p:Path(p).resolve(),(prefix,manifest_path,output))
    source=json.loads(prefix.with_suffix('.json').read_text())
    archive_path=prefix.with_name(prefix.name+'.solution.json')
    if digest(archive_path)!=source['solution_archive']['metadata_sha256']:
        raise ValueError('Solution archive does not match its numerical result')
    manifest=json.loads(manifest_path.read_text())
    loaded=load_solution_archive(archive_path)
    spec=loaded['spec']
    if spec!=source['spec']:raise ValueError('Physical/numerical specifications differ')
    dependencies=[prefix.with_suffix('.json'),archive_path,manifest_path,Path(__file__),
                  ROOT/'fem3d.py',ROOT/'materials.py',ROOT/'radiation.py',ROOT/'surface_sampling.py']
    dependencies.extend(archive_path.parent/entry['name'] for entry in loaded['metadata']['files'].values())
    hashes={str(p.relative_to(ROOT)):digest(p) for p in dependencies}
    directions,weights=solid_angle_quadrature(24,48)
    cone,cone_weights=solid_angle_quadrature(24,48,axis='x',half_angle=np.pi/3)
    observations=np.concatenate([directions,cone])
    output.mkdir(parents=True,exist_ok=True)
    rows={};arrays={}
    for case in manifest['cases']:
        name=case['name'];receipt_path=output/(name+'.json');data_path=output/(name+'.npz')
        if receipt_path.exists() or data_path.exists():
            if not(receipt_path.exists() and data_path.exists()):raise RuntimeError('Preserve partial measurement; choose another output directory')
            row=json.loads(receipt_path.read_text())
            if row['source_sha256']!=hashes or row['quadrature']!=case or row['arrays_sha256']!=digest(data_path):
                raise ValueError('Saved measurement does not match the frozen inputs')
            with np.load(data_path) as saved:data={key:saved[key] for key in saved.files}
            rows[name]=row;arrays[name]=data
            continue
        started=time.perf_counter()
        radius=spec['b']+case['clearance'];halfheight=spec['height']/2+case['clearance']
        if np.hypot(radius,halfheight)>=np.hypot(spec['b'],spec['height']/2)+spec['gap']:
            raise ValueError('Entire collection cylinder must remain inside the PML onset')
        points,normals,area,faces=cylinder_panels(radius,halfheight,
            case['axial_panels'],case['radial_panels'],case['angular_panels'],
            case.get('order',4),case.get('angular_shift',0.))
        electric=sample(loaded['electric'],loaded['mesh'],points,kind='E',mirror_symmetry=spec['mirror_symmetry'])
        magnetic=sample(loaded['magnetic'],loaded['mesh'],points,kind='H',mirror_symmetry=spec['mirror_symmetry'])
        flux=.5*np.sum(np.real(np.cross(electric,np.conj(magnetic)))*normals,axis=1)
        face_power=np.array([np.sum(area[faces==i]*flux[faces==i]) for i in range(3)])
        amplitude=far_field(points,normals,area,electric,magnetic,observations,k=2*np.pi*spec['frequency'])
        whole,cap=amplitude[:len(directions)],amplitude[len(directions):]
        radiated=float(np.sum(weights*radiation_density(whole)))
        collected=float(np.sum(cone_weights*radiation_density(cap)))
        data=dict(directions=directions,solid_angle_weights=weights,amplitude=whole,
                  cone_directions=cone,cone_weights=cone_weights,cone_amplitude=cap,face_powers=face_power)
        np.savez_compressed(data_path,**data)
        row=dict(schema='hyperlens-fem3d-surface-measurement-v1',quadrature=case,
            samples=len(points),radius=radius,halfheight=halfheight,
            closed_surface_power=float(face_power.sum()),face_powers=face_power.tolist(),
            radiated_power=radiated,collected_power=collected,collection_efficiency=collected/source['source_work'],
            surface_far_relative_difference=abs(face_power.sum()-radiated)/radiated,
            energy_residual=(source['source_work']-source['volume_absorption']-face_power.sum())/source['source_work'],
            elapsed_seconds=time.perf_counter()-started,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
            source_sha256=hashes,arrays_sha256=digest(data_path))
        receipt_path.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
        rows[name]=row;arrays[name]=data
        print(name,{'samples':len(points),'seconds':row['elapsed_seconds'],'radiation':radiated},flush=True)
        del points,normals,area,faces,electric,magnetic,flux,amplitude
    comparisons=[]
    for pair in manifest['comparisons']:
        first,second=pair['first'],pair['second'];a,b=rows[first],rows[second]
        changes=dict(complex_amplitude=relative_vector_error(arrays[first]['amplitude'],arrays[second]['amplitude'],weights))
        changes.update({key:abs(a[key]-b[key])/abs(b[key]) for key in ['closed_surface_power','radiated_power','collected_power','collection_efficiency']})
        # Face values are normalized to total outgoing power to avoid unstable dark-face fractions.
        face_change=np.abs(np.asarray(a['face_powers'])-np.asarray(b['face_powers']))/abs(b['closed_surface_power'])
        checked=[*changes.values(),*(face_change if pair['kind']=='quadrature' else [])]
        comparisons.append(dict(**pair,changes=changes,face_changes_per_total_radiation=face_change.tolist(),
            passed=bool(np.isfinite(checked).all() and max(checked)<=manifest['target'])))
    report=dict(schema='hyperlens-fem3d-surface-audit-v1',input=str(prefix.relative_to(ROOT)),
        target=manifest['target'],comparisons=comparisons,
        quadrature_passed=all(row['passed'] for row in comparisons if row['kind']=='quadrature'),
        surface_position_passed=all(row['passed'] for row in comparisons if row['kind']=='surface_position'),
        quadrature_and_surface_passed=all(row['passed'] for row in comparisons),
        complete_device_acceptance=False,
        scope='Fixed archived coefficients; separate volume/mesh/order/PML/source checks still required',
        surface_interpretation='Surface-position sensitivity isolates field error only after both surface quadratures pass',
        face_interpretation='Separate face powers gate same-surface quadrature only; their partition can change on moving the cylinder',
        source_sha256=hashes,case_receipts={name:digest(output/(name+'.json')) for name in rows})
    report_path=output/'summary.json'
    if report_path.exists():
        if json.loads(report_path.read_text())!=report:raise FileExistsError('Preserve earlier summary')
    else:report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix',type=Path);parser.add_argument('manifest',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();run(args.prefix,args.manifest,args.output)
