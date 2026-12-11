"""Measure a declared numerical refinement from saved vector 3D solutions.

This report is one convergence control, not a complete device acceptance receipt.
Differences from a refined numerical solution are estimates, not exact error bounds.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from radiation import relative_vector_error


def compare(coarse,fine,tolerance=1e-3):
    coarse,fine=Path(coarse).resolve(),Path(fine).resolve()
    cm=json.loads(coarse.with_suffix('.json').read_text())
    fm=json.loads(fine.with_suffix('.json').read_text())
    physical=['a','b','periods','height','rho','frequency','source_sigma','source_zsigma',
              'source_extent','source_zextent','empty','damping_scale']
    for key in physical:
        if cm['spec'][key]!=fm['spec'][key]:raise ValueError('Physical parameter changed: '+key)
    for key,default in [('delta',0.),('N',2)]:
        if cm['spec'].get(key,default)!=fm['spec'].get(key,default):raise ValueError('Geometry changed: '+key)
    with np.load(coarse.with_suffix('.npz')) as a,np.load(fine.with_suffix('.npz')) as b:
        fields={}
        for geometry in ['circle','sphere']:
            if not np.allclose(a[geometry+'_points'],b[geometry+'_points'],atol=1e-13,rtol=0):
                raise ValueError('Observation positions differ')
            for component in ['E','H']:
                key=geometry+'_'+component
                fields[key]=float(np.linalg.norm(a[key]-b[key])/np.linalg.norm(b[key]))
    powers={key:abs(cm[key]-fm[key])/max(abs(fm[key]),1e-300)
            for key in ['source_work','radiation','volume_absorption']}
    paths=[coarse.with_suffix('.json'),coarse.with_suffix('.npz'),fine.with_suffix('.json'),fine.with_suffix('.npz'),Path(__file__)]
    report=dict(schema='hyperlens-fem3d-refinement-v1',coarse=str(coarse.relative_to(ROOT)),
                fine=str(fine.relative_to(ROOT)),target=tolerance,field_differences=fields,
                probe_norm='unweighted sampled vector Euclidean norm',
                power_differences=powers,interpretation='observed refinement differences, not exact error bounds')
    radiation_coarse=coarse.with_name(coarse.name+'_radiation')
    radiation_fine=fine.with_name(fine.name+'_radiation')
    if all(p.with_suffix('.json').exists() and p.with_suffix('.npz').exists() for p in [radiation_coarse,radiation_fine]):
        ra=json.loads(radiation_coarse.with_suffix('.json').read_text())
        rb=json.loads(radiation_fine.with_suffix('.json').read_text())
        for prefix,receipt in [(coarse,ra),(fine,rb)]:
            for suffix in ['.json','.npz']:
                path=prefix.with_suffix(suffix)
                if receipt['source_sha256'].get(str(path.relative_to(ROOT)))!=hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError('Radiation receipt does not match its current input: '+str(path))
        for key in ['collection_axis','collection_cone_half_angle','collection_definition','complex_field_norm']:
            if ra[key]!=rb[key]:raise ValueError('Radiation measurement definition changed: '+key)
        with np.load(radiation_coarse.with_suffix('.npz')) as a,np.load(radiation_fine.with_suffix('.npz')) as b:
            if not np.array_equal(a['directions'],b['directions']):raise ValueError('Far-field directions differ')
            radiation=dict(complex_amplitude=relative_vector_error(a['amplitude'],b['amplitude'],b['solid_angle_weights']))
            surface_differences={}
            for surface in ['surface_refined','surface_outer']:
                key=surface+'_amplitude'
                if key in a and key in b:
                    value=dict(complex_amplitude=relative_vector_error(a[key],b[key],b['solid_angle_weights']))
                    for observable in ['radiation','collected_power']:
                        first=ra['surface_controls'][surface][observable]
                        second=rb['surface_controls'][surface][observable]
                        value[observable]=abs(first-second)/max(abs(second),1e-300)
                    coarse_eff=ra['surface_controls'][surface]['collected_power']/cm['source_work']
                    fine_eff=rb['surface_controls'][surface]['collected_power']/fm['source_work']
                    value['collection_efficiency']=abs(coarse_eff-fine_eff)/max(abs(fine_eff),1e-300)
                    surface_differences[surface]=value
            report['radiation_surface_differences']=surface_differences
        radiation.update({key:abs(ra[key]-rb[key])/max(abs(rb[key]),1e-300)
                          for key in ['radiated_power','collected_power','collection_efficiency']})
        report['radiation_differences']=radiation
        for prefix in [radiation_coarse,radiation_fine]:paths.extend([prefix.with_suffix('.json'),prefix.with_suffix('.npz')])
    else:
        report['radiation_differences']=None
        report['radiation_surface_differences']={}
    report['omitted_observables']=[] if report['radiation_differences'] is not None else ['far-field complex amplitude','radiated far-field power','collected cone power','collection efficiency']
    maxima=[*fields.values(),*powers.values(),*(report['radiation_differences'] or {}).values(),
            *(value for surface in report['radiation_surface_differences'].values() for value in surface.values())]
    report['refinement_passed']=bool(np.all(np.isfinite(maxima)) and max(maxima)<=tolerance)
    report['complete_device_acceptance']=False
    paths.append(ROOT/'radiation.py')
    report['source_sha256']={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse',type=Path);parser.add_argument('fine',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    report=compare(args.coarse,args.fine)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ['field_differences','power_differences','radiation_differences','refinement_passed']},indent=2))
