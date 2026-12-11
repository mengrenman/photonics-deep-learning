"""Read saved 3D fields and measure far-field power without a Maxwell solve."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from radiation import (far_field,solid_angle_quadrature,radiation_density,
                       gaussian_magnetic_far_field,relative_vector_error)


def measure(prefix):
    prefix=Path(prefix).resolve()
    metadata=json.loads(prefix.with_suffix('.json').read_text())
    spec=metadata['spec']
    with np.load(prefix.with_suffix('.npz')) as data:
        surface=[data[name] for name in ['surface_points','surface_normals','surface_weights','surface_E','surface_H']]
        additional_surfaces={key:[data[key+'_'+name] for name in ['points','normals','weights','E','H']]
                             for key in ['surface_refined','surface_outer'] if key+'_points' in data}
    directions,weights=solid_angle_quadrature(24,48)
    amplitude=far_field(*surface,directions,k=2*np.pi*spec['frequency'])
    power=float(np.sum(radiation_density(amplitude)*weights))
    coarse_n,coarse_w=solid_angle_quadrature(16,32)
    coarse_f=far_field(*surface,coarse_n,k=2*np.pi*spec['frequency'])
    coarse_power=float(np.sum(radiation_density(coarse_f)*coarse_w))
    cone,cone_weights=solid_angle_quadrature(24,48,axis='x',half_angle=np.pi/3)
    cone_amplitude=far_field(*surface,cone,k=2*np.pi*spec['frequency'])
    collected=float(np.sum(radiation_density(cone_amplitude)*cone_weights))
    coarse_cone,coarse_cone_weights=solid_angle_quadrature(16,32,axis='x',half_angle=np.pi/3)
    coarse_cone_amplitude=far_field(*surface,coarse_cone,k=2*np.pi*spec['frequency'])
    coarse_collected=float(np.sum(radiation_density(coarse_cone_amplitude)*coarse_cone_weights))
    result=dict(schema='hyperlens-fem3d-radiation-v1',input_status=metadata['status'],
                complex_field_norm='solid-angle-weighted vector L2',
                radiated_power=power,collection_cone_half_angle=float(np.pi/3),
                collection_axis='+x',collection_definition='polarization-summed far-field cone power; not the NB06 image operator',
                collected_power=collected,cone_quadrature_difference=abs(collected-coarse_collected)/collected,
                collection_efficiency=collected/metadata['source_work'],
                angular_quadrature_difference=abs(power-coarse_power)/power,
                surface_to_far_power_difference=abs(power-metadata['radiation'])/power,
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [ROOT/'radiation.py',Path(__file__),prefix.with_suffix('.json'),prefix.with_suffix('.npz')]})
    arrays=dict(directions=directions,solid_angle_weights=weights,amplitude=amplitude,
                cone_directions=cone,cone_weights=cone_weights,cone_amplitude=cone_amplitude)
    result['surface_controls']={}
    for name,extra in additional_surfaces.items():
        extra_amplitude=far_field(*extra,directions,k=2*np.pi*spec['frequency'])
        extra_cone=far_field(*extra,cone,k=2*np.pi*spec['frequency'])
        extra_power=float(np.sum(radiation_density(extra_amplitude)*weights))
        extra_collection=float(np.sum(radiation_density(extra_cone)*cone_weights))
        result['surface_controls'][name]=dict(
            complex_field_difference=relative_vector_error(amplitude,extra_amplitude,weights),
            radiation_relative_difference=abs(extra_power-power)/extra_power,
            collection_relative_difference=abs(extra_collection-collected)/extra_collection,
            radiation=extra_power,collected_power=extra_collection)
        arrays[name+'_amplitude']=extra_amplitude
    if spec['empty']:
        exact=gaussian_magnetic_far_field(directions,spec)
        result['vacuum_complex_far_field_error']=relative_vector_error(amplitude,exact,weights)
        result['vacuum_far_power_error']=abs(power/metadata['vacuum_exact_power']-1)
        arrays['exact_amplitude']=exact
    output=prefix.with_name(prefix.name+'_radiation')
    output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(output.with_suffix('.npz'),**arrays)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix',nargs='+',type=Path)
    args=parser.parse_args()
    for prefix in args.prefix:
        result=measure(prefix)
        print(prefix.name,{k:v for k,v in result.items() if k!='source_sha256'},flush=True)
