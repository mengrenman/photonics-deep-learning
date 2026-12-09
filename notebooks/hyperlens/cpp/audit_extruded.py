"""Independent source/cutoff and saved-output acceptance audit for 3D extrusion."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import jv

TOPIC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOPIC))
from fem3d_extruded import source_spectrum,reference
from fem import FEMResult,Region,solve_fem
from layers import make_bilayer_stack
from materials import constituents


def main():
    folder=TOPIC/'results/fem3d_extruded'
    primary=json.loads((folder/'physical_p5_tensor.json').read_text())
    spec=primary['spec'];phi=np.load(folder/'physical_p5_tensor.npz')['phi']
    outputs={};budgets={};source_checks={}
    for cutoff in (28,40,41):
        local={**spec,'source_cutoff':cutoff}
        orders,coeff=source_spectrum(local,44)
        fields,power=reference(local,orders,coeff,phi)
        outputs[cutoff]=fields;budgets[cutoff]=power
    for cutoff in (28,40):
        source_checks[f'cutoff_{cutoff}_vs_41']=dict(
            field=[float(np.linalg.norm(x-y)/np.linalg.norm(y)) for x,y in zip(outputs[cutoff],outputs[41])],
            power={k:abs(budgets[cutoff][k]-budgets[41][k])/abs(budgets[41][k]) for k in budgets[41]})
    # A broader integration domain makes the independent whole-plane Gaussian
    # identity essentially exact, while preserving the original physical pilots.
    gaussian_spec={**spec,'source_extent':8*spec['source_sigma'],'source_quadrature':64}
    m,s=source_spectrum(gaussian_spec)
    k=2*np.pi*spec['frequency'];sigma=spec['source_sigma']
    analytic=-k/4*2*np.pi*sigma*sigma*np.exp(-.5*(k*sigma)**2)*jv(abs(m),k*spec['rho'])
    source_checks['whole_plane_gaussian_identity']=float(np.max(abs(s-analytic))/np.max(abs(analytic)))
    p=budgets[41]
    source_checks['radial_source_output_joule_balance']=abs(p['source_work']-p['output_power']-p['absorbed_power'])/p['source_work']
    orders,source=source_spectrum({**spec,'source_cutoff':40},44)
    edges,eps=make_bilayer_stack(spec['a'],spec['b'],spec['periods'],*constituents(spec['frequency'],spec['damping_scale']))
    # Keep the physical observation radius at 1.6. Put the artificial C++
    # boundary at 1.5 so its tiny FE trace harmonics decay before measurement;
    # the earlier at-boundary control remains saved separately.
    cpp_file=folder/'cpp_matched_gaussian_reference_outer15.npz'
    if cpp_file.exists():
        cpp=FEMResult.load(cpp_file)
        if not np.array_equal(cpp.config['source_orders'],orders) or not np.allclose(cpp.config['source_coefficients'][:,0],source,rtol=1e-13,atol=0):
            raise RuntimeError('Saved C++ reference does not match this source')
    else:
        cpp=solve_fem(edges,[Region(e,elements=32) for e in eps],orders,source,
                      inner_radius=.58,outer_radius=1.5,angular_elements=192,buffer_elements=(12,32))
        cpp.save(cpp_file)
    cpp_fields=cpp.fields(spec['observation_radius'],phi)
    exact_cpp,_=reference({**spec,'source_cutoff':40},orders,source,phi)
    cpp_error=[float(np.linalg.norm(x-y)/np.linalg.norm(y)) for x,y in zip(cpp_fields,exact_cpp)]
    physical_names=['physical_p5_tensor','physical_p5_pml','physical_p6_height',
                    'physical_p5_mesh','physical_p5_quadrature20','physical_p5_curve5']
    comparisons=[]
    base=np.load(folder/'physical_p5_tensor.npz')
    for name in physical_names:
        row=json.loads((folder/(name+'.json')).read_text());arrays=np.load(folder/(name+'.npz'))
        differences=[float(np.linalg.norm(arrays['averaged_'+c]-base['averaged_'+c])/np.linalg.norm(base['averaged_'+c])) for c in ('Hz','Er','Ephi')]
        cpp_difference=[float(np.linalg.norm(arrays['averaged_'+c]-value)/np.linalg.norm(value))
                        for c,value in zip(('Hz','Er','Ephi'),cpp_fields)]
        powers={key:abs(row[key]-primary[key])/abs(primary[key]) for key in ('source_work','output_power','absorbed_power')}
        # Compare to the larger-cutoff reference, not only the source cutoff used
        # in the original run. Full-surface errors include axial variation.
        full=[];cp,sp=np.cos(phi),np.sin(phi)
        values=(arrays['H'][:,:,2],arrays['E'][:,:,0]*cp+arrays['E'][:,:,1]*sp,
                -arrays['E'][:,:,0]*sp+arrays['E'][:,:,1]*cp)
        for value,exact in zip(values,outputs[41]):
            full.append(float(np.sqrt(np.sum(arrays['z_weights'][:,None]*abs(value-exact)**2)/np.sum(abs(exact)**2))))
        reference_power_error={key:abs(row[key]-budgets[41][key])/abs(budgets[41][key]) for key in budgets[41]}
        finite=np.isfinite([*full,*reference_power_error.values(),*differences,*powers.values(),
                            *cpp_difference,row['axial_variation'],row['forbidden_vector_fraction'],row['linear_residual']]).all()
        passed=bool(finite and max(full)<1e-3 and max(reference_power_error.values())<1e-3 and
                    row['axial_variation']<1e-3 and row['forbidden_vector_fraction']<1e-3 and
                    max(cpp_difference)<1e-3 and
                    max(differences)<1e-3 and max(powers.values())<1e-3 and
                    row['linear_residual']<1e-9 and row['source_work']>0 and row['output_power']>0 and row['absorbed_power']>0)
        comparisons.append(dict(name=name,full_surface_error=full,reference_power_error=reference_power_error,
                                primary_field_difference=differences,primary_power_difference=powers,
                                cpp_3d_field_difference=cpp_difference,
                                axial_variation=row['axial_variation'],forbidden_vector_fraction=row['forbidden_vector_fraction'],passed=passed))
    vacuum=json.loads((folder/'vacuum_p5_tensor.json').read_text())
    vacuum_pass=bool(max(vacuum['full_surface_component_relative_error'])<1e-3 and
                     max(vacuum['power_relative_error'].values())<1e-3 and vacuum['axial_variation']<1e-3 and
                     vacuum['forbidden_vector_fraction']<1e-3)
    source_pass=bool(source_checks['whole_plane_gaussian_identity']<1e-11 and
                     source_checks['radial_source_output_joule_balance']<1e-8 and
                     all(max(c['field'])<1e-6 and max(c['power'].values())<1e-6
                         for key,c in source_checks.items() if key.startswith('cutoff')))
    report=dict(schema='periodic-3d-fem-acceptance-v1',target=1e-3,vacuum_passed=vacuum_pass,
                source_checks=source_checks,source_checks_passed=source_pass,cpp_radial_error=cpp_error,
                cpp_power=dict(source_work=float(cpp.input_power[0]),output_power=float(cpp.output_power[0]),absorbed_power=float(cpp.absorbed_power[0])),
                reference_power_cutoff41=budgets[41],physical_controls=comparisons,
                preserved_failed_height_control=json.loads((folder/'physical_p5_height.json').read_text()),
                preserved_failed_height_refinement=json.loads((folder/'physical_p5_height_refined.json').read_text()),
                all_passed=bool(vacuum_pass and source_pass and np.isfinite(cpp_error).all() and max(cpp_error)<1e-3 and all(c['passed'] for c in comparisons)),
                excluded='Native Compound mapped-PML results failed independent vacuum comparison; no finite-height claim.',
                source_hashes={str(p.relative_to(TOPIC)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__),TOPIC/'fem3d_extruded.py',TOPIC/'fem.py',TOPIC/'layers.py')})
    (folder/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not report['all_passed']:raise RuntimeError('One or more declared periodic-control gates failed')


if __name__=='__main__':main()
