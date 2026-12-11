"""Combine an observed device refinement with independent per-solve controls.

This is an order/mesh/PML-pair gate, not complete finite-device acceptance.
The independent geometry, mesh, and PML controls remain separately required.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_fem3d import compare

ROOT=Path(__file__).resolve().parents[1]


def radiation_controls(stem,tolerance=1e-3):
    stem=Path(stem).resolve()
    receipt=stem.with_name(stem.name+'_radiation').with_suffix('.json')
    if not receipt.exists():
        return dict(available=False,all_passed=False,reason='Radiation receipt is missing')
    record=json.loads(receipt.read_text())
    for suffix in ('.json','.npz'):
        path=stem.with_suffix(suffix)
        if record['source_sha256'].get(str(path.relative_to(ROOT)))!=hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Radiation receipt does not match its saved field evidence')
    metrics={key:record[key] for key in ('cone_quadrature_difference',
             'angular_quadrature_difference','surface_to_far_power_difference')}
    for label in ('surface_refined','surface_outer'):
        for key in ('complex_field_difference','radiation_relative_difference','collection_relative_difference'):
            metrics[label+'_'+key]=record['surface_controls'][label][key]
    gates={key:bool(np.isfinite(value) and value<tolerance) for key,value in metrics.items()}
    return dict(available=True,all_passed=all(gates.values()),metrics=metrics,gates=gates,
                receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())


def solve_controls(stem,tolerance=1e-3):
    stem=Path(stem)
    record=json.loads(stem.with_suffix('.json').read_text())
    metrics=dict(absolute_energy_residual=abs(record['energy_residual']),
                 source_integral_relative_error=record['source_integral_relative_error'],
                 volume_quadrature_change=record['volume_quadrature']['change_per_source_work'])
    for key in ('surface_refined','surface_outer'):
        metrics[key+'_relative_output_change']=record['surface_controls'][key]['relative_output_change']
    volumes=record.get('material_volumes',[])
    metrics['maximum_material_volume_error']=max(
        (row['relative_error'] for row in volumes),default=0.)
    with np.load(stem.with_suffix('.npz')) as arrays:
        finite_fields=all(np.all(np.isfinite(arrays[name])) for name in arrays.files)
    gates={key:bool(np.isfinite(value) and value<tolerance) for key,value in metrics.items()}
    gates['finite_fields']=bool(finite_fields)
    gates['material_volumes_recorded']=bool(record['spec']['empty'] or
                                            len(volumes)==2*record['spec']['periods'])
    gates['linear_residual']=bool(np.isfinite(record['linear_residual']) and record['linear_residual']<1e-10)
    gates['passive_powers']=bool(record['source_work']>0 and record['radiation']>0
                              and record['volume_absorption']>=-1e-12*record['source_work'])
    return dict(metrics=metrics,gates=gates,all_passed=all(gates.values()))


def evaluate(coarse,fine,tolerance=1e-3):
    refinement=compare(coarse,fine,tolerance)
    controls={label:solve_controls(stem,tolerance)
              for label,stem in [('coarse',coarse),('fine',fine)]}
    primary=list(refinement['field_differences'].values())+list(refinement['power_differences'].values())
    primary_passed=bool(np.all(np.isfinite(primary)) and max(primary)<tolerance)
    radiation={label:radiation_controls(stem,tolerance)
               for label,stem in [('coarse',coarse),('fine',fine)]}
    radiation_differences=refinement['radiation_differences']
    radiation_surface_differences=refinement['radiation_surface_differences']
    surface_values=[value for surface in radiation_surface_differences.values()
                    for value in surface.values()]
    radiation_pair_passed=bool(radiation_differences is not None and
        set(radiation_surface_differences)=={'surface_refined','surface_outer'} and
        all(np.isfinite(value) and value<tolerance
            for value in [*radiation_differences.values(),*surface_values]))
    raw_passed=primary_passed and all(row['all_passed'] for row in controls.values())
    report=dict(schema='hyperlens-fem3d-refinement-acceptance-v1',tolerance=tolerance,
                raw_pair_passed=raw_passed,
                raw_pair_scope='Partial: saved circle/sphere fields, three powers, and per-solve controls only.',
                primary_field_power_pair_passed=primary_passed,per_solve_controls=controls,
                radiation_pair_passed=radiation_pair_passed,radiation_per_solve_controls=radiation,
                all_requested_pair_checks_passed=raw_passed and radiation_pair_passed and
                    all(row['all_passed'] for row in radiation.values()),
                all_passed=False,accepted_case_stems=[],
                refinement=refinement,complete_device_acceptance=False,
                scope='Observed complex-field and separate-power refinement with volume/surface controls. '
                      'This pair does not replace independent mesh, curved-geometry, PML, and radiation controls.',
                evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse',type=Path)
    parser.add_argument('fine',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    report=evaluate(args.coarse,args.fine)
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(report,indent=2))
    if not report['raw_pair_passed']:
        raise SystemExit(1)
