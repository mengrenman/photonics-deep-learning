"""Evaluate the finite-source vacuum gate without changing its saved evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def evaluate(stem, tolerance=1e-3):
    stem = Path(stem)
    result = json.loads(stem.with_suffix('.json').read_text())
    if not result['spec']['empty']:
        raise ValueError('This gate is specifically for the finite-source vacuum case')
    metrics = {name:float(result[name]) for name in (
        'vacuum_E_relative_error', 'vacuum_H_relative_error',
        'vacuum_sphere_E_relative_error', 'vacuum_sphere_H_relative_error',
        'vacuum_source_work_relative_error', 'vacuum_radiation_relative_error',
        'source_integral_relative_error', 'green_quadrature_error')}
    metrics['absolute_energy_residual'] = abs(result['energy_residual'])
    metrics['volume_quadrature_change'] = result['volume_quadrature']['change_per_source_work']
    for label in ('surface_refined', 'surface_outer'):
        metrics[label+'_relative_output_change'] = result['surface_controls'][label]['relative_output_change']
    with np.load(stem.with_suffix('.npz')) as arrays:
        finite_arrays = all(np.all(np.isfinite(arrays[name])) for name in arrays.files)
    gates = {name:bool(np.isfinite(value) and value < tolerance)
             for name,value in metrics.items()}
    gates['finite_saved_arrays'] = bool(finite_arrays)
    gates['linear_solve'] = bool(np.isfinite(result['linear_residual']) and result['linear_residual'] < 1e-10)
    gates['positive_source_and_output'] = bool(result['source_work'] > 0 and result['radiation'] > 0)
    return dict(schema='hyperlens-fem3d-vacuum-acceptance-v1',all_passed=all(gates.values()),
                tolerance=tolerance,metrics=metrics,gates=gates,
                result_stem=str(stem.resolve()),source_sha256=result['source_sha256'],
                evidence_sha256={suffix:hashlib.sha256(stem.with_suffix(suffix).read_bytes()).hexdigest()
                                 for suffix in ('.json','.npz')},
                scope='Finite bounded-source vacuum vector fields and powers at the saved settings; '
                      'does not validate material-device fields or an infinite-line-source limit.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stem',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    record=evaluate(args.stem)
    with args.output.open('x') as stream:
        json.dump(record,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(record,indent=2))
    if not record['all_passed']:
        raise SystemExit(1)
