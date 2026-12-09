"""Load a recorded FEM solution through its immutable numerical-source snapshot."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def recorded_solution(prefix):
    """Return the saved result, loaded fields, sampling function, and dependency paths."""
    prefix=Path(prefix).resolve()
    result_path=prefix.with_suffix('.json')
    result=json.loads(result_path.read_text())
    metadata_path=prefix.with_name(prefix.name+'.solution.json')
    if hashlib.sha256(metadata_path.read_bytes()).hexdigest()!=result['solution_archive']['metadata_sha256']:
        raise ValueError('Numerical result and solution archive differ')
    metadata=json.loads(metadata_path.read_text())
    snapshot=ROOT/'campaigns/fem3d/source_snapshots'/metadata['source_sha256']['fem3d.py']
    for name,expected in metadata['source_sha256'].items():
        if hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Recorded solver snapshot differs: '+name)
    # Separate postprocessing processes prevent interference with another loaded solver.
    if 'materials' in sys.modules:
        path=Path(sys.modules['materials'].__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['source_sha256']['materials.py']:
            raise RuntimeError('Another material implementation is already imported')
    sys.path.insert(0,str(snapshot))
    spec=importlib.util.spec_from_file_location('recorded_fem3d',snapshot/'fem3d.py')
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    loaded=module.load_solution_archive(metadata_path)
    if loaded['spec']!=result['spec']:raise ValueError('Archive and result specifications differ')
    dependencies=[result_path,metadata_path,*[snapshot/name for name in metadata['source_sha256']]]
    dependencies.extend(metadata_path.parent/entry['name'] for entry in metadata['files'].values())
    return result,loaded,module.sample,dependencies
