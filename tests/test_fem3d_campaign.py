"""The finite-run wrapper preserves completed evidence and refuses stale gates."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest


path = Path(__file__).resolve().parents[1]/'notebooks/hyperlens/_build/run_fem3d_campaign.py'
module_spec = importlib.util.spec_from_file_location('finite_campaign', path)
campaign = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(campaign)


@pytest.fixture
def finite_case(tmp_path, monkeypatch):
    home = tmp_path/'home'
    (home/'work').mkdir(parents=True)
    (home/'work/RUNNING.md').write_text('Independent temporary test log.\n')
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    snapshot = tmp_path/'snapshot'
    snapshot.mkdir()
    (snapshot/'materials.py').write_text('# Synthetic control; no solver dependency.\n')
    (snapshot/'fem3d.py').write_text('''import hashlib,json,sys
from pathlib import Path
source=Path(__file__).parent
spec=json.loads(Path(sys.argv[1]).read_text())
output=Path(sys.argv[2])
hashes={name:hashlib.sha256((source/name).read_bytes()).hexdigest()
        for name in ('fem3d.py','materials.py')}
if spec.get('fail'): raise RuntimeError('deliberate child failure')
output.with_suffix('.json').write_text(json.dumps(dict(spec=spec,source_sha256=hashes)))
output.with_suffix('.npz').write_bytes(b'synthetic archive for wrapper hash checks')
''')
    (tmp_path/'gate.json').write_text(json.dumps({'passed':True}))
    (tmp_path/'case.json').write_text(json.dumps(dict(threads=1,memory_limit_gib=1)))
    manifest = dict(working_directory=str(tmp_path), source_snapshot='snapshot/fem3d.py',
                    source_sha256={name:campaign.digest(snapshot/name)
                                   for name in ('fem3d.py','materials.py')},
                    prerequisites=[dict(path='gate.json',key_path=['passed'],equals=True)],
                    cpus=[min(os.sched_getaffinity(0))], receipts_directory='receipts',
                    memory_ceiling_gib=1,minimum_available_gib=0,python=sys.executable,
                    cases=[dict(id='synthetic',spec='case.json',
                                spec_sha256=campaign.digest(tmp_path/'case.json'),
                                output='result',timeout_seconds=15)])
    manifest_path = tmp_path/'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    return tmp_path, manifest_path, manifest


def test_completed_outputs_are_reused_only_after_hash_validation(finite_case):
    root, manifest_path, _ = finite_case
    attempt = campaign.run(manifest_path)
    assert json.loads((attempt/'finished.json').read_text())['status'] == 'completed_pending_accuracy_review'
    original = (root/'result.npz').read_bytes()
    reused = campaign.run(manifest_path, resume=True)
    assert json.loads((reused/'finished.json').read_text())['completed'][0]['disposition'] == 'verified_reuse'
    assert (root/'result.npz').read_bytes() == original
    with pytest.raises(FileExistsError):
        campaign.run(manifest_path)
    (root/'result.npz').write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='output hash mismatch'):
        campaign.run(manifest_path, resume=True)


def test_failed_prerequisite_creates_stop_receipt_and_never_starts_child(finite_case):
    root, manifest_path, _ = finite_case
    (root/'gate.json').write_text(json.dumps({'passed':False}))
    with pytest.raises(RuntimeError, match='Unresolved prerequisite'):
        campaign.run(manifest_path)
    assert not (root/'result.start.json').exists()
    stopped = list((root/'receipts').glob('*/stopped.json'))
    assert len(stopped) == 1


def test_child_failure_is_preserved_and_not_restarted(finite_case):
    root, manifest_path, manifest = finite_case
    (root/'case.json').write_text(json.dumps(dict(threads=1,memory_limit_gib=1,fail=True)))
    manifest['cases'][0]['spec_sha256'] = campaign.digest(root/'case.json')
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match='exited with status'):
        campaign.run(manifest_path)
    assert (root/'result.log').exists()
    assert not (root/'result.complete.json').exists()
    with pytest.raises(FileExistsError):
        campaign.run(manifest_path, resume=True)


def test_changed_source_snapshot_cannot_start_case(finite_case):
    root, manifest_path, _ = finite_case
    (root/'snapshot/materials.py').write_text('# Altered after the manifest was frozen.\n')
    with pytest.raises(RuntimeError, match='source snapshot'):
        campaign.run(manifest_path)
    assert not (root/'result.start.json').exists()


def test_native_archive_payload_is_checked_against_result_receipt(tmp_path):
    metadata=tmp_path/'result.solution.json'
    mesh=tmp_path/'result.mesh.vol.gz'
    field=tmp_path/'result.field.sol'
    metadata.write_text('{}\n')
    mesh.write_bytes(b'synthetic mesh')
    field.write_bytes(b'synthetic complex coefficients')
    saved=dict(solution_archive=dict(metadata_path=str(metadata),
        metadata_sha256=campaign.digest(metadata),files={
            key:dict(name=path.name,sha256=campaign.digest(path))
            for key,path in [('mesh',mesh),('field',field)]}))
    assert len(campaign.check_solution_archive(tmp_path/'result',saved))==3
    field.write_bytes(b'altered coefficients')
    with pytest.raises(RuntimeError,match='payload hash mismatch'):
        campaign.check_solution_archive(tmp_path/'result',saved)
