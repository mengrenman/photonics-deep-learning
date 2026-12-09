"""Prevent partial or stale numerical evidence from authorizing final figures."""
import hashlib
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'notebooks/hyperlens'))
from finite_acceptance import verify_final_receipt


def receipt_fixture(root):
    (root/'results').mkdir()
    paths=[root/('results/case'+suffix) for suffix in ['.json','.npz','_radiation.json','_radiation.npz']]
    for index,path in enumerate(paths):path.write_bytes(str(index).encode())
    receipt=dict(all_passed=True,complete_device_acceptance=True,accepted_case_stems=['results/case'],
        evidence_sha256={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    path=root/'acceptance.json';path.write_text(json.dumps(receipt))
    return path,receipt,paths


def test_complete_receipt_binds_actual_figure_inputs(tmp_path):
    path,_,_=receipt_fixture(tmp_path)
    assert verify_final_receipt(path,['results/case'],radiation=True,root=tmp_path)['all_passed']


def test_partial_receipt_cannot_authorize_unwatermarked_figures(tmp_path):
    path,receipt,_=receipt_fixture(tmp_path)
    receipt['complete_device_acceptance']=False;path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='complete device acceptance'):
        verify_final_receipt(path,['results/case'],root=tmp_path)


@pytest.mark.parametrize('index',[0,1,2,3])
def test_changed_field_or_radiation_artifact_invalidates_acceptance(tmp_path,index):
    path,_,paths=receipt_fixture(tmp_path)
    paths[index].write_bytes(b'changed after acceptance')
    with pytest.raises(ValueError,match='current numerical evidence'):
        verify_final_receipt(path,['results/case'],radiation=True,root=tmp_path)
