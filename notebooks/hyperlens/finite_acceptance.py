"""Bind final finite-device figures to complete, observable-specific acceptance."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def verify_final_receipt(path,stems,*,radiation=False,root=ROOT):
    root=Path(root).resolve()
    receipt=json.loads(Path(path).read_text())
    if receipt.get('all_passed') is not True or receipt.get('complete_device_acceptance') is not True:
        raise ValueError('Final figures require complete device acceptance; use explicitly labeled pilot output otherwise')
    def resolve(stem):
        stem=Path(stem)
        return (stem if stem.is_absolute() else root/stem).resolve()
    accepted={resolve(stem) for stem in receipt.get('accepted_case_stems',[])}
    selected={resolve(stem) for stem in stems}
    if not selected or not selected<=accepted:
        raise ValueError('Every plotted case must be explicitly accepted')
    for stem in selected:
        paths=[stem.with_suffix('.json'),stem.with_suffix('.npz')]
        if radiation:
            rad=stem.with_name(stem.name+'_radiation')
            paths.extend([rad.with_suffix('.json'),rad.with_suffix('.npz')])
        for artifact in paths:
            key=str(artifact.relative_to(root))
            actual=hashlib.sha256(artifact.read_bytes()).hexdigest()
            if receipt.get('evidence_sha256',{}).get(key)!=actual:
                raise ValueError('Acceptance does not match the current numerical evidence: '+key)
    return receipt
