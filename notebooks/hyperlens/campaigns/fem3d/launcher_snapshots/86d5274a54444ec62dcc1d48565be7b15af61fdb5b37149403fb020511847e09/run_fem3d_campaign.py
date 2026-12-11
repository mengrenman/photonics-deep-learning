"""Run a finite, immutable FEM3D manifest with explicit completion receipts.

This wrapper manages only its own child process. It does not grant scientific
acceptance or restart failed cases. Completed cases can be reused only when
their specification, source snapshot, and complete output hashes still match.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    """Receipts are append-only files: an existing attempt is never replaced."""
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def available_gib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 2**20
    raise RuntimeError('Cannot read available workstation memory')


def check_prerequisites(manifest, root):
    for prerequisite in manifest['prerequisites']:
        path = root / prerequisite['path']
        record = json.loads(path.read_text())
        value = record
        for key in prerequisite['key_path']:
            value = value[key]
        if value != prerequisite['equals']:
            raise RuntimeError(f'Unresolved prerequisite: {path}')
        if 'sha256' in prerequisite and digest(path) != prerequisite['sha256']:
            raise RuntimeError(f'Prerequisite changed: {path}')


def check_solution_archive(output, saved):
    """Bind optional native field/mesh archives to the ordinary result receipt."""
    archive=saved.get('solution_archive')
    if archive is None:
        return {}
    metadata=Path(archive['metadata_path'])
    if digest(metadata)!=archive['metadata_sha256']:
        raise RuntimeError('Solution archive metadata hash mismatch')
    hashes={str(metadata):digest(metadata)}
    for entry in archive['files'].values():
        path=output.parent/entry['name']
        if digest(path)!=entry['sha256']:
            raise RuntimeError(f'Solution archive payload hash mismatch: {path}')
        hashes[str(path)]=digest(path)
    return hashes


def verified_completed(output, spec, source_hashes):
    receipt = output.with_suffix('.complete.json')
    if not receipt.exists():
        return False
    completion = json.loads(receipt.read_text())
    saved = json.loads(output.with_suffix('.json').read_text())
    if saved['source_sha256'] != source_hashes:
        raise RuntimeError(f'Completed source hash mismatch: {output}')
    if any(saved['spec'].get(key) != value for key, value in spec.items()):
        raise RuntimeError(f'Completed specification mismatch: {output}')
    for suffix in ('.json', '.npz'):
        if digest(output.with_suffix(suffix)) != completion['output_sha256'][suffix]:
            raise RuntimeError(f'Completed output hash mismatch: {output}')
    if check_solution_archive(output,saved)!=completion.get('archive_sha256',{}):
        raise RuntimeError('Completed solution archive differs from its receipt')
    return True


def run(manifest_path, *, resume=False):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    root = Path(manifest['working_directory']).resolve()
    source = root / manifest['source_snapshot']
    source_hashes = {name: digest(source.parent / name)
                     for name in ('fem3d.py', 'materials.py')}
    if source_hashes != manifest['source_sha256']:
        raise RuntimeError('Immutable source snapshot does not match the manifest')
    if not manifest['cases'] or not manifest['prerequisites']:
        raise ValueError('A finite nonempty case list and prerequisite gates are required')
    cpus = manifest['cpus']
    if not cpus or len(set(cpus)) != len(cpus) or len(cpus) > 64:
        raise ValueError('CPU allocation must be explicit, unique, and at most64')
    if not set(cpus).issubset(os.sched_getaffinity(0)):
        raise RuntimeError('Requested CPUs are unavailable to this launcher')
    receipts = root / manifest['receipts_directory']
    receipts.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    attempt_path = receipts / attempt
    attempt_path.mkdir()
    started = dict(manifest=str(manifest_path), manifest_sha256=digest(manifest_path),
                   source_sha256=source_hashes, cpus=cpus, resume=resume,
                   launcher_sha256=digest(Path(__file__)),
                   started_utc=attempt, running_record_sha256=digest(Path.home()/'work/RUNNING.md'))
    write_new(attempt_path/'started.json', started)
    completed = []
    begin = time.monotonic()
    try:
        check_prerequisites(manifest, root)
        for case in manifest['cases']:
            spec_path = root / case['spec']
            spec = json.loads(spec_path.read_text())
            if digest(spec_path) != case['spec_sha256']:
                raise RuntimeError(f'Case specification changed: {spec_path}')
            if spec['threads'] > len(cpus):
                raise ValueError('Case thread ceiling exceeds its CPU allocation')
            if spec['memory_limit_gib'] > manifest['memory_ceiling_gib']:
                raise ValueError('Case memory ceiling exceeds the campaign allocation')
            output = root / case['output']
            if resume and verified_completed(output, spec, source_hashes):
                completed.append(dict(case=case['id'], disposition='verified_reuse'))
                continue
            existing = [output.with_suffix(s) for s in
                        ('.json', '.npz', '.failure.json', '.complete.json', '.start.json', '.log')
                        if output.with_suffix(s).exists()]
            if existing:
                raise FileExistsError(f'Choose a new attempt output; existing files: {existing}')
            headroom = available_gib()
            if headroom < manifest['minimum_available_gib']:
                raise RuntimeError(f'Insufficient headroom: {headroom:.3f}GiB available')
            output.parent.mkdir(parents=True, exist_ok=True)
            command = ['taskset', '-c', ','.join(map(str, cpus)), manifest['python'],
                       str(source), str(spec_path), str(output)]
            environment = {**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1',
                           'MKL_NUM_THREADS':'1', 'PYTHONPATH':str(root/'src')}
            case_start = dict(case=case['id'], command=command, spec=spec,
                              spec_sha256=digest(spec_path), source_sha256=source_hashes,
                              available_gib=headroom, started_utc=datetime.now(timezone.utc).isoformat())
            write_new(output.with_suffix('.start.json'), case_start)
            with (Path.home()/'work/RUNNING.md').open('a') as stream:
                stream.write(f"\nPhotonics finite FEM case {case['id']}: CPUs{cpus}, "
                             f"{spec['threads']}threads, {spec['memory_limit_gib']}GiB ceiling, "
                             f"{headroom:.2f}GiB available; manifest {manifest_path}; "
                             f"output {output}. One owned child; no automatic failure restart.\n")
            with output.with_suffix('.log').open('x') as log:
                child = subprocess.Popen(command, cwd=root, env=environment,
                                         stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                try:
                    returncode = child.wait(timeout=case['timeout_seconds'])
                except BaseException:
                    # This process group was created here and contains only our case.
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        child.wait()
                    raise
            if returncode:
                raise RuntimeError(f"Case {case['id']} exited with status{returncode}")
            result = json.loads(output.with_suffix('.json').read_text())
            if result['source_sha256'] != source_hashes:
                raise RuntimeError('Completed solve reported a different source snapshot')
            if digest(spec_path) != case['spec_sha256']:
                raise RuntimeError('Case specification changed while the child was running')
            if any(result['spec'].get(key) != value for key, value in spec.items()):
                raise RuntimeError('Completed solve reported a different case specification')
            archive_hashes=check_solution_archive(output,result)
            completion = dict(case=case['id'], status='completed_pending_accuracy_review',
                              source_sha256=source_hashes, spec_sha256=digest(spec_path),
                              output_sha256={s:digest(output.with_suffix(s)) for s in ('.json','.npz')},
                              archive_sha256=archive_hashes,
                              finished_utc=datetime.now(timezone.utc).isoformat())
            write_new(output.with_suffix('.complete.json'), completion)
            completed.append(dict(case=case['id'], disposition='computed_pending_accuracy_review'))
    except BaseException as error:
        write_new(attempt_path/'stopped.json', dict(status='stopped', reason=repr(error),
                  completed=completed, elapsed_seconds=time.monotonic()-begin,
                  restart_policy='No automatic restart; inspect and use a new failed-case output stem.'))
        raise
    write_new(attempt_path/'finished.json', dict(status='completed_pending_accuracy_review',
              completed=completed, elapsed_seconds=time.monotonic()-begin))
    return attempt_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    print(run(args.manifest, resume=args.resume))
