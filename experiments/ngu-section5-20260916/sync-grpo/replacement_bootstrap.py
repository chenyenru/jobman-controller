"""Restore the pinned full state before entering the production loop.

The launcher must stage replacement-recovery.json under its exclusive claim and
set DEEPSCALER_REQUIRE_RECOVERY=1. This module never allocates or claims a TPU.
"""
import json
import time
from pathlib import Path


def prepare(root, claim, protocol, restore_checkpoint, verify_native, save, *, required=False):
    root = Path(root)
    marker = root / 'replacement-recovery.json'
    if not marker.exists():
        if required:
            raise ValueError('Replacement recovery receipt missing; refusing step-zero start')
        return 0
    request = json.loads(marker.read_text())
    if (not claim.get('run_id') or not claim.get('boot_id')
            or request.get('run_id') != claim['run_id']
            or request.get('boot_id') != claim['boot_id']):
        raise ValueError('Replacement request differs from exact tracked claim/boot')
    receipt = request['checkpoint']
    initial_hash = receipt.get('manifest_sha256')
    previous_path = root / 'replacement-restore-verified.json'
    latest_path = root / 'latest-durable.json'
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())
        if (previous.get('run_id') != claim['run_id'] or previous.get('boot_id') != claim['boot_id']
                or previous.get('initial_manifest_sha256', previous.get('manifest_sha256')) != initial_hash):
            raise ValueError('Prior replacement verification identity differs')
        if latest_path.exists():
            latest = json.loads(latest_path.read_text())
            if (type(latest.get('optimizer_step')) is not int
                    or latest['optimizer_step'] < receipt['optimizer_step']
                    or latest.get('protocol_hash') != protocol['protocol_hash']):
                raise ValueError('Latest durable receipt regresses or changes protocol')
            receipt = latest
    step = receipt.get('optimizer_step')
    if type(step) is not int or not 1 <= step <= 1000:
        raise ValueError('Replacement requires positive durable optimizer progress')
    if receipt.get('protocol_hash') != protocol['protocol_hash']:
        raise ValueError('Replacement checkpoint protocol differs')
    committed_path = root / 'latest-committed.json'
    if committed_path.exists():
        committed = json.loads(committed_path.read_text())
        if (committed.get('protocol_hash') != protocol['protocol_hash']
                or type(committed.get('optimizer_step')) is not int
                or committed['optimizer_step'] > step):
            raise ValueError('Newer local progress requires recovery; refusing rollback')
    restore_checkpoint(step, receipt=receipt)
    work = root / f'step-{step-1:05d}'
    durable = json.loads((work / 'durable.json').read_text())
    if durable.get('manifest_sha256') != receipt['manifest_sha256']:
        raise ValueError('Restored checkpoint is not the pinned durable manifest')
    data = json.loads((work / 'data-state.json').read_text())
    update = json.loads((work / 'update.json').read_text())
    if (data.get('optimizer_step') != step or data.get('dataset_revision') != protocol['dataset_revision']
            or data.get('seed') != protocol['seed'] or type(data.get('next_cursor')) is not int
            or data['next_cursor'] < 0 or update.get('optimizer_step') != step
            or update.get('protocol_hash') != protocol['protocol_hash']):
        raise ValueError('Restored optimizer/data progress differs from approved recipe')
    verification = root / 'checkpoint-restore-verified.json'
    # Never accept an old successful smoke receipt as native replacement proof.
    verification.unlink(missing_ok=True)
    verify_native('verify_checkpoint.py', step-1)
    native = json.loads(verification.read_text())
    if (native.get('optimizer_step') != step or native.get('adam_count') != step
            or native.get('protocol_hash') != protocol['protocol_hash']
            or native.get('all_finite') is not True
            or native.get('master_to_inference_weights_equal') is not True):
        raise ValueError('Native full-state replacement restore verification failed')
    save(root / 'latest-committed.json', dict(optimizer_step=step, at=update['at'], protocol_hash=protocol['protocol_hash']))
    save(root / 'replacement-restore-verified.json', dict(run_id=claim['run_id'],boot_id=claim['boot_id'],optimizer_step=step,manifest_sha256=receipt['manifest_sha256'],initial_manifest_sha256=initial_hash,next_cursor=data['next_cursor'],verified_at=time.time()))
    return step
