"""Validate an identity-bound worker capture into a controller-local recovery index.

The collector must fetch these two deterministic files from the claimed worker:
checkpoint-index.json and the registered tracked-worker status path. This module
never retires a claim, declares smoke success, or launches a replacement.
"""
import fcntl
import hashlib
import json
from pathlib import Path
import re
import time
from checkpoint_lifecycle import atomic
import regional_checkpoint as transport


def ingest(capture, *, expected_run_id, expected_identity, recipe_hash, data_hash,
           index_path, bucket=None):
    # A real caller uses authenticated same-region access; tests inject a fake.
    if (expected_identity.get('zone') != 'us-east5-b'
            or expected_identity.get('accelerator') != 'v6e-8'
            or type(expected_identity.get('generation')) is not int
            or not expected_identity.get('tpu_name', '').startswith('rebecca')):
        raise ValueError('Unexpected SFT topology or TPU identity')
    status, receipt = capture['status'], capture['receipt']
    for value in (status, receipt):
        if (value.get('run_id') != expected_run_id or value.get('worker') != 0
                or value.get('tpu_name') != expected_identity['tpu_name']):
            raise ValueError('Worker capture does not match the exact run/TPU identity')
    step = receipt.get('optimizer_step')
    if type(step) is not int or step <= 0 or step > 233:
        raise ValueError('Invalid SFT checkpoint step')
    if receipt.get('recipe_hash') != recipe_hash or receipt.get('data_hash') != data_hash:
        raise ValueError('Worker checkpoint recipe/data mismatch')
    digest = receipt.get('manifest_sha256', '')
    if not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('Invalid manifest hash')
    prefix = f'{transport.PREFIX}/step-{step:06d}'
    if receipt.get('manifest_uri') != f'gs://{transport.BUCKET}/{prefix}/COMMITTED.json':
        raise ValueError('Worker checkpoint URI is outside this experiment/step')
    bucket = bucket if bucket is not None else transport.regional_bucket()
    if bucket.name != transport.BUCKET:
        raise ValueError('Unexpected bucket')
    # Exact immutable commit read only, never prefix listing or checkpoint copying.
    payload = bucket.blob(prefix + '/COMMITTED.json').download_as_bytes(timeout=30)
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError('Durable commit hash does not match worker receipt')
    manifest = json.loads(payload)
    expected = dict(schema_version=1, experiment_id=transport.EXPERIMENT,
                    bucket=transport.BUCKET, region=transport.REGION, prefix=prefix,
                    optimizer_step=step, recipe_hash=recipe_hash, data_hash=data_hash)
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Durable manifest configuration differs')
    files = manifest.get('files') or []
    names = [entry['path'] for entry in files]
    required = {'_CHECKPOINT_METADATA', 'model_params/_METADATA', 'optimizer_state/_METADATA'}
    if len(set(names)) != len(names) or not required <= set(names):
        raise ValueError('Incomplete or duplicated full-state manifest')
    for entry in files:
        transport.safe_relative(entry['path'])
        if (type(entry.get('generation')) is not int or entry['generation'] <= 0
                or not re.fullmatch('[0-9a-f]{64}', entry.get('sha256', ''))):
            raise ValueError('Checkpoint file lacks pinned generation/checksum')
    path = Path(index_path)
    transport.local_tree(path.parent)
    with path.with_name(path.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(path.read_text()) if path.exists() else None
        if previous:
            if previous.get('recipe_hash') != recipe_hash or previous.get('data_hash') != data_hash:
                raise ValueError('Controller recovery index belongs to another recipe')
            if previous['optimizer_step'] > step:
                raise ValueError('Refusing to regress controller checkpoint progress')
            if previous['optimizer_step'] == step:
                if previous['manifest_sha256'] != digest:
                    raise ValueError('Conflicting committed checkpoint at the same step')
                return previous  # Identical observations do not renew evidence timestamps.
        record = {k: receipt[k] for k in (
            'optimizer_step', 'recipe_hash', 'data_hash', 'manifest_uri', 'manifest_sha256',
            'run_id', 'worker', 'tpu_name')}
        record.update(identity=expected_identity, indexed_at=time.time(),
                      worker_receipt_recorded_at=receipt.get('recorded_at'),
                      native_restore_verified=False,
                      note='Durable manifest verified; native full-state restore and launch gates still required')
        atomic(path, record)
        return record
