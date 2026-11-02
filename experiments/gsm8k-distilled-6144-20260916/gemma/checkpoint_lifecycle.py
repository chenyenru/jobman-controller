"""Tracked SFT smoke checkpoint lifecycle; no scheduling or production gate changes."""
import json
import os
from pathlib import Path
import time
import regional_checkpoint as transport

LOCAL_ROOT = Path('/home/rebecca/gemma4-cot6144-runtime/local-checkpoints')


def atomic(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(data, stream, sort_keys=True)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def phase(root, run_id, value, step):
    atomic(Path(root) / 'checkpoint-status.json', {
        'run_id': run_id, 'worker': 0, 'phase': value,
        'checkpoint_step': step, 'observed_at': time.time()})
    print(f'COT_PHASE={value} checkpoint_step={step}', flush=True)


def local_parent(checkpoint_dir):
    path = Path(checkpoint_dir)
    if not path.is_absolute():
        raise ValueError('Checkpoint directory must be absolute')
    resolved = path.resolve()
    if not resolved.is_relative_to(LOCAL_ROOT) or resolved == LOCAL_ROOT:
        raise ValueError('Checkpoint directory is outside the worker-local runtime')
    current = path
    while True:
        if current.is_symlink():
            raise ValueError('Checkpoint path contains a symlink')
        if current == current.parent:
            break
        current = current.parent
    ancestor = path
    while not ancestor.exists():
        ancestor = ancestor.parent
    transport.local_tree(ancestor)
    path.mkdir(parents=True, exist_ok=True)
    return path


def identity(run_id, worker):
    if not run_id or worker != 0:
        raise ValueError('This recipe requires a tracked single-worker run')


def publish_closed_checkpoint(checkpoint_dir, step, recipe_hash, data_hash,
                              *, root, run_id, worker=0, publisher=None):
    identity(run_id, worker)
    parent = local_parent(checkpoint_dir)
    index_path = Path(root) / 'checkpoint-index.json'
    prior = json.loads(index_path.read_text()) if index_path.exists() else None
    if prior and (prior.get('recipe_hash') != recipe_hash or prior.get('data_hash') != data_hash
                  or prior.get('optimizer_step', 0) > step):
        raise ValueError('Checkpoint index conflicts with this recipe or would regress progress')
    phase(root, run_id, 'CHECKPOINT_PUBLISHING', step)
    receipt = (publisher or transport.publish)(parent / str(step), step, recipe_hash, data_hash)
    expected_uri = f'gs://{transport.BUCKET}/{transport.PREFIX}/step-{step:06d}/COMMITTED.json'
    if (receipt.get('optimizer_step') != step or receipt.get('recipe_hash') != recipe_hash
            or receipt.get('data_hash') != data_hash or receipt.get('manifest_uri') != expected_uri
            or len(receipt.get('manifest_sha256', '')) != 64):
        raise ValueError('Publisher returned an invalid durable receipt')
    if prior and prior['optimizer_step'] == step and prior['manifest_sha256'] != receipt['manifest_sha256']:
        raise ValueError('Committed checkpoint at this step differs from existing recovery index')
    record = dict(receipt, run_id=run_id, worker=worker, tpu_name=os.environ.get("TPU_NAME"), recorded_at=time.time())
    # The controller must fetch/validate this exact receipt before retiring a claim.
    atomic(index_path, record)
    phase(root, run_id, 'CHECKPOINT_COMMITTED', step)
    return record


def restore_for_smoke(checkpoint_dir, receipt_path, expected_step, recipe_hash, data_hash,
                      *, root, run_id, worker=0, restorer=None):
    identity(run_id, worker)
    if expected_step != 1:
        raise ValueError('Only the authorized step-one smoke restore is enabled')
    receipt = json.loads(Path(receipt_path).read_text())
    if (receipt.get('optimizer_step') != expected_step or receipt.get('recipe_hash') != recipe_hash
            or receipt.get('data_hash') != data_hash):
        raise ValueError('Recovery receipt does not match the exact smoke/configuration')
    parent = local_parent(checkpoint_dir)
    destination = parent / str(expected_step)
    phase(root, run_id, 'CHECKPOINT_DOWNLOADING', expected_step)
    (restorer or transport.restore)(receipt, destination, recipe_hash, data_hash)
    # This proves transport only. Native optimizer/data restore happens in trainer setup.
    phase(root, run_id, 'CHECKPOINT_DOWNLOAD_VERIFIED', expected_step)
    return receipt
