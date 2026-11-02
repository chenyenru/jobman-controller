"""Retire redundant local validation saves only after a verified GCS restore.

Never operates on production paths. The immutable regional step-2 payload and
the checksum-verified restored copy remain available for recovery.
"""
import json
from pathlib import Path
import shutil

from checkpoint_archive import checked_bucket, local_disk

WORK = Path('/home/rebecca/four-experiments-20260905/geo3k/restore-validation-20260907')


def cleanup(client):
    if WORK.resolve() != WORK:
        raise ValueError('Validation root must not be redirected')
    local_disk(WORK)
    receipt = json.loads((WORK/'latest-durable-checkpoint.json').read_text())
    expected = 'qwen3vl-geo3k/validation-v6e8-20260907/checkpoint-000002.tar'
    if receipt.get('object') != expected or receipt.get('step') != 2:
        raise ValueError('Step-2 validation save has not completed')
    bucket, region = checked_bucket(client, 'rebecca_east5')
    durable = json.loads(bucket.blob(expected+'.json').download_as_bytes())
    payload = bucket.get_blob(expected)
    if (durable != receipt or receipt.get('region') != region or payload is None
            or str(payload.generation) != str(receipt['generation'])
            or (payload.metadata or {}).get('sha256') != receipt['sha256']):
        raise ValueError('Durable validation identity mismatch')
    restored = WORK/'restored'/'2'/'_CHECKPOINT_METADATA'
    if restored.resolve() != restored:
        raise ValueError('Restored checkpoint must not be redirected')
    local_disk(restored.parent)
    # restore() unlinks the archive only after SHA256 verification and complete
    # extraction. Its presence means extraction may still be in progress.
    if (WORK/'restored'/'restore-000002.tar').exists():
        raise ValueError('Restore still in progress')
    metadata = json.loads(restored.read_text())
    if (metadata.get('commit_timestamp_nsecs') != receipt['checkpoint_commit_timestamp_nsecs']
            or metadata.get('custom_metadata', {}).get('total_updates') != 2):
        raise ValueError('Restored full-state identity mismatch')
    source = WORK/'source'
    if source.resolve() != source:
        raise ValueError('Source must not be redirected')
    removed = []
    for step in (1, 2):
        path = source/str(step)
        if not path.exists():
            continue
        if path.is_symlink() or not (path/'_CHECKPOINT_METADATA').is_file():
            raise ValueError('Refusing non-finalized validation source')
        local_disk(path)
        shutil.rmtree(path)
        removed.append(str(path))
    return dict(removed=removed, recoverable_from=expected, restored_copy=str(WORK/'restored'/'2'))


if __name__ == '__main__':
    import argparse
    import time
    from google.cloud import storage
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-seconds', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.wait_seconds <= 1800:
        raise ValueError('Bounded validation wait required')
    deadline = time.monotonic() + args.wait_seconds
    # Local disk only: wait on two exact paths, never poll Cloud Storage.
    while (not (WORK/'restored'/'2'/'_CHECKPOINT_METADATA').is_file()
           or (WORK/'restored'/'restore-000002.tar').exists()):
        if time.monotonic() >= deadline:
            raise TimeoutError('Validation restore has not completed; sources retained')
        time.sleep(2)
    print(json.dumps(cleanup(storage.Client()), sort_keys=True))
