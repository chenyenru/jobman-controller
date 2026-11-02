"""Gemma CoT SFT: immutable regional full-state checkpoint transport.

Only worker-local trees are enumerated. GCS access uses exact object names;
COMMITTED.json is written last, and restore requires its caller-pinned hash.
This module does not launch training or relax its smoke/ownership gates.
"""
from __future__ import annotations
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import urllib.request
from resume_guard import validate_resume

EXPERIMENT = 'gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916'
BUCKET = 'rebecca_east5'
PREFIX = 'afterpretraining/gsm8k-synthetic-cot6144/' + EXPERIMENT
REGION = 'us-east5'


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n').encode()


def checksums(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block); md5.update(block); size += len(block)
    return {'size': size, 'sha256': sha.hexdigest(),
            'md5': base64.b64encode(md5.digest()).decode()}


def local_tree(path):
    path = Path(path).absolute()
    if path.is_symlink():
        raise ValueError('Checkpoint root is a symlink')
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError('Checkpoint root must be a directory')
    filesystem = subprocess.check_output(
        ['findmnt', '-n', '-o', 'FSTYPE', '-T', str(resolved)], text=True).strip()
    if filesystem not in {'ext4', 'xfs', 'btrfs', 'tmpfs', 'overlay'}:
        raise ValueError('Checkpoint enumeration requires a known local filesystem: ' + filesystem)
    return resolved


def safe_relative(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or str(p) != name or '\\' in name:
        raise ValueError('Unsafe checkpoint path')
    return p


def validate_metadata(root, step, recipe_hash, data_hash):
    if type(step) is not int or step <= 0:
        raise ValueError('Durable SFT checkpoint requires a positive optimizer step')
    metadata = json.loads((root / '_CHECKPOINT_METADATA').read_text())
    committed = metadata.get('commit_timestamp_nsecs')
    if type(committed) is not int or committed <= 0:
        raise ValueError('Native checkpoint save is not committed')
    handlers = metadata.get('item_handlers') or {}
    if not {'model_params', 'optimizer_state'} <= set(handlers):
        raise ValueError('Checkpoint must contain model and optimizer handlers')
    for name in ('model_params', 'optimizer_state'):
        if not (root / name).is_dir() or not (root / name / '_METADATA').is_file():
            raise ValueError('Incomplete Orbax checkpoint item: ' + name)
    validate_resume(step, metadata.get('custom_metadata') or {},
                    recipe_hash=recipe_hash, data_hash=data_hash)
    return metadata


def inventory(root, step, recipe_hash, data_hash):
    root = local_tree(root)
    validate_metadata(root, step, recipe_hash, data_hash)
    files = []
    # The filesystem was verified local above; never enumerate any GCS mount.
    for directory, dirs, names in os.walk(root, followlinks=False):
        for name in dirs + names:
            child = Path(directory) / name
            if child.is_symlink():
                raise ValueError('Symlinks are not permitted in a checkpoint')
        for name in names:
            child = Path(directory) / name
            if not child.is_file():
                raise ValueError('Non-regular checkpoint entry')
            relative = str(child.relative_to(root)); safe_relative(relative)
            files.append({'path': relative, **checksums(child)})
    return {'schema_version': 1, 'experiment_id': EXPERIMENT, 'bucket': BUCKET,
            'region': REGION, 'prefix': f'{PREFIX}/step-{step:06d}',
            'optimizer_step': step, 'recipe_hash': recipe_hash, 'data_hash': data_hash,
            'files': sorted(files, key=lambda f: f['path'])}


def regional_bucket():
    """Use authenticated compute metadata; caller-supplied zone is insufficient."""
    request = urllib.request.Request(
        'http://metadata.google.internal/computeMetadata/v1/instance/zone',
        headers={'Metadata-Flavor': 'Google'})
    with urllib.request.urlopen(request, timeout=10) as response:
        zone = response.read(1024).decode().rsplit('/', 1)[-1]
    if zone.rsplit('-', 1)[0] != REGION:
        raise ValueError('SFT checkpoint transport requires an east5 compute worker')
    from google.cloud import storage
    bucket = storage.Client(project='vision-mix').get_bucket(BUCKET, timeout=30)
    if bucket.location.upper() != REGION.upper() or bucket.location_type.lower() != 'region':
        raise ValueError('Checkpoint bucket is not exactly single-region east5')
    return bucket


def publish(root, step, recipe_hash, data_hash):
    bucket = regional_bucket()  # Region gate before every remote object operation.
    return publish_to(root, step, recipe_hash, data_hash, bucket)


def publish_to(root, step, recipe_hash, data_hash, bucket):
    """Transport core, also exercised with an in-memory fake bucket in tests."""
    from google.api_core.exceptions import NotFound, PreconditionFailed
    if bucket.name != BUCKET:
        raise ValueError('Wrong checkpoint bucket')
    manifest = inventory(root, step, recipe_hash, data_hash)
    for entry in manifest['files']:
        path = Path(root) / entry['path']
        blob = bucket.blob(manifest['prefix'] + '/' + entry['path'])
        try:
            blob.reload(timeout=30)
        except NotFound:
            try:
                blob.upload_from_filename(str(path), if_generation_match=0,
                                          checksum='md5', timeout=600)
            except PreconditionFailed:
                pass
            blob.reload(timeout=30)
        if int(blob.size) != entry['size'] or blob.md5_hash != entry['md5']:
            raise ValueError('Immutable checkpoint object differs: ' + entry['path'])
        if checksums(path) != {k: entry[k] for k in ('size', 'sha256', 'md5')}:
            raise ValueError('Local checkpoint changed during publication')
        entry['generation'] = int(blob.generation)
    payload = encode(manifest)
    commit = bucket.blob(manifest['prefix'] + '/COMMITTED.json')
    try:
        commit.upload_from_string(payload, content_type='application/json',
                                  if_generation_match=0, checksum='md5', timeout=60)
    except PreconditionFailed:
        if commit.download_as_bytes(timeout=30) != payload:
            raise ValueError('Immutable commit differs')
    return {'manifest_uri': 'gs://' + BUCKET + '/' + commit.name,
            'manifest_sha256': hashlib.sha256(payload).hexdigest(),
            'optimizer_step': step, 'recipe_hash': recipe_hash, 'data_hash': data_hash}


def restore(receipt, destination, recipe_hash, data_hash):
    return restore_from(receipt, destination, recipe_hash, data_hash, regional_bucket())


def restore_from(receipt, destination, recipe_hash, data_hash, bucket):
    if bucket.name != BUCKET:
        raise ValueError('Wrong checkpoint bucket')
    step = receipt['optimizer_step']
    prefix = f'{PREFIX}/step-{step:06d}'
    expected_uri = 'gs://' + BUCKET + '/' + prefix + '/COMMITTED.json'
    if receipt['manifest_uri'] != expected_uri:
        raise ValueError('Receipt is outside the exact experiment and step')
    payload = bucket.blob(prefix + '/COMMITTED.json').download_as_bytes(timeout=30)
    if hashlib.sha256(payload).hexdigest() != receipt['manifest_sha256']:
        raise ValueError('Commit hash mismatch')
    manifest = json.loads(payload)
    expected = dict(schema_version=1, experiment_id=EXPERIMENT, bucket=BUCKET,
                    region=REGION, prefix=prefix, optimizer_step=step,
                    recipe_hash=recipe_hash, data_hash=data_hash)
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Checkpoint manifest identity/configuration mismatch')
    entries = manifest['files']
    names = [e['path'] for e in entries]
    if len(names) != len(set(names)) or not entries:
        raise ValueError('Empty or duplicated manifest paths')
    for entry in entries:
        safe_relative(entry['path'])
        if type(entry.get('generation')) is not int or entry['generation'] <= 0:
            raise ValueError('Missing immutable object generation')
    destination = Path(destination).absolute()
    local_tree(destination.parent)
    # Never replace progress at a destination, even after a prior partial restore.
    if destination.exists() or destination.is_symlink():
        raise ValueError('Restore destination already exists')
    staging = destination.with_name(destination.name + '.restore-incomplete')
    staging.mkdir(mode=0o700)  # Existing partial restore requires explicit inspection.
    try:
        for entry in entries:
            path = staging / entry['path']; path.parent.mkdir(parents=True, exist_ok=True)
            bucket.blob(prefix + '/' + entry['path'], generation=entry['generation']).download_to_filename(
                str(path), if_generation_match=entry['generation'], checksum='md5', timeout=600)
            if checksums(path) != {k: entry[k] for k in ('size', 'sha256', 'md5')}:
                raise ValueError('Restored file checksum mismatch: ' + entry['path'])
        validate_metadata(staging, step, recipe_hash, data_hash)
        # Atomic publication on the same filesystem; no other adapter may write this target.
        if destination.exists():
            raise ValueError('Restore destination appeared during download')
        staging.rename(destination)
    except Exception:
        # Preserve partial data for diagnosis. It is never treated as committed.
        raise
    return destination
