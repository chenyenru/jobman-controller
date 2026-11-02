"""Validate a pinned production checkpoint before replacement-host restoration.

Pure validation only: no cloud requests, downloads, claims, or launches.
"""
import base64
import hashlib
import json
from pathlib import PurePosixPath

BUCKET = 'rebecca_europe_west4'
PREFIX = 'ngu-sync-grpo/qwen3-4b-base-deepscaler-sync-grpo-20260917'
REQUIRED = {'training/_METADATA', 'weights/_METADATA', 'data-state.json',
            'update.json', 'protocol.json', 'runtime-sources.tar.gz'}


def validate(raw, receipt, protocol_hash):
    step = receipt.get('optimizer_step')
    if type(step) is not int or not 1 <= step <= 1000:
        raise ValueError('Replacement must resume a positive committed optimizer step')
    prefix = f'{PREFIX}/step-{step:05d}'
    if receipt.get('manifest_uri') != f'gs://{BUCKET}/{prefix}/COMMITTED.json':
        raise ValueError('Checkpoint location differs from authorized regional experiment')
    if receipt.get('protocol_hash') != protocol_hash:
        raise ValueError('Checkpoint protocol differs from the approved recipe')
    if hashlib.sha256(raw).hexdigest() != receipt.get('manifest_sha256'):
        raise ValueError('Checkpoint manifest differs from durable receipt')
    m = json.loads(raw)
    if (m.get('usable_for_training') is not True or m.get('optimizer_step') != step
            or m.get('protocol_hash') != protocol_hash or m.get('region') != 'europe-west4'
            or m.get('bucket') != BUCKET or m.get('prefix') != prefix
            or m.get('raw_responses_included') is not False):
        raise ValueError('Manifest is outside approved full-state checkpoint scope')
    paths = set()
    for f in m.get('files', []):
        name = f['path']; path = PurePosixPath(name)
        if (not path.parts or path.is_absolute() or '..' in path.parts or str(path) != name or name in paths
                or not (name in REQUIRED or path.parts[0] in {'training', 'weights'})):
            raise ValueError('Invalid or duplicate checkpoint object path')
        if type(f.get('generation')) is not int or f['generation'] <= 0:
            raise ValueError('Checkpoint object generation is not pinned')
        if type(f.get('size')) is not int or f['size'] < 0:
            raise ValueError('Invalid checkpoint object size')
        if len(base64.b64decode(f.get('crc32c', ''), validate=True)) != 4:
            raise ValueError('Invalid checkpoint checksum')
        paths.add(name)
    if not REQUIRED <= paths:
        raise ValueError('Full-state recovery metadata or runtime sources are missing')
    return m
