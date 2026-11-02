"""Validate fresh launch evidence and the complete sealed worker payload."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

REQUIRED = (
    'exact_identity_verified', 'all_devices_idle', 'exclusive_claim',
    'region_local_checkpoint_verified', 'tracked_observer_registered',
    'wandb_authenticated', 'runtime_hashes_verified', 'full_config_checked',
)


def validate(root, evidence, expected_tpu, now):
    for key in REQUIRED:
        if evidence.get(key) is not True:
            raise RuntimeError('Unverified launch prerequisite: ' + key)
    verified_at = evidence.get('verified_at')
    if (type(verified_at) not in (int, float) or not math.isfinite(verified_at)
            or not 0 <= now - verified_at <= 120):
        raise RuntimeError('Launch evidence expired or timestamp invalid')
    if not expected_tpu or evidence.get('tpu_name') != expected_tpu:
        raise RuntimeError('TPU identity changed')
    raw = (root / 'payload-manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence.get('payload_manifest_sha256'):
        raise RuntimeError('Sealed payload manifest changed or missing from evidence')
    manifest = json.loads(raw)
    records = manifest['files']
    hashes = evidence.get('payload_hashes')
    if (not records or not isinstance(hashes, dict)
            or hashes != {name: record['sha256'] for name, record in records.items()}):
        raise RuntimeError('Launch evidence does not cover the complete sealed payload')
    for name, digest in hashes.items():
        path = root / name
        if path.resolve() != path or root not in path.parents:
            raise RuntimeError('Invalid payload path')
        raw = path.read_bytes()
        if len(raw) != records[name]['bytes'] or hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError('Payload changed: ' + name)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    validate(root, json.loads((root / 'launch-prerequisites.json').read_text()),
             os.environ['EXPECTED_TPU'], time.time())
