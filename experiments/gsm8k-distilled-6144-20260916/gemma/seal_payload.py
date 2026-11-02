"""Seal the exact local SFT smoke payload; no network, credentials, or launch."""
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
FILES = (
    'recipe.json', 'chat_template.jinja', 'run_train.py', 'smoke_v6e8.sh',
    'check_prerequisites.py', 'launch_once.py', 'device_guard.py', 'tracked_entry.py', 'resume_guard.py',
    'checkpoint_lifecycle.py', 'regional_checkpoint.py', 'native_restore.py', 'multisteps_accumulator.py',
    'data/manifest.json', 'data/train.jsonl', 'data/tokenizer/chat_template.jinja',
    'data/tokenizer/tokenizer.json', 'data/tokenizer/tokenizer_config.json',
)


def main():
    recipe = json.loads((ROOT / 'recipe.json').read_text())
    data = json.loads((ROOT / 'data/manifest.json').read_text())
    records = {}
    for name in FILES:
        path = ROOT / name
        if path.resolve() != path or not path.is_file():
            raise ValueError('Missing regular non-symlink payload: ' + name)
        raw = path.read_bytes()
        records[name] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    if records['data/train.jsonl']['sha256'] != data['train_jsonl_sha256']:
        raise ValueError('Prepared dataset hash changed')
    manifest = {'schema_version': 1, 'files': records, 'recipe_sha256': records['recipe.json']['sha256'],
                'maxtext_revision': recipe['maxtext_revision'], 'model_revision': recipe['model_revision'],
                'stage': 'local-payload-only', 'runtime_included': False,
                'credentials_included': False, 'launch_prerequisites_included': False,
                'tpu_smoke_passed': False}
    raw_manifest = (json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode()
    digest = hashlib.sha256(raw_manifest).hexdigest()
    output = ROOT / 'staging'
    output.mkdir(exist_ok=True)
    target = output / ('payload-' + digest + '.tar')
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with tarfile.open(temp_path, 'w') as archive:
            for name in (*FILES, 'payload-manifest.json'):
                raw = raw_manifest if name == 'payload-manifest.json' else (ROOT / name).read_bytes()
                if name in records and hashlib.sha256(raw).hexdigest() != records[name]['sha256']:
                    raise ValueError('Payload changed while sealing: ' + name)
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = len(raw), 0o600, 0
                archive.addfile(info, io.BytesIO(raw))
        with tarfile.open(temp_path) as archive:
            if archive.getnames() != [*FILES, 'payload-manifest.json']:
                raise ValueError('Archive member mismatch')
            for name, record in records.items():
                if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != record['sha256']:
                    raise ValueError('Archive verification failed: ' + name)
        if target.exists():
            if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(temp_path.read_bytes()).digest():
                raise ValueError('Conflicting immutable payload')
        else:
            os.link(temp_path, target)
    finally:
        temp_path.unlink(missing_ok=True)
    receipt = {'payload': str(target), 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
               'manifest_sha256': digest, 'file_count': len(FILES), 'bytes': target.stat().st_size,
               'verified': True, 'runtime_included': False, 'remote_staging_complete': False}
    pointer = output / 'latest.tmp'
    pointer.write_text(json.dumps(receipt, indent=2) + '\n')
    pointer.replace(output / 'latest.json')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
