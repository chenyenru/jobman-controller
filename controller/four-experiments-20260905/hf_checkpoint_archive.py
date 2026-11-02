"""Private, immutable full-state checkpoint transport through Hugging Face.

GCS input is read only on verified source-region compute, in bounded memory.
Restores and subsequent checkpoints use HF directly, never foreign GCS.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

import checkpoint_archive as local

REPO = 'dureduck/qwen3vl-2b-geo3k-full-state-20260905'
PREFIX = 'qwen3vl-geo3k/20260905-east5-v6e32-r2/production'


def validate(receipt):
    if not isinstance(receipt, dict):
        raise ValueError('Missing checkpoint receipt')
    step = receipt.get('step')
    if (type(step) is not int or step not in range(20, 249, 4)
            or type(receipt.get('rollout_step')) is not int or receipt['rollout_step'] < 1
            or type(receipt.get('bytes')) is not int or receipt['bytes'] <= 0
            or not re.fullmatch('[0-9a-f]{64}', str(receipt.get('sha256', '')))):
        raise ValueError('Invalid full production checkpoint identity')
    return receipt


def hf_valid(receipt):
    try:
        validate(receipt)
        return (receipt.get('transport') == 'huggingface'
            and receipt.get('repo_id') == REPO
            and re.fullmatch('[0-9a-f]{40}', str(receipt.get('revision', ''))) is not None
            and receipt.get('filename') == f"production/checkpoint-{receipt['step']:06d}-{receipt['sha256']}.tar")
    except (ValueError, TypeError):
        return False


def api():
    from huggingface_hub import HfApi, get_token
    token_path = os.environ.get('GEO3K_HF_TOKEN_FILE')
    token = Path(token_path).read_text().strip() if token_path else get_token()
    if not token:
        raise ValueError('Private HF checkpoint authentication unavailable')
    return HfApi(token=token)


def publish_stream(stream, receipt, client):
    from huggingface_hub import CommitOperationAdd
    validate(receipt)
    client.create_repo(REPO, repo_type='model', private=True, exist_ok=True)
    if not client.repo_info(REPO).private:
        raise ValueError('Optimizer repository must remain private')
    filename = f"production/checkpoint-{receipt['step']:06d}-{receipt['sha256']}.tar"
    # CommitOperationAdd hashes the entire seekable stream with bounded reads.
    # GCS generation is pinned, so hashing and upload cannot see different data.
    operation = CommitOperationAdd(filename, stream)
    if operation.upload_info.sha256.hex() != receipt['sha256'] or operation.upload_info.size != receipt['bytes']:
        raise ValueError('Checkpoint stream checksum/size mismatch')
    info = client.repo_info(REPO)
    existing = client.get_paths_info(REPO, [filename], revision=info.sha)
    if existing:
        item = existing[0]
        if item.size != receipt['bytes'] or not item.lfs or item.lfs.sha256 != receipt['sha256']:
            raise ValueError('Immutable HF checkpoint path occupied by different content')
        revision = info.sha
    else:
        result = client.create_commit(REPO, operations=[operation,
            CommitOperationAdd(filename+'.json', json.dumps(receipt, sort_keys=True).encode())],
            commit_message=f"Durable full optimizer checkpoint {receipt['step']}", parent_commit=info.sha)
        revision = result.oid
    remote = client.get_paths_info(REPO, [filename], revision=revision)[0]
    if remote.size != receipt['bytes'] or not remote.lfs or remote.lfs.sha256 != receipt['sha256']:
        raise ValueError('HF committed payload verification failed')
    return dict(receipt, transport='huggingface', repo_id=REPO, filename=filename, revision=revision)


def upload_gcs(receipt, storage_client, hf_client):
    validate(receipt)
    if (receipt.get('bucket') != 'rebecca_east5' or receipt.get('region') != 'us-east5'
            or receipt.get('object') != f"{PREFIX}/checkpoint-{receipt['step']:06d}.tar"
            or not str(receipt.get('generation', '')).isdigit()):
        raise ValueError('Unrecognized source production receipt')
    bucket, here = local.checked_bucket(storage_client, receipt['bucket'])
    if here != receipt['region']:
        raise ValueError('Source payload must stay source-regional until HF upload')
    actual = json.loads(bucket.blob(receipt['object']+'.json').download_as_bytes())
    if actual != receipt:
        raise ValueError('Source receipt identity changed')
    blob = bucket.blob(receipt['object'], generation=int(receipt['generation']))
    blob.reload()
    if blob.size != receipt['bytes'] or (blob.metadata or {}).get('sha256') != receipt['sha256']:
        raise ValueError('Source generation metadata mismatch')
    with blob.open('rb', chunk_size=64*1024**2) as stream:
        return publish_stream(stream, receipt, hf_client)


def publish(args, client):
    checkpoint = args.directory.resolve()/str(args.step)
    local.local_disk(checkpoint)
    metadata = json.loads((checkpoint/'_CHECKPOINT_METADATA').read_text())
    custom = metadata.get('custom_metadata', {})
    if (not metadata.get('commit_timestamp_nsecs')
            or custom.get('qwen3vl_full_state_schema_version') != 1
            or custom.get('total_updates') != args.step):
        raise ValueError('Checkpoint is not committed complete optimizer state')
    archive = args.directory.resolve()/f'publish-hf-{args.step:06d}.tar'
    with tarfile.open(archive, 'w') as tar:
        for item in sorted(checkpoint.rglob('*')):
            if item.is_symlink():
                raise ValueError('Checkpoint symlinks are prohibited')
            tar.add(item, arcname=str(Path(str(args.step))/item.relative_to(checkpoint)), recursive=False)
    receipt = dict(schema=1, region=local.region(), step=args.step, rollout_step=custom.get('rollout_step'),
        sha256=local.digest(archive), bytes=archive.stat().st_size,
        checkpoint_commit_timestamp_nsecs=metadata['commit_timestamp_nsecs'])
    with archive.open('rb') as stream:
        result = publish_stream(stream, receipt, client)
    archive.unlink()  # Only this generated archive; durable HF and local Orbax remain.
    return result


def restore(directory, receipt, client):
    if not hf_valid(receipt):
        raise ValueError('Invalid pinned HF restore receipt')
    if not client.repo_info(REPO, revision=receipt['revision']).private:
        raise ValueError('Optimizer repository unexpectedly public')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    local.local_disk(directory)
    destination = directory/str(receipt['step'])
    if destination.exists():
        marker = destination/'.jobman-hf-receipt.json'
        if not marker.is_file() or json.loads(marker.read_text()) != receipt:
            raise ValueError('Refusing to overwrite existing unverified checkpoint')
        check_restored(destination, receipt)
        return receipt
    if shutil.disk_usage(directory).free < 2*receipt['bytes']+1024**3:
        raise ValueError('Insufficient checkpoint staging disk')
    from huggingface_hub import hf_hub_download
    archive = Path(hf_hub_download(REPO, receipt['filename'], revision=receipt['revision'],
        token=client.token, local_dir=directory/'hf-download'))
    if archive.stat().st_size != receipt['bytes'] or local.digest(archive) != receipt['sha256']:
        raise ValueError('Downloaded HF checkpoint SHA256/size mismatch')
    with tarfile.open(archive, 'r') as tar:
        members = tar.getmembers()
        for member in members:
            path = Path(member.name)
            if (not path.parts or path.is_absolute() or '..' in path.parts
                    or path.parts[0] != str(receipt['step']) or not (member.isfile() or member.isdir())):
                raise ValueError('Unsafe checkpoint archive member')
        staging = Path(tempfile.mkdtemp(prefix='.hf-restore-', dir=directory))
        tar.extractall(staging, members=members, filter='data')
    restored = staging/str(receipt['step'])
    check_restored(restored, receipt)
    (restored/'.jobman-hf-receipt.json').write_text(json.dumps(receipt,sort_keys=True))
    restored.rename(destination)
    staging.rmdir()
    archive.unlink()
    return receipt


def check_restored(destination, receipt):
    state = json.loads((destination/'_CHECKPOINT_METADATA').read_text())
    custom = state.get('custom_metadata', {})
    if (state.get('commit_timestamp_nsecs') != receipt['checkpoint_commit_timestamp_nsecs']
            or custom.get('qwen3vl_full_state_schema_version') != 1
            or custom.get('total_updates') != receipt['step']
            or custom.get('rollout_step') != receipt['rollout_step']):
        raise ValueError('Restored full-state metadata mismatch')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['upload-gcs', 'publish'])
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--step', type=int)
    args = parser.parse_args()
    if args.action == 'upload-gcs':
        from google.cloud import storage
        result = upload_gcs(json.loads(args.receipt.read_text()), storage.Client(project='vision-mix'), api())
    else:
        result = publish(args, api())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, sort_keys=True))
        temporary.replace(args.output)
    print('DURABLE_CHECKPOINT='+json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
