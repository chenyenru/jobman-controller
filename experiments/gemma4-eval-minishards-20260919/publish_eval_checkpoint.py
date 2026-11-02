"""Publish one immutable params-only MaxText checkpoint from GCS to a public HF repo.

Runs on the source-region CPU publisher VM (never on a TPU), bounded staging disk, resumable.
Layout matches restore_hf.py: checkpoints/<step>/model_params/<file> + publication-manifest.json,
tag checkpoint-<step>. Driven by publication.json next to this script:
  {"repo","step","bucket","region","prefix" (GCS dir, trailing slash),"readme","manifest_extra"}
Writes status.json while running and receipt.json on success.
"""
import os, json, time, hashlib, pickle, concurrent.futures, urllib.request
from pathlib import Path, PurePosixPath
from google.cloud import storage
from huggingface_hub import HfApi, CommitOperationAdd

R = Path(__file__).parent
Q = json.loads((R / 'publication.json').read_text())
REPO, STEP, BUCKET, REGION, PREFIX = Q['repo'], int(Q['step']), Q['bucket'], Q['region'], Q['prefix'].rstrip('/') + '/'
HF_PREFIX = f'checkpoints/{STEP}/model_params/'


def atomic(p, v):
  t = p.with_suffix('.tmp'); t.write_text(json.dumps(v, indent=2)); t.replace(p)


def status(**v):
  v.update(updated_at=time.time(), repo=REPO, step=STEP); atomic(R / 'status.json', v); print(json.dumps(v), flush=True)


def main():
  zone = urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                                       headers={'Metadata-Flavor': 'Google'})).read().decode().split('/')[-1]
  assert zone.rsplit('-', 1)[0] == REGION, (zone, REGION)
  bucket = storage.Client().bucket(BUCKET); bucket.reload(timeout=30); assert bucket.location.upper() == REGION.upper()
  assert (R / '.hf-token').exists(), 'HF token missing'
  api = HfApi(token=(R / '.hf-token').read_text().strip()); assert api.whoami()['name'] == 'dureduck'
  api.create_repo(REPO, repo_type='model', private=False, exist_ok=True); assert not api.model_info(REPO).private
  receipt = R / 'receipt.json'
  if receipt.exists():
    status(phase='COMPLETE', **json.loads(receipt.read_text())); return
  inventory = R / 'inventory.json'
  if not inventory.exists():
    rows = [dict(name=b.name, size=b.size, generation=b.generation, crc32c=b.crc32c)
            for b in bucket.list_blobs(prefix=PREFIX) if not b.name.endswith('/')]
    assert rows and any(x['name'].endswith('_METADATA') for x in rows), 'no checkpoint at prefix'
    atomic(inventory, rows)
  rows = json.loads(inventory.read_text()); assert all(x['name'].startswith(PREFIX) and int(x['generation']) > 0 for x in rows)
  metadata = json.loads(bucket.blob(PREFIX + '_METADATA').download_as_bytes())
  state = R / 'operations.pickle'
  if state.exists():
    with state.open('rb') as f: ops, entries = pickle.load(f)
  else:
    ops, entries = [], []
  completed = {x['gcs_name'] for x in entries}; pending = [x for x in rows if x['name'] not in completed]
  stage = R / 'staging'; stage.mkdir(exist_ok=True)

  def download(x):
    rel = x['name'][len(PREFIX):]; assert '..' not in PurePosixPath(rel).parts
    p = stage / rel; p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.stat().st_size != x['size']:
      tmp = p.with_suffix(p.suffix + '.part'); blob = bucket.blob(x['name'], generation=int(x['generation']))
      blob.download_to_filename(str(tmp), if_generation_match=int(x['generation']), checksum='crc32c', timeout=300); tmp.replace(p)
    op = CommitOperationAdd(HF_PREFIX + rel, p.read_bytes() if p.stat().st_size < 1024 ** 2 else p)
    entry = dict(path=op.path_in_repo, gcs_name=x['name'], generation=x['generation'], bytes=x['size'], crc32c=x['crc32c'],
                 sha256=op.upload_info.sha256.hex())
    return p, op, entry

  for start in range(0, len(pending), 8):
    status(phase='STAGING_AND_UPLOADING', objects=len(entries), total_objects=len(rows),
           bytes=sum(x['bytes'] for x in entries), total_bytes=sum(x['size'] for x in rows))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: batch = list(pool.map(download, pending[start:start + 8]))
    api.preupload_lfs_files(REPO, additions=[x[1] for x in batch], num_threads=4, free_memory=True)
    for p, op, entry in batch:
      if op._upload_mode == 'regular' and not isinstance(op.path_or_fileobj, bytes): op.path_or_fileobj = p.read_bytes()
    ops.extend(x[1] for x in batch); entries.extend(x[2] for x in batch)
    tmp = state.with_suffix('.tmp')
    with tmp.open('wb') as f: pickle.dump((ops, entries), f)
    tmp.replace(state)
    for p, op, entry in batch:
      assert op._upload_mode == 'regular' or op._is_uploaded; p.unlink()
  manifest = dict(schema=1, experiment=REPO.split('/')[1], step=STEP, source_bucket=BUCKET, source_region=REGION,
                  source=dict(prefix=PREFIX, metadata=metadata), format='MaxText params-only Orbax checkpoint (ocdbt), not Transformers safetensors',
                  restore_verified=False, files=entries, **Q.get('manifest_extra', {}))
  extras = [CommitOperationAdd(f'checkpoints/{STEP}/publication-manifest.json', json.dumps(manifest, indent=2).encode()),
            CommitOperationAdd('README.md', Q['readme'].encode())]
  status(phase='COMMITTING', objects=len(entries), bytes=sum(x['bytes'] for x in entries))
  parent = api.model_info(REPO).sha
  commit = api.create_commit(REPO, operations=ops + extras, commit_message=f'Publish params checkpoint {STEP}', parent_commit=parent)
  revision = commit.oid
  for start in range(0, len(entries), 50):
    part = entries[start:start + 50]; info = {x.path: x for x in api.get_paths_info(REPO, [x['path'] for x in part], revision=revision)}
    for x in part:
      remote = info[x['path']]; assert remote.size == x['bytes'], x['path']
      if remote.lfs: assert remote.lfs.sha256 == x['sha256'], x['path']
      else:
        op = next(v for v in ops if v.path_in_repo == x['path']); data = op.path_or_fileobj; assert isinstance(data, bytes)
        assert hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() == remote.blob_id, x['path']
  api.create_tag(REPO, tag=f'checkpoint-{STEP}', revision=revision, exist_ok=True)
  result = dict(repo=REPO, step=STEP, revision=revision, tag=f'checkpoint-{STEP}', files=len(entries),
                bytes=sum(x['bytes'] for x in entries), integrity_verified=True, restore_verified=False,
                url=f'https://huggingface.co/{REPO}/tree/checkpoint-{STEP}/checkpoints/{STEP}', finished_at=time.time())
  atomic(receipt, result); status(phase='COMPLETE', **result); (R / '.hf-token').unlink(missing_ok=True)


if __name__ == '__main__':
  try:
    main()
  except Exception as e:
    status(phase='FAILED', error_type=type(e).__name__, error=str(e)[:1200]); raise
