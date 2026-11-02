"""Runs on the source-region CPU relay: publish one DeepScaleR checkpoint's policy
weights (not optimizer state) to public HF for evaluation in another region.

Reads only the bucket in this VM's own region (verified before any payload read):
one exact read of COMMITTED.json and one listing of that step's weights/ folder
(Orbax file names are not predictable). Every object is fetched at its listed
generation with crc32c verification. Prints EVAL_WEIGHTS=<receipt json>.
"""
import hashlib, json, os, shutil, sys, tarfile, urllib.request
from pathlib import Path


def region():
    q = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone', headers={'Metadata-Flavor': 'Google'})
    return urllib.request.urlopen(q, timeout=10).read().decode().split('/')[-1].rsplit('-', 1)[0]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def main(spec):
    from google.cloud import storage
    from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_url
    step, repo = spec['step'], spec['repo']
    name = f'eval-weights/step-{step:06d}/weights.tar'
    api = HfApi(); assert api.whoami()['name'] == repo.split('/')[0]
    if spec.get('dry_run'): info = None; have = {}
    else:
     api.create_repo(repo, repo_type='model', private=False, exist_ok=True)
     info = api.repo_info(repo); assert not info.private
     have = {f.path: f for f in api.get_paths_info(repo, [name, name + '.json'], revision=info.sha)}
    if len(have) == 2:
        rec = json.loads(Path(api.hf_hub_download(repo, name + '.json', revision=info.sha)).read_text())
        assert rec['source'] == spec['source'] and have[name].lfs.sha256 == rec['sha256']
        print('EVAL_WEIGHTS=' + json.dumps(dict(rec, revision=info.sha, url=hf_hub_url(repo, name, revision=info.sha)))); return
    assert not Path('/dev/vfio/0').exists(), 'relay must be non-TPU compute'
    bucket = storage.Client(project='vision-mix').get_bucket(spec['bucket'])
    assert bucket.location.lower() == region() == spec['region'], 'Cross-region bucket read refused'
    committed = json.loads(bucket.blob(spec['committed_object']).download_as_bytes())
    assert committed['step'] == step and committed['weights'] == 'gs://%s/%s' % (spec['bucket'], spec['weights_prefix'])
    root = Path('/mnt/checkpoint-relay/eval-weights') / str(step); shutil.rmtree(root, ignore_errors=True)
    files = [o for o in bucket.list_blobs(prefix=spec['weights_prefix'] + '/') if not o.name.endswith('/')]
    assert any(o.name.endswith('/_METADATA') for o in files), 'weights/_METADATA missing'
    for o in files:
        rel = o.name[len(spec['weights_prefix']) + 1:]; assert '..' not in Path(rel).parts
        target = root / str(step) / 'weights' / rel; target.parent.mkdir(parents=True, exist_ok=True)
        bucket.blob(o.name, generation=o.generation).download_to_filename(str(target), if_generation_match=o.generation, checksum='crc32c', timeout=1800)
        assert target.stat().st_size == o.size
    archive = root / 'weights.tar'
    with tarfile.open(archive, 'w') as t: t.add(root / str(step), arcname=str(step))
    rec = dict(schema=1, step=step, source=spec['source'], sha256=sha(archive), bytes=archive.stat().st_size, files=len(files),
               contents='policy weights only (bf16 MaxText Orbax), no optimizer state')
    if spec.get('dry_run'):
        shutil.rmtree(root); print('EVAL_WEIGHTS=' + json.dumps(dict(rec, dry_run=True))); return
    api.create_commit(repo, operations=[CommitOperationAdd(name, str(archive)), CommitOperationAdd(name + '.json', json.dumps(rec).encode())],
                      parent_commit=info.sha, commit_message=f'Eval weights at optimizer step {step}')
    info = api.repo_info(repo); f = {x.path: x for x in api.get_paths_info(repo, [name], revision=info.sha)}[name]
    assert f.lfs.sha256 == rec['sha256'] and f.size == rec['bytes']
    shutil.rmtree(root)
    print('EVAL_WEIGHTS=' + json.dumps(dict(rec, revision=info.sha, url=hf_hub_url(repo, name, revision=info.sha))))


if __name__ == '__main__':
    main(json.load(sys.stdin)['spec'])
