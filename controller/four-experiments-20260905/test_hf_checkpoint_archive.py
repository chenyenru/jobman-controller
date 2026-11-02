"""Transport safety and complete-state restore acceptance, without network."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest
sys.path.insert(0,str(Path(__file__).parent))
import hf_checkpoint_archive as archive


def source_receipt(data=b'checkpoint'):
    return dict(step=20,rollout_step=5,schema=1,region='us-east5',bucket='rebecca_east5',
        object=archive.PREFIX+'/checkpoint-000020.tar',generation='123',bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),checkpoint_commit_timestamp_nsecs=123)


class Hub:
    token='test-not-a-credential'
    def __init__(self): self.files={};self.commits=[];self.private=True
    def create_repo(self,*a,**kw): assert kw['private']
    def repo_info(self,*a,**kw): return SimpleNamespace(private=self.private,sha='b'*40)
    def get_paths_info(self,repo,paths,**kwargs):
        return [SimpleNamespace(size=len(self.files[p]),lfs=SimpleNamespace(sha256=hashlib.sha256(self.files[p]).hexdigest())) for p in paths if p in self.files]
    def create_commit(self,repo,operations,**kwargs):
        for op in operations:
            with op.as_file() as stream:self.files[op.path_in_repo]=stream.read()
        self.commits.append(kwargs)
        return SimpleNamespace(oid='b'*40)


def test_hf_upload_checks_source_digest_and_keeps_private_immutable():
    hub=Hub();data=b'checkpoint';receipt=source_receipt(data)
    result=archive.publish_stream(io.BytesIO(data),receipt,hub)
    assert archive.hf_valid(result) and len(hub.commits)==1
    assert archive.publish_stream(io.BytesIO(data),receipt,hub)==result
    assert len(hub.commits)==1
    with pytest.raises(ValueError,match='checksum'):
        archive.publish_stream(io.BytesIO(b'corruption'),receipt,hub)
    hub.private=False
    with pytest.raises(ValueError,match='private'):
        archive.publish_stream(io.BytesIO(data),receipt,hub)


@pytest.mark.parametrize('compute,location,kind',[
    ('asia-northeast1','US-EAST5','region'),('unknown','US-EAST5','region'),
    ('us-east5','US','multi-region'),('us-east5',None,'region')])
def test_gcs_to_hf_region_failure_precedes_every_payload_read(monkeypatch,compute,location,kind):
    reads=[]
    bucket=SimpleNamespace(location=location,location_type=kind,blob=lambda *a,**k:reads.append(a))
    client=SimpleNamespace(get_bucket=lambda name:bucket)
    monkeypatch.setattr(archive.local,'region',lambda:compute)
    with pytest.raises(ValueError):archive.upload_gcs(source_receipt(),client,Hub())
    assert not reads


def fixture_tar(tmp_path,monkeypatch,member='20/weights',schema=1):
    data=tmp_path/'archive.tar'
    metadata=dict(commit_timestamp_nsecs=123,custom_metadata=dict(qwen3vl_full_state_schema_version=schema,total_updates=20,rollout_step=5))
    with tarfile.open(data,'w') as tar:
        for name,payload in [('20/_CHECKPOINT_METADATA',json.dumps(metadata).encode()),(member,b'full optimizer bytes')]:
            entry=tarfile.TarInfo(name);entry.size=len(payload);tar.addfile(entry,io.BytesIO(payload))
    receipt=source_receipt(data.read_bytes())
    receipt.update(transport='huggingface',repo_id=archive.REPO,revision='b'*40,
        filename=f"production/checkpoint-000020-{receipt['sha256']}.tar")
    monkeypatch.setattr(archive.local,'local_disk',lambda path:None)
    monkeypatch.setattr(archive.shutil,'disk_usage',lambda path:SimpleNamespace(free=10**12))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',lambda *a,**k:str(data))
    return data,receipt


def test_restore_commits_only_verified_full_state_and_is_idempotent(tmp_path,monkeypatch):
    _,receipt=fixture_tar(tmp_path,monkeypatch)
    destination=tmp_path/'restored'
    assert archive.restore(destination,receipt,Hub())==receipt
    assert (destination/'20/weights').read_bytes()==b'full optimizer bytes'
    assert archive.restore(destination,receipt,Hub())==receipt
    changed=dict(receipt,sha256='f'*64,filename='production/checkpoint-000020-'+'f'*64+'.tar')
    with pytest.raises(ValueError,match='overwrite'):archive.restore(destination,changed,Hub())


def test_step24_publish_restore_preserves_optimizer_and_rollout_progress(tmp_path, monkeypatch):
    """Round-trip the first added durable rollout through an in-memory HF fake."""
    source = tmp_path / 'source'
    checkpoint = source / '24'
    metadata = dict(commit_timestamp_nsecs=456,
        custom_metadata=dict(qwen3vl_full_state_schema_version=1,
            total_updates=24, optimizer_step=24, rollout_step=6))
    payloads = {
        '_CHECKPOINT_METADATA': json.dumps(metadata).encode(),
        'default/model/parameters': b'updated model parameters at step 24',
        'default/optimizer/adam_m': b'first moment after update 24',
        'default/optimizer/adam_v': b'second moment after update 24',
        'default/optimizer/step': b'24',
        'default/total_updates': b'24',
        'default/rollout_step': b'6',
    }
    for name, payload in payloads.items():
        path = checkpoint / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    monkeypatch.setattr(archive.local, 'local_disk', lambda path: None)
    monkeypatch.setattr(archive.local, 'region', lambda: 'europe-west4')
    monkeypatch.setattr(archive.shutil, 'disk_usage', lambda path: SimpleNamespace(free=10**12))
    hub = Hub()
    receipt = archive.publish(SimpleNamespace(directory=source, step=24), hub)
    assert archive.hf_valid(receipt)
    assert (receipt['step'], receipt['rollout_step'], receipt['region']) == (24, 6, 'europe-west4')
    assert len(hub.commits) == 1
    assert not (source / 'publish-hf-000024.tar').exists()
    committed_sidecar = json.loads(hub.files[receipt['filename'] + '.json'])
    assert committed_sidecar['step'] == 24 and committed_sidecar['rollout_step'] == 6

    def download(repo, filename, *, revision, token, local_dir):
        assert (repo, filename, revision, token) == (
            archive.REPO, receipt['filename'], receipt['revision'], hub.token)
        local_dir.mkdir(parents=True)
        path = local_dir / 'download.tar'
        path.write_bytes(hub.files[filename])
        return str(path)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', download)
    destination = tmp_path / 'recovery'
    assert archive.restore(destination, receipt, hub) == receipt
    for name, payload in payloads.items():
        assert (destination / '24' / name).read_bytes() == payload
    assert not (destination / '20').exists()
    assert archive.restore(destination, receipt, hub) == receipt


@pytest.mark.parametrize('case',['digest','traversal','model-only'])
def test_restore_failure_never_publishes_destination(tmp_path,monkeypatch,case):
    data,receipt=fixture_tar(tmp_path,monkeypatch,member='../escape' if case=='traversal' else '20/weights',schema=0 if case=='model-only' else 1)
    if case=='digest':data.write_bytes(b'corrupt')
    destination=tmp_path/'restored'
    with pytest.raises(ValueError):archive.restore(destination,receipt,Hub())
    assert not (destination/'20').exists()
    assert not (tmp_path/'escape').exists()


@pytest.mark.parametrize('step', [20, 24, 40, 244, 248])
def test_full_rollout_checkpoint_schedule(step):
    receipt = dict(source_receipt(), step=step, rollout_step=step//4)
    assert archive.validate(receipt) == receipt
    receipt.update(transport='huggingface', repo_id=archive.REPO, revision='b'*40,
        filename=f"production/checkpoint-{step:06d}-{receipt['sha256']}.tar")
    assert archive.hf_valid(receipt)


@pytest.mark.parametrize('step', [1, 4, 16, 22, 249, 252, True])
def test_reject_checkpoint_outside_completed_production_rollouts(step):
    with pytest.raises(ValueError, match='production checkpoint'):
        archive.validate(dict(source_receipt(), step=step))
