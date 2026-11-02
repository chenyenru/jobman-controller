import argparse
import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('archive',Path(__file__).with_name('checkpoint_archive.py'))
archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)

class Blob:
    def __init__(self,name,store): self.name=name;self.store=store;self.metadata={};self.generation=1;self.size=0
    def exists(self): return self.name in self.store
    def upload_from_filename(self,path,**kwargs):
        assert kwargs['if_generation_match']==0
        self.store[self.name]=Path(path).read_bytes();self.size=len(self.store[self.name])
    def upload_from_string(self,value,**kwargs):
        assert kwargs['if_generation_match']==0
        self.store[self.name]=value.encode();self.size=len(self.store[self.name])
    def download_as_bytes(self): return self.store[self.name]
    def download_to_filename(self,path,**kwargs): Path(path).write_bytes(self.store[self.name])

class Bucket:
    location='US-EAST5'
    location_type='region'
    def __init__(self):self.store={};self.blobs={}
    def blob(self,name,**kwargs):return self.blobs.setdefault(name,Blob(name,self.store))
    def get_blob(self,name):return self.blob(name) if name in self.store else None

class Client:
    def __init__(self):self.bucket=Bucket()
    def get_bucket(self,name):return self.bucket

def setup(tmp_path,monkeypatch):
    monkeypatch.setattr(archive,'region',lambda:'us-east5')
    monkeypatch.setattr(archive,'local_disk',lambda path:None)
    folder=tmp_path/'checkpoints';step=folder/'4';step.mkdir(parents=True)
    (step/'_CHECKPOINT_METADATA').write_text(json.dumps({'commit_timestamp_nsecs':123,'custom_metadata':{'qwen3vl_full_state_schema_version':1,'total_updates':4,'rollout_step':1}}))
    (step/'weights').write_bytes(b'complete full state')
    args=argparse.Namespace(directory=folder,step=4,bucket='regional',prefix='geo3k/run1')
    return args,Client()

def test_publish_restore_and_idempotence(tmp_path,monkeypatch):
    args,client=setup(tmp_path,monkeypatch)
    receipt=archive.publish(args,client)
    assert len(client.bucket.store)==2
    assert archive.publish(args,client)==receipt
    args.directory=tmp_path/'restored'
    assert archive.restore(args,client)==receipt
    assert (args.directory/'4'/'weights').read_bytes()==b'complete full state'
    assert not (args.directory/'restore-000004.tar').exists()

def test_wrong_region_fails_before_payload(tmp_path,monkeypatch):
    args,client=setup(tmp_path,monkeypatch);client.bucket.location='EUROPE-WEST4'
    with pytest.raises(ValueError,match='Cross-region'):archive.publish(args,client)
    assert not client.bucket.store

def test_uncommitted_checkpoint_is_not_published(tmp_path,monkeypatch):
    args,client=setup(tmp_path,monkeypatch)
    (args.directory/'4'/'_CHECKPOINT_METADATA').write_text('{}')
    with pytest.raises(ValueError,match='not committed'):archive.publish(args,client)
    assert not client.bucket.store

def test_immutable_archive_conflict_fails(tmp_path,monkeypatch):
    args,client=setup(tmp_path,monkeypatch)
    blob=client.bucket.blob('geo3k/run1/checkpoint-000004.tar')
    blob.store[blob.name]=b'conflict';blob.metadata={'sha256':'wrong'}
    with pytest.raises(ValueError,match='different bytes'):archive.publish(args,client)

def test_restore_rejects_corruption(tmp_path,monkeypatch):
    args,client=setup(tmp_path,monkeypatch);archive.publish(args,client)
    client.bucket.store['geo3k/run1/checkpoint-000004.tar']=b'corrupted'
    args.directory=tmp_path/'restored'
    with pytest.raises(ValueError,match='SHA256 mismatch'):archive.restore(args,client)


def test_same_step_different_committed_checkpoint_is_not_reused(tmp_path,monkeypatch):
    args,client=setup(tmp_path,monkeypatch);archive.publish(args,client)
    path=args.directory/'4'/'_CHECKPOINT_METADATA'
    metadata=json.loads(path.read_text());metadata['commit_timestamp_nsecs']=456
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='identity mismatch'):archive.publish(args,client)


def test_model_only_checkpoint_is_not_accepted_as_full_recovery(tmp_path,monkeypatch):
    args,client=setup(tmp_path,monkeypatch)
    path=args.directory/'4'/'_CHECKPOINT_METADATA'
    metadata=json.loads(path.read_text());metadata['custom_metadata'].pop('qwen3vl_full_state_schema_version')
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='full model/optimizer'):archive.publish(args,client)


@pytest.mark.parametrize('compute,location,location_type',[
    ('','', 'region'),('unknown','unknown','region'),
    ('us-east5',None,'region'),('us-east5','US','multi-region'),
    ('us-east5','US-EAST5',None),('us-east5','US-EAST5','dual-region'),
])
def test_unknown_or_nonregional_location_blocks_all_payload_operations(tmp_path,monkeypatch,compute,location,location_type):
    args,client=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(archive,'region',lambda:compute)
    client.bucket.location=location;client.bucket.location_type=location_type
    for action in (archive.publish,archive.restore):
        with pytest.raises(ValueError): action(args,client)
    assert not client.bucket.store


def test_cross_region_restore_is_blocked_before_receipt_or_payload_read(tmp_path,monkeypatch):
    args,client=setup(tmp_path,monkeypatch)
    client.bucket.location='EUROPE-WEST4'
    with pytest.raises(ValueError,match='Cross-region'):
        archive.restore(args,client)
    assert not client.bucket.blobs
