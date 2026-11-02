import base64
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from google.api_core.exceptions import NotFound, PreconditionFailed
import regional_checkpoint as cp

class Blob:
    def __init__(self,bucket,name,generation=None):
        self.bucket=bucket;self.name=name;self.pinned=generation
    def reload(self,**kwargs):
        if self.name not in self.bucket.objects:raise NotFound('missing')
        data,generation=self.bucket.objects[self.name]
        self.size=len(data);self.generation=generation
        self.md5_hash=base64.b64encode(hashlib.md5(data).digest()).decode()
    def upload_from_string(self,data,if_generation_match,**kwargs):
        assert if_generation_match==0
        if self.name in self.bucket.objects:raise PreconditionFailed('exists')
        if self.bucket.fail_suffix and self.name.endswith(self.bucket.fail_suffix):raise RuntimeError('interrupted upload')
        self.bucket.objects[self.name]=(data,len(self.bucket.objects)+1)
        self.bucket.writes+=1;self.reload()
    def upload_from_filename(self,path,**kwargs):self.upload_from_string(Path(path).read_bytes(),**kwargs)
    def download_as_bytes(self,**kwargs):
        self.reload();return self.bucket.objects[self.name][0]
    def download_to_filename(self,path,if_generation_match,**kwargs):
        self.reload()
        if self.pinned!=self.generation or if_generation_match!=self.generation:raise PreconditionFailed('generation')
        Path(path).write_bytes(self.download_as_bytes())

class Bucket:
    name=cp.BUCKET
    def __init__(self):self.objects={};self.writes=0;self.fail_suffix=None
    def blob(self,name,generation=None):return Blob(self,name,generation)

class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.checkpoint=self.root/'1';self.checkpoint.mkdir()
        self.bucket=Bucket()
        self.metadata={'commit_timestamp_nsecs':123,'item_handlers':{'model_params':'pytree','optimizer_state':'pytree'},
            'custom_metadata':{'checkpoint_kind':'full-model-and-optimizer','recipe_hash':'recipe',
                'data_hash':'data','optimizer_steps':1,'consumed_microbatches':4}}
        (self.checkpoint/'_CHECKPOINT_METADATA').write_bytes(cp.encode(self.metadata))
        for name in ['model_params','optimizer_state']:
            item=self.checkpoint/name;item.mkdir();(item/'_METADATA').write_text('{}')
            (item/'chunk').write_bytes((name+'checkpoint').encode())
    def publish(self):return cp.publish_to(self.checkpoint,1,'recipe','data',self.bucket)
    def test_roundtrip_idempotent_and_no_destination_overwrite(self):
        receipt=self.publish();writes=self.bucket.writes
        self.assertEqual(receipt,self.publish());self.assertEqual(writes,self.bucket.writes)
        destination=cp.restore_from(receipt,self.root/'restore','recipe','data',self.bucket)
        for path in self.checkpoint.rglob('*'):
            if path.is_file():self.assertEqual(path.read_bytes(),(destination/path.relative_to(self.checkpoint)).read_bytes())
        with self.assertRaisesRegex(ValueError,'already exists'):
            cp.restore_from(receipt,destination,'recipe','data',self.bucket)
    def test_partial_upload_has_no_commit_and_can_resume(self):
        self.bucket.fail_suffix='optimizer_state/chunk'
        with self.assertRaisesRegex(RuntimeError,'interrupted'):self.publish()
        self.assertFalse(any(n.endswith('/COMMITTED.json') for n in self.bucket.objects))
        self.bucket.fail_suffix=None;self.publish()
        self.assertEqual(sum(n.endswith('/COMMITTED.json') for n in self.bucket.objects),1)
    def test_conflicting_object_never_commits(self):
        self.publish();(self.checkpoint/'model_params/chunk').write_text('different')
        before=copy.deepcopy(self.bucket.objects)
        with self.assertRaisesRegex(ValueError,'differs'):self.publish()
        self.assertEqual(before,self.bucket.objects)
    def test_uncommitted_native_save_rejected(self):
        self.metadata['commit_timestamp_nsecs']=None
        (self.checkpoint/'_CHECKPOINT_METADATA').write_bytes(cp.encode(self.metadata))
        with self.assertRaisesRegex(ValueError,'not committed'):self.publish()
        self.assertFalse(self.bucket.objects)
    def test_model_only_and_data_mismatch_rejected(self):
        del self.metadata['item_handlers']['optimizer_state']
        (self.checkpoint/'_CHECKPOINT_METADATA').write_bytes(cp.encode(self.metadata))
        with self.assertRaisesRegex(ValueError,'model and optimizer'):self.publish()
        self.assertFalse(self.bucket.objects)
    def test_manifest_hash_and_recipe_rejected(self):
        receipt=self.publish();bad=dict(receipt,manifest_sha256='0'*64)
        with self.assertRaisesRegex(ValueError,'hash mismatch'):cp.restore_from(bad,self.root/'restore','recipe','data',self.bucket)
        with self.assertRaisesRegex(ValueError,'configuration mismatch'):cp.restore_from(receipt,self.root/'restore','other','data',self.bucket)
    def test_path_escape_rejected_even_with_pinned_manifest(self):
        receipt=self.publish();key=receipt['manifest_uri'].removeprefix('gs://'+cp.BUCKET+'/')
        payload,generation=self.bucket.objects[key];manifest=json.loads(payload)
        manifest['files'][0]['path']='../escape';payload=cp.encode(manifest)
        self.bucket.objects[key]=(payload,generation);receipt['manifest_sha256']=hashlib.sha256(payload).hexdigest()
        with self.assertRaisesRegex(ValueError,'Unsafe'):cp.restore_from(receipt,self.root/'restore','recipe','data',self.bucket)
        self.assertFalse((self.root/'escape').exists())
    def test_generation_mismatch_never_exposes_restore(self):
        receipt=self.publish();key=next(n for n in self.bucket.objects if n.endswith('/model_params/chunk'))
        payload,generation=self.bucket.objects[key];self.bucket.objects[key]=(payload,generation+100)
        with self.assertRaises(PreconditionFailed):cp.restore_from(receipt,self.root/'restore','recipe','data',self.bucket)
        self.assertFalse((self.root/'restore').exists())
        self.assertTrue((self.root/'restore.restore-incomplete').exists())
    def test_nonlocal_tree_and_symlink_rejected(self):
        with patch('regional_checkpoint.subprocess.check_output',return_value='fuse.gcsfuse\n'):
            with self.assertRaisesRegex(ValueError,'known local filesystem'):self.publish()
        (self.checkpoint/'link').symlink_to(self.root)
        with self.assertRaisesRegex(ValueError,'Symlinks'):self.publish()
    def test_region_gate_rejects_wrong_compute_and_multiregion_bucket(self):
        response=MagicMock()
        response.__enter__.return_value.read.return_value=b'projects/1/zones/europe-west4-a'
        with patch('regional_checkpoint.urllib.request.urlopen',return_value=response):
            with self.assertRaisesRegex(ValueError,'east5 compute'):cp.regional_bucket()
        response.__enter__.return_value.read.return_value=b'projects/1/zones/us-east5-b'
        bucket=MagicMock(location='US-EAST5',location_type='dual-region')
        with patch('regional_checkpoint.urllib.request.urlopen',return_value=response), patch('google.cloud.storage.Client') as client:
            client.return_value.get_bucket.return_value=bucket
            with self.assertRaisesRegex(ValueError,'single-region'):cp.regional_bucket()
    def test_restore_data_progress_must_match(self):
        self.metadata['custom_metadata']['consumed_microbatches']=0
        (self.checkpoint/'_CHECKPOINT_METADATA').write_bytes(cp.encode(self.metadata))
        with self.assertRaisesRegex(ValueError,'consumed_microbatches'):self.publish()

if __name__=='__main__':unittest.main()
