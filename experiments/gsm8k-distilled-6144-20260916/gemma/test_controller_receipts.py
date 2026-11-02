import copy
import hashlib
import json
import unittest
import test_regional_checkpoint as fixtures
import regional_checkpoint as transport
import controller_receipts as controller

class ControllerTests(unittest.TestCase):
    def setUp(self):
        fixtures.CheckpointTests.setUp(self)
        self.receipt=transport.publish_to(self.checkpoint,1,'recipe','data',self.bucket)
        self.receipt.update(run_id='run',worker=0,tpu_name='rebecca-test',recorded_at=100)
        self.capture={'receipt':self.receipt,'status':{'run_id':'run','worker':0,'tpu_name':'rebecca-test','state':'FAILED'}}
        self.identity={'tpu_name':'rebecca-test','zone':'us-east5-b','accelerator':'v6e-8','generation':1}
        self.index=self.root/'controller-index.json'
    def ingest(self,capture=None):
        return controller.ingest(capture or self.capture,expected_run_id='run',expected_identity=self.identity,
            recipe_hash='recipe',data_hash='data',index_path=self.index,bucket=self.bucket)
    def test_valid_checkpoint_survives_worker_failure_and_duplicate_does_not_renew(self):
        first=self.ingest();self.assertFalse(first['native_restore_verified'])
        self.capture['receipt']['recorded_at']=999
        self.assertEqual(first,self.ingest());self.assertEqual(first['worker_receipt_recorded_at'],100)
    def test_wrong_worker_or_topology_rejected(self):
        capture=copy.deepcopy(self.capture);capture['status']['tpu_name']='rebecca-other'
        with self.assertRaisesRegex(ValueError,'exact run/TPU'):self.ingest(capture)
        self.identity['accelerator']='v5p-16'
        with self.assertRaisesRegex(ValueError,'topology'):self.ingest()
        self.assertFalse(self.index.exists())
    def test_corrupt_commit_never_creates_controller_index(self):
        self.receipt['manifest_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'commit hash'):self.ingest()
        self.assertFalse(self.index.exists())
    def test_model_only_manifest_rejected_even_with_matching_digest(self):
        key=self.receipt['manifest_uri'].removeprefix('gs://'+transport.BUCKET+'/')
        raw,generation=self.bucket.objects[key];manifest=json.loads(raw)
        manifest['files']=[e for e in manifest['files'] if not e['path'].startswith('optimizer_state/')]
        raw=transport.encode(manifest);self.bucket.objects[key]=(raw,generation)
        self.receipt['manifest_sha256']=hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError,'full-state'):self.ingest()
    def test_lower_step_cannot_replace_controller_progress(self):
        previous=self.ingest();previous['optimizer_step']=2;self.index.write_text(json.dumps(previous))
        with self.assertRaisesRegex(ValueError,'regress'):self.ingest()
        self.assertEqual(json.loads(self.index.read_text())['optimizer_step'],2)

if __name__=='__main__':unittest.main()
