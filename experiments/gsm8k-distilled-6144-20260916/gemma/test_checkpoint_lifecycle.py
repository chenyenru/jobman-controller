import ast
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import checkpoint_lifecycle as life
import regional_checkpoint as transport
import tracked_entry

class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.local=self.root/'local';self.local.mkdir()
        self.checkpoint=self.local/'attempt/checkpoints';self.checkpoint.mkdir(parents=True)
        p=patch.object(life,'LOCAL_ROOT',self.local);p.start();self.addCleanup(p.stop)
    def receipt(self,step=1):
        return dict(optimizer_step=step,recipe_hash='recipe',data_hash='data',manifest_sha256='a'*64,
            manifest_uri=f'gs://{transport.BUCKET}/{transport.PREFIX}/step-{step:06d}/COMMITTED.json')
    def publish(self,publisher):
        return life.publish_closed_checkpoint(self.checkpoint,1,'recipe','data',root=self.root,run_id='run',publisher=publisher)
    def test_commit_index_only_after_publication(self):
        def fail(*args):raise RuntimeError('network failure')
        with self.assertRaisesRegex(RuntimeError,'network'):self.publish(fail)
        self.assertFalse((self.root/'checkpoint-index.json').exists())
        self.publish(lambda *a:self.receipt())
        index=json.loads((self.root/'checkpoint-index.json').read_text())
        self.assertEqual(index['run_id'],'run');self.assertEqual(index['optimizer_step'],1)
        self.assertEqual(json.loads((self.root/'checkpoint-status.json').read_text())['phase'],'CHECKPOINT_COMMITTED')
    def test_invalid_receipt_does_not_commit(self):
        with self.assertRaisesRegex(ValueError,'invalid durable receipt'):
            self.publish(lambda *a:dict(self.receipt(),data_hash='other'))
        self.assertFalse((self.root/'checkpoint-index.json').exists())
    def test_index_cannot_regress_or_change_commit(self):
        life.atomic(self.root/'checkpoint-index.json',self.receipt(2))
        with self.assertRaisesRegex(ValueError,'regress'):self.publish(lambda *a:self.receipt())
        life.atomic(self.root/'checkpoint-index.json',dict(self.receipt(),manifest_sha256='b'*64))
        with self.assertRaisesRegex(ValueError,'differs'):self.publish(lambda *a:self.receipt())
    def test_restore_requires_matching_receipt_and_step(self):
        path=self.root/'receipt.json';life.atomic(path,self.receipt())
        calls=[]
        life.restore_for_smoke(self.checkpoint,path,1,'recipe','data',root=self.root,run_id='run',restorer=lambda *a:calls.append(a))
        self.assertEqual(calls[0][1],self.checkpoint/'1')
        with self.assertRaisesRegex(ValueError,'step-one'):
            life.restore_for_smoke(self.checkpoint,path,0,'recipe','data',root=self.root,run_id='run')
        with self.assertRaisesRegex(ValueError,'does not match'):
            life.restore_for_smoke(self.checkpoint,path,1,'recipe','other',root=self.root,run_id='run')
    def test_single_worker_identity_and_local_path(self):
        with self.assertRaisesRegex(ValueError,'single-worker'):
            life.publish_closed_checkpoint(self.checkpoint,1,'recipe','data',root=self.root,run_id='run',worker=1)
        with self.assertRaisesRegex(ValueError,'outside'):
            life.local_parent(self.root/'outside')
        (self.local/'alias').symlink_to(self.local/'attempt')
        with self.assertRaisesRegex(ValueError,'symlink'):
            life.local_parent(self.local/'alias/checkpoints')
    def test_checkpoint_phase_and_progress_timestamp(self):
        state={'phase':'training','optimizer_step':None,'wandb':{}}
        with patch('tracked_entry.time.time',return_value=100):tracked_entry.parse_progress('optimizer_step=1',state,233)
        with patch('tracked_entry.time.time',return_value=200):tracked_entry.parse_progress('optimizer_step=1',state,233)
        self.assertEqual(state['optimizer_step_observed_at'],100)
        tracked_entry.parse_progress('COT_PHASE=CHECKPOINT_PUBLISHING checkpoint_step=1',state,233)
        self.assertEqual(state['phase'],'checkpoint-publishing')
        self.assertEqual(state['optimizer_step_observed_at'],100)
    def test_training_hook_closes_checkpoint_before_publication(self):
        source=Path(__file__).with_name('run_train.py').read_text()
        function=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='checked_train')
        events=[]
        manager=SimpleNamespace(save=lambda *a,**k:events.append('save'),close=lambda:events.append('close'))
        trainer=SimpleNamespace(train_steps=1,checkpoint_manager=manager,model=None,optimizer=None,custom_checkpoint_metadata=lambda:{})
        def publish(*args,**kwargs):
            self.assertEqual(events,['save','close']);events.append('publish');return self.receipt()
        scope=dict(original_train=lambda config,trainer,mesh:trainer,SMOKE_END_STEP=1,publish_closed_checkpoint=publish,
            RECIPE_HASH='recipe',DATA={'train_jsonl_sha256':'data'},ROOT=self.root,json=json,os=os)
        exec(compile(ast.Module(body=[function],type_ignores=[]),'run_train.py','exec'),scope)
        with patch.dict(os.environ,{'COT_RUN_ID':'run'}):scope['checked_train'](SimpleNamespace(checkpoint_dir=str(self.checkpoint)),trainer,None)
        result=json.loads((self.root/'smoke-training-result.json').read_text())
        self.assertEqual(result['durable_checkpoint']['optimizer_step'],1)
        self.assertIn('fresh-process full-state restore validation',result['requires'])

if __name__=='__main__':unittest.main()
