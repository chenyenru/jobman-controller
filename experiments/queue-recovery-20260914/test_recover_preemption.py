import unittest,tempfile,json
from pathlib import Path
from unittest.mock import Mock
from jobman.database import Database
from jobman.external import ExternalRuns
from cloud_preemption_adapter import reconcile_cloud_preemption
class CloudLossFencing(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.db=Database(Path(self.tmp.name))
  cfg={'tpu':{'project':'vision-mix','zone':'us-east5-b','accelerator':'v6e-32'}}
  self.db.register_queue(name='q',config_path='/q.yaml',config_json=json.dumps(cfg),config_hash='test');self.db.ensure_resources('q',1,user='test');self.db.register_experiment_shards('experiment',['s'])
  self.store=ExternalRuns(self.db);self.run=self.store.claim('experiment','s','q:0',now=1000);self.store.observe(self.run['claim_token'],'RUNNING',detail=json.dumps({'checkpoint_source':'gs://regional/checkpoint','optimizer_step':6}),now=1001)
  self.r={'id':'q:0','tpu_name':self.db.resource('q:0')['tpu_name'],'tpu':cfg['tpu']};self.vm={'state':'PREEMPTED','acceleratorType':'v6e-32'};self.qr={'state':{'state':'SUSPENDED'},'tpu':{'nodeSpec':[{'nodeId':self.r['tpu_name'],'node':{'acceleratorType':'v6e-32'}}]}}
 def api(self,method,path):return self.vm if '/nodes/' in path else self.qr
 def test_two_fresh_observations_fence_and_preserve_checkpoint_metadata(self):
  self.assertEqual(reconcile_cloud_preemption(self.db,self.api,self.r,now=1700)['action'],'owner-loss-confirming')
  self.assertEqual(reconcile_cloud_preemption(self.db,self.api,self.r,now=1710)['action'],'owner-loss-confirming')
  self.assertEqual(reconcile_cloud_preemption(self.db,self.api,self.r,now=1731)['action'],'owner-fenced')
  result=self.store.rows()[0];self.assertEqual(result['state'],'LOST');self.assertEqual(self.db.experiment_shard_summary('experiment')['pending'],1)
  detail=json.loads(result['detail']);self.assertEqual(detail['optimizer_step'],6);self.assertEqual(detail['checkpoint_source'],'gs://regional/checkpoint')
 def test_ready_vm_is_never_fenced(self):
  self.vm['state']='READY'
  with self.assertRaisesRegex(RuntimeError,'does not conclusively'):reconcile_cloud_preemption(self.db,self.api,self.r,now=1700)
  self.assertEqual(self.store.rows()[0]['state'],'RUNNING')
 def test_cloud_error_is_never_loss(self):
  with self.assertRaises(OSError):reconcile_cloud_preemption(self.db,Mock(side_effect=OSError('transport')),self.r,now=1700)
  self.assertEqual(self.store.rows()[0]['state'],'RUNNING')
 def test_unknown_probe_resets_consecutive_loss_evidence(self):
  reconcile_cloud_preemption(self.db,self.api,self.r,now=1700)
  with self.assertRaises(OSError):reconcile_cloud_preemption(self.db,Mock(side_effect=OSError('transport')),self.r,now=1720)
  self.assertIsNone(self.store.rows()[0]['absent_since'])
  self.assertEqual(reconcile_cloud_preemption(self.db,self.api,self.r,now=1731)['action'],'owner-loss-confirming')
  self.assertEqual(reconcile_cloud_preemption(self.db,self.api,self.r,now=1762)['action'],'owner-fenced')
 def test_launch_grace_still_enforced(self):
  reconcile_cloud_preemption(self.db,self.api,self.r,now=1010);reconcile_cloud_preemption(self.db,self.api,self.r,now=1050);self.assertEqual(self.store.rows()[0]['state'],'UNKNOWN')
 def test_identity_change_is_never_fenced(self):
  self.qr['tpu']['nodeSpec'][0]['nodeId']='different'
  with self.assertRaisesRegex(RuntimeError,'identity mismatch'):reconcile_cloud_preemption(self.db,self.api,self.r,now=1700)
  self.assertEqual(self.store.rows()[0]['state'],'RUNNING')
if __name__=='__main__':unittest.main()
