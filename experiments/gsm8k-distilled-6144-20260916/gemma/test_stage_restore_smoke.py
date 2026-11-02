import copy,unittest
from stage_restore_smoke import build,REMOTE
class RestoreHandoff(unittest.TestCase):
 def setUp(self):
  i={'zone':'us-east5-b','accelerator':'v6e-8','project':'vision-mix','tpu_name':'rebecca-test'}
  self.a=dict(run_id='a'*32,resource_id='slot',identity=i,cloud_node_id='123',cloud_create_time='now',restore_step=0);self.b=dict(self.a,restore_step=1)
  r=dict(run_id='a'*32,worker=0,tpu_name='rebecca-test',optimizer_step=1,recipe_hash='recipe',data_hash='data',manifest_uri='uri',manifest_sha256='hash')
  self.c={'receipt':r,'status':dict(run_id='a'*32,worker=0,tpu_name='rebecca-test',state='SUCCEEDED',exit_code=0)};self.index=dict(r,identity=i)
  self.binding=dict(run_id='a'*32,resource_id='slot',identity=i,node_id='123',created_at='now')
 def call(self):return build(self.a,self.b,self.c,self.index,self.binding)
 def test_completed_indexed_handoff(self):self.assertEqual(self.call()['attempt']['restore_step'],1);compile(REMOTE,'remote','exec');self.assertNotIn('from prepare_attempt',REMOTE)
 def test_failed_initial_rejected(self):
  self.c['status']['exit_code']=1
  with self.assertRaises(ValueError):self.call()
 def test_unindexed_receipt_rejected(self):
  self.index['manifest_sha256']='other'
  with self.assertRaises(ValueError):self.call()
 def test_new_physical_claim_rejected(self):
  self.b['cloud_node_id']='456'
  with self.assertRaises(ValueError):self.call()

class RemoteHandoff(unittest.TestCase):
 setUp=RestoreHandoff.setUp
 call=RestoreHandoff.call
 def run_remote(self,mutation=None):
  import json,os,subprocess,sys,tempfile
  from pathlib import Path
  from stage_restore_smoke import ROOT
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);q=self.call()
   for name,value in [('saved-attempt.json',self.a),('worker-0.status.json',self.c['status']),('checkpoint-index.json',self.c['receipt'])]:
    (root/name).write_text(json.dumps(value))
   if mutation:mutation(root)
   env=os.environ.copy();env['PYTHONPATH']=str(ROOT)
   result=subprocess.run([sys.executable,'-c',REMOTE.replace(str(ROOT),str(root))],input=json.dumps(q),text=True,capture_output=True,env=env,timeout=10)
   return result,json.loads((root/'saved-attempt.json').read_text()),(root/'restore-receipt.json').exists()
 def test_remote_handoff(self):
  result,attempt,receipt=self.run_remote();self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(attempt,self.b);self.assertTrue(receipt)
 def test_remote_prior_dispatch_preserves_initial(self):
  result,attempt,receipt=self.run_remote(lambda root:(root/('controller-dispatched-'+self.a['run_id']+'-restore1.json')).write_text('{}'))
  self.assertNotEqual(result.returncode,0);self.assertEqual(attempt,self.a);self.assertFalse(receipt)
 def test_remote_changed_checkpoint_preserves_initial(self):
  result,attempt,receipt=self.run_remote(lambda root:(root/'checkpoint-index.json').write_text('{}'))
  self.assertNotEqual(result.returncode,0);self.assertEqual(attempt,self.a);self.assertFalse(receipt)

if __name__=='__main__':unittest.main()
