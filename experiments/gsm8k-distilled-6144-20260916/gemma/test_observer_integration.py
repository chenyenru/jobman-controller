import ast,json,re,sys,types,unittest
from pathlib import Path
from unittest.mock import patch
SOURCE=Path('/home/rebecca/controller/four-experiments-20260905/board_activity_observer.py')
tree=ast.parse(SOURCE.read_text())
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='adapter_request')
probe=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_remote_probe')
branch=next(n for n in ast.walk(probe) if isinstance(n,ast.If) and ast.unparse(n.test)=="q['kind'] == 'cot_sft'")

class ObserverTests(unittest.TestCase):
 def setUp(self):
  self.identity=dict(project='vision-mix',zone='us-east5-b',accelerator='v6e-8',tpu_name='exact',generation=1)
  self.tracking=dict(identity=self.identity,resource_id='slot:0',root='/home/rebecca/gsm8k-distilled-6144-20260916/gemma',schema_version=1,workers=1,total_steps=233,restore_step=0)
  self.run=dict(experiment_id='gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916',run_id='run',claim_token='token',tpu_name='exact',resource_id='slot:0',created_at=900)
 def request(self,tracking=None,identity=None):
  namespace=dict(json=json,re=re);exec(compile(ast.Module(body=[function],type_ignores=[]),str(SOURCE),'exec'),namespace)
  with patch.dict(sys.modules,{'sft_recovery':types.SimpleNamespace(SPECS={})}):
   return namespace['adapter_request'](dict(self.run,detail=json.dumps({'tracking':tracking or self.tracking})),identity or self.identity)
 def test_exact_request(self):self.assertEqual(self.request()['kind'],'cot_sft')
 def test_identity_change_rejected(self):
  with self.assertRaises(ValueError):self.request(identity=dict(self.identity,generation=2))
 def test_topology_change_rejected(self):
  with self.assertRaises(ValueError):self.request(tracking=dict(self.tracking,workers=2))
 def observe(self,**changes):
  marker=dict(schema_version=1,run_id='run',job_id=self.run['experiment_id'],worker=0,tpu_name='exact',total_optimizer_steps=233,updated_at=950,optimizer_step=1,optimizer_step_observed_at=910,state='RUNNING',phase='training');marker.update(changes)
  ns=dict(q=self.request(),time=types.SimpleNamespace(time=lambda:1000),read=lambda *a:('optimizer_step=99',950),record=lambda *a:(marker,950),phase='unknown',progress=None,progress_time=None,wandb=None,failure=None,processes=[])
  exec(compile(ast.Module(body=branch.body,type_ignores=[]),str(SOURCE),'exec'),ns);return ns
 def test_heartbeat_does_not_renew_step(self):self.assertEqual(self.observe()['progress_time'],910)
 def test_mismatched_marker_no_log_fallback(self):self.assertIsNone(self.observe(tpu_name='other')['progress'])
 def test_future_step_timestamp_rejected(self):self.assertIsNone(self.observe(optimizer_step_observed_at=960)['progress'])
 def test_success_is_review_pending(self):self.assertEqual(self.observe(state='SUCCEEDED')['phase'],'smoke-update-complete-review-pending')
 def classify(self,run='run'):
  process_branch=next(n for n in ast.walk(probe) if isinstance(n,ast.If) and ast.unparse(n.test)=="q['kind'] == 'cot_sft' and boot_time is not None")
  ns=dict(q=self.request(),boot_time=900,before=['0']*20,os=types.SimpleNamespace(sysconf=lambda _:100),time=types.SimpleNamespace(time=lambda:1000),env=dict(TPU_NAME='exact',COT_RUN_ID=run,COT_WORKER_INDEX='0'),root=Path(self.tracking['root']),args=['python',self.tracking['root']+'/run_train.py'],kind=None)
  exec(compile(ast.Module(body=process_branch.body,type_ignores=[]),str(SOURCE),'exec'),ns);return ns['kind']
 def test_exact_trainer_process(self):self.assertEqual(self.classify(),'trainer')
 def test_other_claim_process_rejected(self):self.assertIsNone(self.classify('other'))


if __name__=='__main__':unittest.main()
