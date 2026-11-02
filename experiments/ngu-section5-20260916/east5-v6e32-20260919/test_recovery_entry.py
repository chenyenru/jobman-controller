"""Staging-TPU loss re-queues; a healthy target keeps the staging failure blocking."""
import ast,json,tempfile,types,unittest
from pathlib import Path
SRC=(Path(__file__).parent/'jobman_recovery_entry.py').read_text()

def target_lost_with(result):
 fn=next(n for n in ast.parse(SRC).body if isinstance(n,ast.FunctionDef) and n.name=='target_lost')
 fake=types.SimpleNamespace(run=lambda *a,**k:result)
 ns={'json':json,'Path':Path,'subprocess':fake};exec(compile(ast.Module(body=[fn],type_ignores=[]),'entry','exec'),ns)
 with tempfile.NamedTemporaryFile('w',suffix='.json',delete=False) as f:
  json.dump({'expected_identity':{'tpu_name':'rebecca-x','zone':'us-east5-b'}},f)
 return ns['target_lost'](f.name)

def done(rc,out='',err=''):return types.SimpleNamespace(returncode=rc,stdout=out,stderr=err)

class TargetLost(unittest.TestCase):
 def test_not_found_is_capacity_loss(self):
  self.assertEqual(target_lost_with(done(1,err='ERROR: NOT_FOUND: Resource not found')),'NOT_FOUND')
 def test_unhealthy_is_capacity_loss(self):
  self.assertEqual(target_lost_with(done(0,json.dumps({'state':'READY','health':'UNHEALTHY_MAINTENANCE'}))),'READY/UNHEALTHY_MAINTENANCE')
  self.assertEqual(target_lost_with(done(0,json.dumps({'state':'PREEMPTED'}))),'PREEMPTED/None')
 def test_healthy_target_still_blocks(self):
  self.assertIsNone(target_lost_with(done(0,json.dumps({'state':'READY','health':'HEALTHY'}))))
 def test_unknown_gcloud_error_still_blocks(self):
  self.assertIsNone(target_lost_with(done(1,err='permission denied')))

def extract(name):
 fn=next(n for n in ast.parse(SRC).body if isinstance(n,ast.FunctionDef) and n.name==name)
 consts=[n for n in ast.parse(SRC).body if isinstance(n,ast.Assign) and any(getattr(t,'id','') in ('TRANSIENT_MARKERS','MAX_TRANSIENT_RETRIES') for t in n.targets)]
 ns={};exec(compile(ast.Module(body=consts+[fn],type_ignores=[]),'entry','exec'),ns);return ns

class TransientStagingFailure(unittest.TestCase):
 def test_identity_lookup_timeout_is_transient(self):
  ns=extract('transient_staging_failure')
  self.assertEqual(ns['transient_staging_failure']('...\nValueError: Cloud TPU identity lookup timed out after 10 seconds\n'),'identity lookup timed out')
  self.assertEqual(ns['transient_staging_failure']('ssh: connect to host 10.0.0.5 port 22: Connection timed out'),'ssh: connect to host')
 def test_runtime_setup_failure_is_not_transient(self):
  ns=extract('transient_staging_failure')
  self.assertIsNone(ns['transient_staging_failure']("RuntimeError: Replacement runtime setup failed: [{'exit_code': 1}]"))
  self.assertIsNone(ns['transient_staging_failure']('sqlite3.IntegrityError: external worker ownership overlaps'))
 def test_retry_budget_is_bounded(self):
  self.assertEqual(extract('transient_staging_failure')['MAX_TRANSIENT_RETRIES'],3)
 def test_entry_requeues_transient_and_blocks_after_budget(self):
  # The decision block, executed against a fake state and log, with the target healthy.
  body=[n for n in ast.parse(SRC).body]
  start=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='lost')
  end=next(i for i,n in enumerate(body) if isinstance(n,ast.If) and ast.unparse(n.test)=='lost or transient')
  consts=[n for n in body if isinstance(n,ast.Assign) and any(getattr(t,'id','') in ('TRANSIENT_MARKERS','MAX_TRANSIENT_RETRIES') for t in n.targets)]
  fn=[n for n in body if isinstance(n,ast.FunctionDef) and n.name=='transient_staging_failure']
  code=compile(ast.Module(body=consts+fn+body[start:end],type_ignores=[]),'entry','exec')
  with tempfile.TemporaryDirectory() as d:
   (Path(d)/'recovery-attempt.log').write_text('ValueError: Cloud TPU identity lookup timed out after 10 seconds')
   for expected_retry in (1,2,3,None):
    s={'phase':'STAGING_REPLACEMENT','transient_staging_retries':(expected_retry or 4)-1}
    ns={'json':json,'Path':Path,'r':Path(d),'s':s,'sys':types.SimpleNamespace(argv=['x','target.json']),'target_lost':lambda p:None,'time':__import__('time')}
    exec(code,ns)
    if expected_retry:self.assertIn('retry %d/3'%expected_retry,ns['transient'])
    else:self.assertIsNone(ns['transient'])

if __name__=='__main__':unittest.main()
