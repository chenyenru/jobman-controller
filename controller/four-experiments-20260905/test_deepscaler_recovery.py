import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import deepscaler_recovery as m
class Connection:
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def execute(self,*a):return SimpleNamespace(fetchone=lambda:('ACTIVE',))
def node(hosts):
 return dict(name='projects/vision-mix/locations/us-east5-b/nodes/candidate',id='101',state='READY',health='HEALTHY',networkEndpoints=[{}]*hosts)
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.db=SimpleNamespace(root=self.root,connect=Connection)
  self.identity=dict(project='vision-mix',zone='us-east5-b',accelerator='v6e-32',tpu_name='new',generation=2)
  (self.root/'claim.json').write_text(json.dumps({'identity':dict(self.identity,tpu_name='old',generation=1)}))
  (self.root/'monitor-state.json').write_text(json.dumps({'phase':'WAITING','failures':1,'last_progress_step':27}))
  (self.root/'deepscaler-recovery.json').write_text(json.dumps({'enabled':True,'approved_resource_ids':['slot:0','slot:1']}))
  self.store=Mock();self.store.rows.return_value=[{'state':'LOST'}];self.store.resolve_resources.return_value={'slot:0':self.identity,'slot:1':dict(self.identity,tpu_name='another')}
  self.reader=Mock();self.reader.describe.return_value=node(8)
  self.probe=Mock(return_value=True);self.run=Mock(side_effect=lambda args,**kw:SimpleNamespace(returncode=3 if args[0]=='systemctl' else 0,stderr=''))
  self.reservations={}
  fake=SimpleNamespace(reservations=lambda:self.reservations)
  for p in [patch.object(m,'ROOT',self.root),patch.object(m,'ExternalRuns',return_value=self.store),patch.dict('sys.modules',{'staging_reservations':fake})]:p.start();self.addCleanup(p.stop)
 def tick(self,launch=True):return m.tick(self.db,launch,reader=self.reader,probe=self.probe,run=self.run)
 def test_dispatch_preserves_resolved_identity(self):
  self.assertEqual(self.tick()['phase'],'RECOVERY_DISPATCHED');target=json.loads((self.root/'deepscaler-recovery-target.json').read_text());self.assertEqual(target['expected_identity'],self.identity);self.store.resolve_resources.assert_called_once_with(['slot:0','slot:1'])
 def test_transient_cleanup_and_named_reset(self):
  self.tick();commands=[c.args[0] for c in self.run.call_args_list]
  self.assertIn(['systemctl','--user','reset-failed',m.UNIT],commands)
  self.assertIn('--collect',next(c for c in commands if c[0]=='systemd-run'))
 def test_launch_failure_is_not_capacity_shortage(self):
  self.run.side_effect=lambda args,**kw:SimpleNamespace(returncode=3 if args[0]=='systemctl' else 1,stderr='unit already exists')
  result=self.tick();self.assertEqual(result['phase'],'RECOVERY_CHECK_OR_LAUNCH_FAILED')
  self.assertIn('unit already exists',result['observations'][0]['error'])
 def test_v5p32_uses_four_workers(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='us-east5-a',accelerator='v5p-32')}
  self.reader.describe.return_value=node(4)
  self.assertEqual(self.tick()['phase'],'RECOVERY_DISPATCHED')
 def test_v5p32_wrong_host_count_rejected(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='us-east5-a',accelerator='v5p-32')}
  self.assertEqual(self.tick()['phase'],'WAITING_FOR_IDLE_CAPACITY');self.probe.assert_not_called()
 def test_v5p16_uses_two_workers(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='us-east5-a',accelerator='v5p-16')}
  self.reader.describe.return_value=node(2)
  self.assertEqual(self.tick()['phase'],'RECOVERY_DISPATCHED')
 def test_v5p16_wrong_host_count_rejected(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='us-east5-a',accelerator='v5p-16')}
  self.reader.describe.return_value=node(4)
  self.assertEqual(self.tick()['phase'],'WAITING_FOR_IDLE_CAPACITY');self.probe.assert_not_called()
 def test_unsupported_accelerator_ignored(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,accelerator='v6e-16')}
  self.assertEqual(self.tick()['phase'],'WAITING_FOR_IDLE_CAPACITY');self.probe.assert_not_called()
 def test_busy_capacity_skipped(self):
  self.probe.side_effect=[False,True];self.assertEqual(self.tick()['resource_id'],'slot:1')
 def test_failed_observation_does_not_establish_idle(self):
  self.reader.describe.side_effect=TimeoutError('timeout');self.assertEqual(self.tick()['phase'],'RECOVERY_CHECK_OR_LAUNCH_FAILED');self.probe.assert_not_called()
 def test_europe_is_eligible(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='europe-west4-a')}
  self.assertEqual(self.tick()['phase'],'RECOVERY_DISPATCHED')
 def test_unapproved_region_excluded(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='asia-northeast1-b')};self.assertEqual(self.tick()['phase'],'WAITING_FOR_IDLE_CAPACITY');self.probe.assert_not_called()
 def test_central_is_eligible(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='us-central1-b')}
  self.assertEqual(self.tick()['phase'],'RECOVERY_DISPATCHED')
 def test_central_waits_for_latest_hf(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='us-central1-b')}
  (self.root/'imported.json').write_text(json.dumps({'bucket':'rebecca_east5','step':27}))
  result=self.tick();self.assertEqual(result['phase'],'WAITING_FOR_IDLE_CAPACITY')
  self.assertEqual(result['observations'][0]['state'],'WAITING_FOR_LATEST_HF_CHECKPOINT');self.probe.assert_not_called()
 def test_active_run_never_duplicated(self):
  self.store.rows.return_value=[dict(state='RUNNING',run_id='live',resource_id='slot:0')];self.assertEqual(self.tick()['phase'],'ACTIVE_PLACEMENT');self.probe.assert_not_called();self.run.assert_not_called()
 def test_retry_limit(self):
  # Policy (AGENTS.md, 2026-09-21): recorded failures never pause a run by themselves.
  (self.root/'monitor-state.json').write_text(json.dumps(dict(failures=3,last_progress_step=27)));self.assertEqual(self.tick()['phase'],'RECOVERY_DISPATCHED')
 def test_explicit_pause_requires_targeted_fix(self):
  (self.root/'monitor-state.json').write_text(json.dumps(dict(phase='PAUSED_RETRIES_PENDING',failures=0,last_progress_step=27)))
  self.assertEqual(self.tick()['phase'],'TARGETED_FIX_REQUIRED');self.run.assert_not_called()
 def test_cross_region_within_ten_steps_resumes_region_local(self):
  self.store.resolve_resources.return_value={'slot:0':dict(self.identity,zone='us-east5-a',accelerator='v5p-32')}
  self.reader.describe.return_value=node(4)
  (self.root/'imported.json').write_text(json.dumps({'bucket':'rebecca_central1','step':40}))
  (self.root/'observed-durable.json').write_text(json.dumps({'step':40}))
  policy=SimpleNamespace(REGION_BUCKET={'us-east5':'rebecca_east5','us-central1':'rebecca_central1'},candidate_uris=lambda root,bucket:['gs://rebecca_east5/x/step-00035/COMMITTED.json'],
                         region_local_checkpoint=lambda root,latest,bucket:{'step':35})
  with patch.dict('sys.modules',{'region_local':policy}):
   self.assertEqual(self.tick()['phase'],'RECOVERY_DISPATCHED')
 def test_observation_only_does_not_ssh_or_launch(self):
  self.assertEqual(self.tick(False)['phase'],'READY_NEEDS_DEVICE_CHECK');self.probe.assert_not_called();self.assertEqual(self.run.call_count,1)
if __name__=='__main__':unittest.main()
