import unittest,tempfile,json
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace
from regional_bridge_dispatch import tick
class Dispatch(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.config={'regional_publication_approval':{'enabled':True},'checkpoint_relays':{'us-east5':{'instance':'rebecca-checkpoint-publisher-east5-20260920','zone':'us-east5-a'}},'workloads':{'gemma':{'root':str(self.root),'experiment_id':'run'}}}
  (self.root/'regional-publication-needed.json').write_text(json.dumps({'source_region':'us-east5','experiment_id':'run','step':17}))
  self.run=Mock(return_value=SimpleNamespace(returncode=0,stdout='inactive',stderr=''))
 def test_dispatch_and_throttle(self):
  self.assertEqual(tick(self.config,self.run,1000)['gemma']['phase'],'DISPATCHED');self.run.reset_mock();self.assertEqual(tick(self.config,self.run,1001)['gemma']['phase'],'POLL_BACKOFF');self.run.assert_not_called()
 def test_no_unapproved_destination(self):
  self.config['checkpoint_relays']['us-east5']['instance']='other';self.assertEqual(tick(self.config,self.run,1000)['gemma']['phase'],'BLOCKED');self.run.assert_not_called()
 def test_live_publisher_preserved(self):
  self.run.return_value.stdout='active';self.assertEqual(tick(self.config,self.run,1000)['gemma']['phase'],'PUBLISHING');self.assertEqual(self.run.call_count,1)
 def fail(self):
  (self.root/'regional-publication-status.json').write_text(json.dumps({'phase':'FAILED'}))
 def test_failure_backs_off_then_retries(self):
  tick(self.config,self.run,1000);self.fail();self.run.reset_mock()
  # First backoff window is 120s: too early to retry.
  v=tick(self.config,self.run,1050)['gemma'];self.assertEqual(v['phase'],'RETRY_BACKOFF');self.assertEqual(v['retry_in_seconds'],70);self.run.assert_not_called()
  # Past the window it retries, and the attempt is counted.
  self.assertEqual(tick(self.config,self.run,2000)['gemma']['attempts'],2)
 def test_backoff_grows_exponentially(self):
  now=1000;tick(self.config,self.run,now);self.fail()
  for expected in (120,240,480,960):
   self.assertEqual(tick(self.config,self.run,now+1)['gemma']['retry_in_seconds'],expected-1)
   now+=expected;self.assertEqual(tick(self.config,self.run,now)['gemma']['phase'],'DISPATCHED')
 def test_retries_are_bounded(self):
  now=1000;tick(self.config,self.run,now);self.fail()
  for wait in (120,240,480,960):
   now+=wait;tick(self.config,self.run,now)
  self.run.reset_mock();v=tick(self.config,self.run,now+100000)['gemma']
  self.assertTrue(v['retries_exhausted']);self.assertEqual(v['attempts'],5);self.run.assert_not_called()
 def test_disabled_never_transfers(self):
  self.config['regional_publication_approval']['enabled']=False;self.assertEqual(tick(self.config,self.run,1000),{});self.run.assert_not_called()
