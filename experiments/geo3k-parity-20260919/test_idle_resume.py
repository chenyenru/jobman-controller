import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import idle_resume as m
class ContinuationGuards(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
  (self.root/'current-task.json').write_text(json.dumps({'idle_continuation':{'enabled':True}}))
  (self.root/'controller-state.json').write_text(json.dumps({'failures_without_progress':0}))
  self.db=Mock();self.db.experiment_states.return_value={m.EXPERIMENT:{'lifecycle':'ACTIVE'}}
  self.store=Mock()
 def tearDown(self):self.temp.cleanup()
 def context(self):return patch.multiple(m,R=self.root,Database=Mock(return_value=self.db),ExternalRuns=Mock(return_value=self.store))
 def test_active_placement_is_not_duplicated(self):
  self.store.rows.return_value=[{'state':'RUNNING','tpu_name':'prior','zone':'us-east5-b'}]
  with self.context(),patch.object(m,'command',return_value=Mock(returncode=0)),patch.object(m,'relocate') as launch,patch.object(m,'ready_nodes') as capacity:
   self.assertTrue(m.tick());launch.assert_not_called();capacity.assert_not_called();self.store.observe.assert_not_called()
 def test_connection_failure_does_not_prove_loss(self):
  self.store.rows.return_value=[{'state':'UNKNOWN','tpu_name':'prior','zone':'us-east5-b'}]
  with self.context(),patch.object(m,'command',return_value=Mock(returncode=1,stderr='Connection timed out')):
   self.assertTrue(m.tick());self.store.observe.assert_not_called()
 def test_three_failures_pause_execution(self):
  (self.root/'controller-state.json').write_text(json.dumps({'failures_without_progress':3}))
  with self.context(),patch.object(m,'status') as status,patch.object(m,'ready_nodes') as capacity:
   self.assertFalse(m.tick());capacity.assert_not_called();self.assertEqual(status.call_args.args[0],'blocked')
if __name__=='__main__':unittest.main()
