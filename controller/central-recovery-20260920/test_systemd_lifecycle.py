import unittest
from unittest.mock import patch
from types import SimpleNamespace
import controller
class Lifecycle(unittest.TestCase):
 def test_live_and_transitioning_services_are_preserved(self):
  for state in ['active','activating','reloading','deactivating']:
   with patch.object(controller,'unit_state',return_value=state),patch.object(controller.subprocess,'run') as run:
    self.assertEqual(controller.ensure('test.service',True,[]),state);run.assert_not_called()
 def test_failed_service_reset_before_start(self):
  with patch.object(controller,'unit_state',return_value='failed'),patch.object(controller.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as run:
   controller.ensure('test.service',True,[])
   self.assertEqual(run.call_args_list[0].args[0],['systemctl','--user','reset-failed','test.service'])
   self.assertEqual(run.call_args_list[1].args[0],['systemctl','--user','start','--no-block','test.service'])
 def test_dry_run_does_not_reset(self):
  with patch.object(controller,'unit_state',return_value='failed'),patch.object(controller.subprocess,'run') as run:
   controller.ensure('test.service',False,[]);run.assert_not_called()
