import unittest
from recovery_failures import count_loss
class RecoveryFailuresTest(unittest.TestCase):
 def test_confirmed_preemption_exempt(self):
  for evidence in ({'state':'PREEMPTED'},{'detail':'{"capacity_recovery":{"vm_state":"PREEMPTED"}}'}):
   state={'failures_without_progress':2};count_loss(state,'run',evidence);count_loss(state,'run',evidence)
   self.assertEqual(state['failures_without_progress'],2)
   self.assertEqual(state['excluded_preemptions'],['run'])
 def test_unknown_or_runtime_failure_counts_once(self):
  for evidence in ({'state':'LOST'},{'detail':'NOT_FOUND'},{'detail':'preempted?'},{'state':'FAILED'},{'queued_resource_state':'SUSPENDED'}):
   state={'failures_without_progress':1};count_loss(state,'run',evidence);count_loss(state,'run',evidence)
   self.assertEqual(state['failures_without_progress'],2)
if __name__=='__main__':unittest.main()
