import unittest
from recover_v6e32 import decision
class SafetyTransitions(unittest.TestCase):
 def test_failed_request_preserved_until_replacement(self):self.assertEqual(decision('FAILED','NOT_FOUND',False),'replacement-required')
 def test_preempted_node_preserved_until_replacement(self):self.assertEqual(decision('SUSPENDED','PREEMPTED',False),'replacement-required')
 def test_missing_capacity_recreated(self):self.assertEqual(decision('NOT_FOUND','NOT_FOUND',False),'create')
 def test_ready_tpu_never_deleted(self):self.assertEqual(decision('SUSPENDED','READY',False),'replacement-required')
 def test_pending_requests_preserved(self):
  for state in ['ACCEPTED','PROVISIONING','WAITING_FOR_RESOURCES','ACTIVE']:self.assertEqual(decision(state,'NOT_FOUND',False),'monitor')
 def test_unknown_states_fail_closed(self):
  self.assertEqual(decision('UNKNOWN','NOT_FOUND',False),'wait');self.assertEqual(decision('FAILED','UNKNOWN',False),'replacement-required')
 def test_owner_blocks_cleanup(self):
  for state in ['FAILED','SUSPENDED','NOT_FOUND']:self.assertEqual(decision(state,'NOT_FOUND',True),'owner-blocked')
if __name__=='__main__':unittest.main()
