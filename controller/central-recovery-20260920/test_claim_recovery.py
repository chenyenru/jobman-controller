import unittest
from claim_recovery import stale_loss_block,observe_absence
class Claims(unittest.TestCase):
 def test_only_confirmed_loss_clears_known_block(self):
  b={'phase':'blocked','reason':'external claim was completed or superseded'}
  self.assertTrue(stale_loss_block(b,[{'state':'LOST'}]))
  for rows in [[],[{'state':'SUCCEEDED'}],[{'state':'RUNNING'}],[{'state':'UNKNOWN'}]]:
   self.assertFalse(stale_loss_block(b,rows))
  self.assertFalse(stale_loss_block({'phase':'blocked','reason':'runtime error'},[{'state':'LOST'}]))
 def test_terminal_observation_is_idempotent(self):
  class Store:
   def rows(self):return [{'run_id':'r','state':'LOST'}]
   def observe(self,*a,**k):raise AssertionError('Must not heartbeat terminal claim')
  self.assertEqual(observe_absence(Store(),{'run_id':'r'},'absence')['state'],'LOST')
 def test_observer_race(self):
  class Store:
   state='RUNNING'
   def rows(self):return [{'run_id':'r','state':self.state}]
   def observe(self,*a,**k):
    self.state='LOST';raise ValueError('external claim was completed or superseded')
  self.assertEqual(observe_absence(Store(),{'run_id':'r','claim_token':'test'},'absence')['state'],'LOST')
