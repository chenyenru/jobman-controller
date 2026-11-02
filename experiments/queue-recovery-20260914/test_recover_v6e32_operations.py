import unittest
from unittest.mock import Mock
from recover_v6e32 import Recovery
class DurableOperations(unittest.TestCase):
 def fake(self):
  x=Recovery.__new__(Recovery);x.state={};x.save=Mock();x.guard=Mock();x.owners=Mock(return_value=False);x.operation=Mock(return_value={'action':'delete-request'})
  r={'id':'slot','tpu_name':'test','tpu':{'zone':'us-east5-b','accelerator':'v6e-32'}}
  return x,r
 def test_pending_operation_prevents_second_mutation(self):
  x,r=self.fake();x.state={'slot':{'operation':'projects/p/locations/z/operations/o'}};x.api=Mock(return_value={'done':False})
  self.assertEqual(x.tick(r)['action'],'operation-pending');x.operation.assert_not_called();self.assertEqual(x.api.call_count,1)
 def test_crashed_create_advances_generation_before_recovery(self):
  x,r=self.fake();x.state={'slot':{'generation':2,'intent':{'action':'create'}}}
  qr={'spot':{},'state':{'state':'FAILED'},'tpu':{'nodeSpec':[{'nodeId':'test','node':{'acceleratorType':'v6e-32'}}]}}
  x.api=Mock(side_effect=[qr,None,qr,None]);x.tick(r)
  self.assertEqual(x.state['slot']['generation'],3);self.assertNotIn('intent',x.state['slot']);x.operation.assert_not_called()
 def test_operation_refuses_every_delete_before_intent_or_api(self):
  x=Recovery.__new__(Recovery);x.save=Mock();x.api=Mock()
  for action in ['delete-request','delete-node','unrecognized']:
   entry={'generation':3}
   with self.assertRaisesRegex(RuntimeError,'ACTIVE replacement'):
    x.operation(entry,action,'projects/p/locations/z/queuedResources/old')
   self.assertEqual(entry,{'generation':3})
  x.save.assert_not_called();x.api.assert_not_called()
if __name__=='__main__':unittest.main()
