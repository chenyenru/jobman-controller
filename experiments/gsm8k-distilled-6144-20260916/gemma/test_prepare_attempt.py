import unittest
from prepare_attempt import build_attempt,tracking,EXPERIMENT,validate_restore_capture
class AttemptTests(unittest.TestCase):
 def setUp(self):
  self.run=dict(experiment_id=EXPERIMENT,state='LAUNCHING',run_id='a'*32,resource_id='slot:0',tpu_name='exact')
  self.identity=dict(project='vision-mix',zone='us-east5-b',accelerator='v6e-8',tpu_name='exact')
  self.node=dict(state='READY',acceleratorType='v6e-8',id='123',createTime='created',name='projects/vision-mix/locations/us-east5-b/nodes/exact',networkEndpoints=[{}])
 def make(self,**kw):return build_attempt(self.run,self.identity,kw.get('node',self.node),kw.get('runs',[self.run]))
 def test_exact_attempt(self):self.assertEqual(tracking(self.make())['workers'],1)
 def test_other_training_placement_rejected(self):
  with self.assertRaises(ValueError):self.make(runs=[self.run,dict(self.run,run_id='b'*32,resource_id='other')])
 def test_other_resource_owner_rejected(self):
  with self.assertRaises(ValueError):self.make(runs=[self.run,dict(self.run,run_id='b'*32,experiment_id='other')])
 def test_wrong_physical_node_rejected(self):
  with self.assertRaises(ValueError):self.make(node=dict(self.node,name='projects/vision-mix/locations/us-east5-b/nodes/other'))
 def test_restore_cannot_reuse_claim_on_recreated_node(self):
  a=self.make()
  with self.assertRaises(ValueError):validate_restore_capture(a,dict(a,cloud_node_id='replaced'),{})
 def test_completed_initial_capture_accepted(self):
  a=self.make();identity=dict(run_id=a['run_id'],worker=0,tpu_name='exact')
  validate_restore_capture(a,a,dict(status=dict(identity,state='SUCCEEDED',exit_code=0),receipt=dict(identity,optimizer_step=1)))
 def test_topology_rejected(self):
  with self.assertRaises(ValueError):self.make(node=dict(self.node,networkEndpoints=[{},{}]))
if __name__=='__main__':unittest.main()
