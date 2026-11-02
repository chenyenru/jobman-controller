import unittest
from claim_capacity import validate_capacity,EXPERIMENT
class CapacityTests(unittest.TestCase):
 def setUp(self):
  self.i={'project':'vision-mix','zone':'us-east5-b','accelerator':'v6e-8','tpu_name':'exact'};self.n={'name':'projects/vision-mix/locations/us-east5-b/nodes/exact','id':'123','state':'READY','health':'HEALTHY','acceleratorType':'v6e-8','networkEndpoints':[{}]};self.e={'resource_id':'slot:0','identity':self.i.copy(),'cloud_node_id':'123','physical_identity_rechecked':True,'workers':[{'index':0,'observed_at':100,'device_idle':True,'boot_id':'boot'}]}
 def check(self,runs=None):return validate_capacity('slot:0',self.i,self.n,self.e,runs or [],120)
 def test_valid(self):self.assertEqual(self.check(),'boot')
 def test_expired(self):
  self.e['workers'][0]['observed_at']=0
  with self.assertRaises(ValueError):self.check()
 def test_unknown_owner(self):
  self.e['workers'][0]['device_idle']=False
  with self.assertRaises(ValueError):self.check()
 def test_duplicate_logical_placement(self):
  with self.assertRaises(ValueError):self.check([{'state':'RUNNING','resource_id':'elsewhere','experiment_id':EXPERIMENT}])
 def test_other_node(self):
  self.n['id']='124'
  with self.assertRaises(ValueError):self.check()
 def test_wrong_topology(self):
  self.i['accelerator']='v6e-32'
  with self.assertRaises(ValueError):self.check()
if __name__=='__main__':unittest.main()
