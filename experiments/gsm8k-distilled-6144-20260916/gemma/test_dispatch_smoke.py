import unittest,copy
from dispatch_smoke import request,REMOTE
class DispatchTests(unittest.TestCase):
 def setUp(self):
  self.a={'run_id':'a'*32,'resource_id':'slot:0','identity':{'project':'vision-mix','zone':'us-east5-b','accelerator':'v6e-8','tpu_name':'exact'},'cloud_node_id':'123','cloud_create_time':'created','restore_step':0}
  self.b={'run_id':'a'*32,'resource_id':'slot:0','identity':copy.deepcopy(self.a['identity']),'node_id':'123','created_at':'created'}
 def test_phase_unit_is_unique(self):
  first=request(self.a,self.b);self.a['restore_step']=1;second=request(self.a,self.b)
  self.assertNotEqual(first['unit'],second['unit']);self.assertEqual(second['env']['COT_EXPECTED_RESTORE_STEP'],'1')
 def test_other_node_rejected(self):
  self.b['node_id']='124'
  with self.assertRaises(ValueError):request(self.a,self.b)
 def test_other_claim_rejected(self):
  self.b['run_id']='b'*32
  with self.assertRaises(ValueError):request(self.a,self.b)
 def test_wrong_region_rejected(self):
  self.a['identity']['zone']='europe-west4-a';self.b['identity']=self.a['identity']
  with self.assertRaises(ValueError):request(self.a,self.b)
 def test_unsupported_recovery_rejected(self):
  self.a['restore_step']=2
  with self.assertRaises(ValueError):request(self.a,self.b)
 def test_remote_program_compiles(self):compile(REMOTE,'remote-dispatch','exec')
if __name__=='__main__':unittest.main()
