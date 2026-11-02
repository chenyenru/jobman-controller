import copy,hashlib,json,unittest
from prerequisite_evidence import assemble
class EvidenceTests(unittest.TestCase):
 def setUp(self):
  self.a={'run_id':'a'*32,'resource_id':'slot','cloud_node_id':'123','cloud_create_time':'created','identity':{'tpu_name':'exact'},'restore_step':0}
  self.m=json.dumps({'files':{'train.py':{'sha256':'hash'}}}).encode();base={'run_id':self.a['run_id'],'cloud_node_id':'123','identity':self.a['identity'],'boot_id':'boot','verified_at':100}
  self.r=[dict(base) for _ in range(6)];w,c,r,s,a,o=self.r
  w.update(all_devices_idle=True,exclusive_claim=True);c.update(full_config_checked=True,restore_step=0,resolved_config_sha256='config',payload_manifest_sha256=hashlib.sha256(self.m).hexdigest());r.update(runtime_hashes_verified=True,resolved_config_sha256='config',payload_manifest_sha256=hashlib.sha256(self.m).hexdigest());s.update(region_local_checkpoint_verified=True,region='us-east5',bucket='rebecca_east5');a.update(wandb_authenticated=True,entity='yec01764',project='gemma4-gsm8k-distilled-sft');o.update(tracked_observer_registered=True)
 def call(self):return assemble(self.a,*self.r,self.m,120)
 def test_all_verified(self):self.assertEqual(self.call()['verified_at'],100)
 def test_one_missing_fact(self):
  self.r[4]['wandb_authenticated']=False
  with self.assertRaises(ValueError):self.call()
 def test_expired(self):
  self.r[0]['verified_at']=-1
  with self.assertRaises(ValueError):self.call()
 def test_wrong_node(self):
  self.r[2]['cloud_node_id']='124'
  with self.assertRaises(ValueError):self.call()
 def test_reboot(self):
  self.r[3]['boot_id']='new'
  with self.assertRaises(ValueError):self.call()
 def test_other_region(self):
  self.r[3]['region']='europe-west4'
  with self.assertRaises(ValueError):self.call()
 def test_payload_changed(self):
  self.r[1]['payload_manifest_sha256']='different'
  with self.assertRaises(ValueError):self.call()
if __name__=='__main__':unittest.main()
