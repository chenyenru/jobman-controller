import copy,hashlib,json,unittest
from replacement_manifest import BUCKET,PREFIX,REQUIRED
from stage_recovery_claim import check
class RecoveryStaging(unittest.TestCase):
 def setUp(self):
  self.b=dict(run_id='a'*32,identity={'zone':'europe-west4-a'},node_id='42',resource_id='new:0',created_at='now')
  self.e=dict(identity=self.b['identity'],cloud_node_id='42',resource_id='new:0',physical_identity_rechecked=True,verified_idle=True,workers=[dict(index=0,boot_id='boot',observed_at=100,device_idle=True)])
  m=dict(usable_for_training=True,optimizer_step=19,protocol_hash='approved',region='europe-west4',bucket=BUCKET,prefix=PREFIX+'/step-00019',raw_responses_included=False,files=[dict(path=p,generation=1,size=1,crc32c='AAAAAA==') for p in REQUIRED]);self.raw=json.dumps(m).encode();self.r=dict(optimizer_step=19,protocol_hash='approved',manifest_uri=f'gs://{BUCKET}/{PREFIX}/step-00019/COMMITTED.json',manifest_sha256=hashlib.sha256(self.raw).hexdigest())
 def test_new_identity_step19(self):
  x=check(self.b,self.e,self.r,self.raw,'approved',101);self.assertEqual(x['node_id'],'42');self.assertEqual(x['checkpoint']['optimizer_step'],19);self.assertFalse(x['training_dispatched'])
 def test_changed_identity_rejected(self):
  self.e['cloud_node_id']='43'
  with self.assertRaises(ValueError):check(self.b,self.e,self.r,self.raw,'approved',101)
 def test_expired_or_unknown_worker_rejected(self):
  for change in [dict(observed_at=0),dict(device_idle=False),dict(error='unknown')]:
   e=copy.deepcopy(self.e);e['workers'][0].update(change)
   with self.assertRaises(ValueError):check(self.b,e,self.r,self.raw,'approved',101)
 def test_manifest_mismatch_rejected(self):
  with self.assertRaises(ValueError):check(self.b,self.e,self.r,self.raw+b' ','approved',101)
if __name__=='__main__':unittest.main()
