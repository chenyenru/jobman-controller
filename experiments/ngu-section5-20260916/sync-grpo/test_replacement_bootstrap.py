import json,tempfile,unittest
from pathlib import Path
from replacement_bootstrap import prepare

class Bootstrap(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);self.claim={'run_id':'run','boot_id':'boot'};self.protocol={'protocol_hash':'p','dataset_revision':'d','seed':42};self.receipt={'optimizer_step':12,'protocol_hash':'p','manifest_sha256':'hash'};self.calls=[]
  self.save(self.root/'replacement-recovery.json',dict(self.claim,checkpoint=self.receipt))
 def save(self,p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))
 def restore(self,step,receipt):
  self.calls.append(('restore',step));self.assertEqual(receipt,self.receipt);w=self.root/'step-00011'
  self.save(w/'durable.json',{'manifest_sha256':'hash'});self.save(w/'data-state.json',dict(optimizer_step=12,dataset_revision='d',seed=42,next_cursor=117));self.save(w/'update.json',dict(optimizer_step=12,protocol_hash='p',at=123))
 def native(self,script,step):
  self.calls.append(('native',step));self.assertFalse((self.root/'checkpoint-restore-verified.json').exists());self.save(self.root/'checkpoint-restore-verified.json',dict(optimizer_step=12,adam_count=12,protocol_hash='p',all_finite=True,master_to_inference_weights_equal=True))
 def invoke(self,**kw):return prepare(self.root,self.claim,self.protocol,self.restore,kw.get('native',self.native),self.save,required=True)
 def test_resume_preserves_step_cursor_timestamp(self):
  self.save(self.root/'checkpoint-restore-verified.json',{'optimizer_step':1});self.assertEqual(self.invoke(),12);self.assertEqual(self.calls,[('restore',12),('native',11)]);self.assertEqual(json.loads((self.root/'latest-committed.json').read_text())['at'],123);self.assertEqual(json.loads((self.root/'replacement-restore-verified.json').read_text())['next_cursor'],117)
 def test_missing_receipt_never_starts_zero(self):
  (self.root/'replacement-recovery.json').unlink()
  with self.assertRaises(ValueError):self.invoke()
 def test_wrong_boot_rejected_before_restore(self):
  self.claim['boot_id']='other'
  with self.assertRaises(ValueError):self.invoke()
  self.assertEqual(self.calls,[])
 def test_stale_native_proof_not_accepted(self):
  self.save(self.root/'checkpoint-restore-verified.json',dict(optimizer_step=12,adam_count=12,protocol_hash='p',all_finite=True,master_to_inference_weights_equal=True))
  with self.assertRaises(FileNotFoundError):self.invoke(native=lambda *a:None)
  self.assertFalse((self.root/'latest-committed.json').exists())
if __name__=='__main__':unittest.main()

class SubsequentRestart(Bootstrap):
 def test_newer_durable_checkpoint_selected(self):
  self.invoke()
  latest=dict(self.receipt,optimizer_step=15,manifest_sha256='newer')
  self.save(self.root/'latest-durable.json',latest)
  self.save(self.root/'latest-committed.json',dict(optimizer_step=15,protocol_hash='p',at=456))
  def restore(step,receipt):
   self.assertEqual(step,15);self.assertEqual(receipt,latest);w=self.root/'step-00014'
   self.save(w/'durable.json',{'manifest_sha256':'newer'});self.save(w/'data-state.json',dict(optimizer_step=15,dataset_revision='d',seed=42,next_cursor=155));self.save(w/'update.json',dict(optimizer_step=15,protocol_hash='p',at=456))
  def native(script,step):
   self.assertEqual(step,14);self.save(self.root/'checkpoint-restore-verified.json',dict(optimizer_step=15,adam_count=15,protocol_hash='p',all_finite=True,master_to_inference_weights_equal=True))
  self.assertEqual(prepare(self.root,self.claim,self.protocol,restore,native,self.save,required=True),15)
  self.assertEqual(json.loads((self.root/'replacement-restore-verified.json').read_text())['initial_manifest_sha256'],'hash')
 def test_unpublished_progress_never_rolled_back(self):
  self.invoke();self.calls=[]
  self.save(self.root/'latest-committed.json',dict(optimizer_step=13,protocol_hash='p',at=456))
  with self.assertRaisesRegex(ValueError,'refusing rollback'):self.invoke()
  self.assertEqual(self.calls,[])
