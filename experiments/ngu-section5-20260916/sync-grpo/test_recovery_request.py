import json,tempfile,subprocess,unittest
from pathlib import Path
from replacement_recovery_request import REMOTE
class HandoffTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
  self.claim={'run_id':'a'*32,'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
  (self.root/'claim.json').write_text(json.dumps(self.claim))
  self.request={**self.claim,'checkpoint':{'optimizer_step':19}}
 def tearDown(self):self.temp.cleanup()
 def run_remote(self):return subprocess.run(['python3','-c',REMOTE],input=json.dumps({'root':str(self.root),'request':self.request}),text=True,capture_output=True)
 def test_receipt_is_idempotent(self):
  self.assertEqual(self.run_remote().returncode,0);before=(self.root/'replacement-recovery.json').stat().st_mtime_ns
  self.assertEqual(self.run_remote().returncode,0);self.assertEqual((self.root/'replacement-recovery.json').stat().st_mtime_ns,before)
 def test_changed_boot_is_rejected(self):
  self.request['boot_id']='other';self.assertNotEqual(self.run_remote().returncode,0);self.assertFalse((self.root/'replacement-recovery.json').exists())
 def test_newer_progress_blocks_rollback(self):
  (self.root/'latest-durable.json').write_text(json.dumps({'optimizer_step':20}))
  self.assertNotEqual(self.run_remote().returncode,0);self.assertFalse((self.root/'replacement-recovery.json').exists())
 def test_unapproved_step_is_rejected(self):
  self.request['checkpoint']['optimizer_step']=12;self.assertNotEqual(self.run_remote().returncode,0)
 def test_conflicting_request_preserved(self):
  path=self.root/'replacement-recovery.json';path.write_text('{}');self.assertNotEqual(self.run_remote().returncode,0);self.assertEqual(path.read_text(),'{}')
if __name__=='__main__':unittest.main()
