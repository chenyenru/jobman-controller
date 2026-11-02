import json,subprocess,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from prepare_and_setup import execute
class SetupTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.run='a'*32;self.calls=[]
 def tearDown(self):self.tmp.cleanup()
 def runner(self,cmd,**kwargs):self.calls.append(Path(cmd[1]).name);return SimpleNamespace(returncode=0)
 def test_order_and_no_second_dispatch(self):
  self.assertEqual(execute(self.root,self.run,self.runner)['phase'],'SETUP_DISPATCH_ACCEPTED_NOT_TRAINING')
  self.assertEqual(self.calls,['prepare_attempt.py','stage_payload.py','install_payload.py','stage_bootstrap.py','start_bootstrap.py'])
  with self.assertRaises(ValueError):execute(self.root,self.run,self.runner)
 def test_failure_stops_before_dispatch(self):
  def fail(cmd,**kwargs):self.calls.append(Path(cmd[1]).name);return SimpleNamespace(returncode=1)
  with self.assertRaises(RuntimeError):execute(self.root,self.run,fail)
  self.assertEqual(self.calls,['prepare_attempt.py'])
 def test_ambiguous_dispatch_cannot_retry(self):
  def timeout(cmd,**kwargs):
   if Path(cmd[1]).name=='start_bootstrap.py':raise subprocess.TimeoutExpired(cmd,660)
   return self.runner(cmd,**kwargs)
  with self.assertRaises(subprocess.TimeoutExpired):execute(self.root,self.run,timeout)
  with self.assertRaises(ValueError):execute(self.root,self.run,self.runner)
if __name__=='__main__':unittest.main()
