import json,subprocess,tempfile,unittest
from pathlib import Path
from validate_and_dispatch import execute
class PipelineTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);self.d=self.root/'controller-attempts';self.d.mkdir();self.run='a'*32
  (self.d/f'{self.run}-restore0.json').write_text(json.dumps(dict(run_id=self.run,restore_step=0)))
  self.calls=[]
 def runner(self,command,**kwargs):
  self.calls.append(Path(command[1]).name);return subprocess.CompletedProcess(command,0)
 def test_order_and_no_duplicate(self):
  result=execute(self.root,self.run,self.runner)
  self.assertEqual(self.calls,['preflight_worker.py','collect_prerequisites.py','dispatch_smoke.py'])
  self.assertEqual(result['phase'],'DISPATCH_ACCEPTED_NOT_OPTIMIZER_PROGRESS')
  with self.assertRaisesRegex(ValueError,'inspection'):execute(self.root,self.run,self.runner)
  self.assertEqual(len(self.calls),3)
 def test_failed_validation_never_dispatches(self):
  def fail(command,**kwargs):self.calls.append(Path(command[1]).name);return subprocess.CompletedProcess(command,1)
  with self.assertRaises(RuntimeError):execute(self.root,self.run,fail)
  self.assertEqual(self.calls,['preflight_worker.py'])
 def test_ambiguous_dispatch_cannot_retry(self):
  def timeout(command,**kwargs):
   self.runner(command,**kwargs)
   if command[1].endswith('/dispatch_smoke.py'):raise subprocess.TimeoutExpired(command,150)
   return subprocess.CompletedProcess(command,0)
  with self.assertRaises(subprocess.TimeoutExpired):execute(self.root,self.run,timeout)
  state=json.loads((self.d/f'{self.run}-validation-dispatch.json').read_text());self.assertEqual(state['phase'],'DISPATCH_AMBIGUOUS')
  with self.assertRaises(ValueError):execute(self.root,self.run,self.runner)
 def test_restore_phase_rejected(self):
  (self.d/f'{self.run}-restore0.json').write_text(json.dumps(dict(run_id=self.run,restore_step=1)))
  with self.assertRaises(ValueError):execute(self.root,self.run,self.runner)
 def test_restore_sequence_and_phase_markers(self):
  (self.d/f'{self.run}-restore1.json').write_text(json.dumps(dict(run_id=self.run,restore_step=1)))
  initial={'phase':'DISPATCH_ACCEPTED_NOT_OPTIMIZER_PROGRESS'}
  (self.d/f'{self.run}-validation-dispatch.json').write_text(json.dumps(initial))
  commands=[]
  def runner(command,**kwargs):commands.append(command);return self.runner(command,**kwargs)
  result=execute(self.root,self.run,runner,restore_step=1)
  self.assertEqual(self.calls,['stage_restore_smoke.py','preflight_worker.py','collect_prerequisites.py','dispatch_smoke.py'])
  self.assertNotIn('--restore-step',commands[0])
  for command in commands[1:]:self.assertEqual(command[-2:],['--restore-step','1'])
  self.assertEqual(result['restore_step'],1)
  self.assertEqual(json.loads((self.d/f'{self.run}-validation-dispatch.json').read_text()),initial)
  with self.assertRaises(ValueError):execute(self.root,self.run,runner,restore_step=1)
 def test_restore_handoff_failure_stops_pipeline(self):
  (self.d/f'{self.run}-restore1.json').write_text(json.dumps(dict(run_id=self.run,restore_step=1)))
  def fail(command,**kwargs):self.calls.append(Path(command[1]).name);return subprocess.CompletedProcess(command,1)
  with self.assertRaises(RuntimeError):execute(self.root,self.run,fail,restore_step=1)
  self.assertEqual(self.calls,['stage_restore_smoke.py'])
if __name__=='__main__':unittest.main()
