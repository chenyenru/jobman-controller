import unittest,tempfile,json,ast
from pathlib import Path
from checkpoint_policy import checkpoint_due,local_state_usable,next_durable_step
class Tests(unittest.TestCase):
 def test_four_step_and_final_cadence(self):
  self.assertEqual([i for i in range(31,41) if checkpoint_due(i)],[32,36,40])
  self.assertTrue(checkpoint_due(39,total=39));self.assertFalse(checkpoint_due(33))
 def test_sparse_recovery_discovery(self):
  self.assertEqual([next_durable_step(x) for x in [30,31,32,33,35,36]],[32,32,36,36,36,40])
 def test_local_handoff_requires_both_parts_and_same_run(self):
  with tempfile.TemporaryDirectory() as root:
   base=Path(root)/'handoff'/'run1'/'step-00033'
   state=dict(run_id='run1',weights=str(base/'weights'),training=str(base/'training'))
   for part in ['weights','training']:(base/part).mkdir(parents=True);(base/part/'_METADATA').write_text('{}')
   self.assertTrue(local_state_usable(state,root,'run1'));self.assertFalse(local_state_usable(state,root,'other'))
   (base/'training'/'_METADATA').unlink();self.assertFalse(local_state_usable(state,root,'run1'))
 def test_local_handoff_cannot_escape_owned_directory(self):
  self.assertFalse(local_state_usable(dict(run_id='r',weights='/tmp/weights',training='/tmp/training'),'/tmp/root','r'))
 def test_all_cloud_saves_are_cadence_guarded(self):
  tree=ast.parse((Path(__file__).parent/'update.py').read_text())
  guards=[node for node in ast.walk(tree) if isinstance(node,ast.If) and isinstance(node.test,ast.Call) and getattr(node.test.func,'id',None)=='checkpoint_due']
  cloud_saves=[node for node in ast.walk(tree) if isinstance(node,ast.Call) and getattr(node.func,'attr',None)=='save' and node.args and 'next_durable_checkpoint' in ast.unparse(node.args[0])]
  self.assertEqual(len(cloud_saves),2)
  for call in cloud_saves:self.assertTrue(any(call in list(ast.walk(g)) for g in guards))
if __name__=='__main__':unittest.main()
