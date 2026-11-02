"""Exercise the adapter callback without importing/starting the TPU trainer."""
import ast
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

class ProgressTests(unittest.TestCase):
 def callback(self, root):
  source=Path(__file__).with_name('run_train.py').read_text()
  node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='progress')
  scope=dict(original_end=lambda *args:None,jax=SimpleNamespace(process_index=lambda:0),
             CFG=dict(optimizer_updates=233,examples_consumed=7456,global_batch_size=32),
             ROOT=root,json=json,math=math,time=time)
  exec(compile(ast.Module(body=[node],type_ignores=[]),'run_train.py','exec'),scope)
  return scope['progress']
 def test_initial_and_restored_updates_use_completed_counter(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);callback=self.callback(root)
   for completed in (1,2):
    output=io.StringIO()
    with contextlib.redirect_stdout(output):callback(None,SimpleNamespace(train_steps=completed),completed-1,2.0)
    result=json.loads((root/'progress.json').read_text())
    self.assertEqual(result['optimizer_steps'],completed)
    self.assertEqual(result['examples'],completed*32)
    self.assertIn(f'optimizer_step={completed} ',output.getvalue())
 def test_inconsistent_counter_rejected(self):
  with tempfile.TemporaryDirectory() as directory:
   with self.assertRaises(RuntimeError):self.callback(Path(directory))(None,SimpleNamespace(train_steps=3),0,2.0)
if __name__=='__main__':unittest.main()
