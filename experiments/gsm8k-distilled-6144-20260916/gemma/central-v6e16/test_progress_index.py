from pathlib import Path
import ast,types,tempfile,json,time,math
s=Path(__file__).with_name('run_train.py').read_text();f=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='progress')
with tempfile.TemporaryDirectory() as d:
 e=dict(original_end=lambda *args:None,jax=types.SimpleNamespace(process_index=lambda:0),CFG={'optimizer_updates':233,'examples_consumed':7456,'global_batch_size':32},ROOT=Path(d),math=math,json=json,time=time)
 exec(compile(ast.Module(body=[f],type_ignores=[]),'progress','exec'),e)
 for live,reported in [(1,1),(2,1),(2,2)]:
  e['progress'](None,types.SimpleNamespace(train_steps=live),reported,.981)
  assert json.loads((Path(d)/'progress.json').read_text())['optimizer_steps']==reported
 for live,reported in [(1,2),(1,0)]:
  try:e['progress'](None,types.SimpleNamespace(train_steps=live),reported,.981)
  except RuntimeError:pass
  else:raise AssertionError('Bad metric index accepted')
print('PASS: one-based buffered metrics accepted, impossible indices rejected')
