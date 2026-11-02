from pathlib import Path
import ast,types
s=Path(__file__).with_name('run_train.py').read_text();node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='compatible_create_train_step_fn')
class Config:
 def __init__(self,value):self.gradient_accumulation_steps=value
 def get_with_default(self,key,default):
  value=getattr(self,key);return default if value is None else value
for value in (None,1):
 config=Config(value)
 def original(self):
  assert self.config.gradient_accumulation_steps==1
  return 'direct-step'
 env=dict(ACCUMULATION_STEPS=1,original_create_train_step_fn=original)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'guard','exec'),env)
 assert env['compatible_create_train_step_fn'](types.SimpleNamespace(config=config))=='direct-step'
 assert config.gradient_accumulation_steps==value
try:env['compatible_create_train_step_fn'](types.SimpleNamespace(config=Config(2)))
except AssertionError:pass
else:raise AssertionError('Mismatched accumulation accepted')
print('PASS: None/1 normalize to one microbatch; mismatch rejected; original config restored')
