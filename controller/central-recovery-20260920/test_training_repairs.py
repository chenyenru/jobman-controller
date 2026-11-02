import importlib.util,unittest,subprocess,ast,json
from pathlib import Path
def module(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
class Repairs(unittest.TestCase):
 def test_staging_loss(self):
  m=module('/home/rebecca/geo3k-parity-20260919/idle_resume.py','idle_repair')
  for rc,out,err,expected in [(1,'','NOT_FOUND: missing',True),(1,'','Permission denied',False),(0,'{"state":"READY","health":"HEALTHY"}','',False)]:
   self.assertEqual(m.confirmed_staging_loss(subprocess.CompletedProcess([],rc,out,err)),expected)
 def test_gemma_validator(self):
  root=Path('/home/rebecca/grpo-gsm8k-20260912/v6e32-east5-recovery-20260919');p=root/'gemma_production_entry_20260919.py';m=module(p,'gemma_repair')
  fn=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='validate_config')
  expr=next(n.value for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected' for t in n.targets))
  c=eval(compile(ast.Expression(expr),'<test>','eval'),{'devices':32,'micro':1,'fsdp':8})
  c.update(rl={'num_generations':8,'num_iterations':1},kv_cache_buffer=256,global_num_kv_heads=2,load_parameters_path='gs://rebecca_east5/base',base_output_directory='gs://rebecca_east5/output',use_tokamax_splash=False)
  for prefix in ['sa_','local_sa_']:
   for suffix in ['block_q','block_kv','block_kv_compute','block_q_dkv','block_kv_dkv','block_kv_dkv_compute','block_q_dq','block_kv_dq']:c[prefix+suffix]=256
   c[prefix+'use_fused_bwd_kernel']=False
  m.validate_config(c,32,32)
  args=dict(v.split('=',1) for v in json.loads((root/'plan.json').read_text())['command'] if '=' in v)
  for k in ['ici_tensor_parallelism','ici_context_parallelism','ici_fsdp_parallelism','train_micro_batch_size']:self.assertEqual(int(args[k]),c[k])
  c['ici_tensor_parallelism']=4
  with self.assertRaises(ValueError):m.validate_config(c,32,32)
if __name__=='__main__':unittest.main()
