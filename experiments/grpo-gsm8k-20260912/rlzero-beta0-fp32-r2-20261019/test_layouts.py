"""Resolved-config checks for every layout of the KL-off RL-Zero run, through the production entry's own validate_config."""
import os,json,unittest
from unittest.mock import patch
import layouts
import gemma_production_entry_20260919 as entry
PLAN=json.load(open(os.path.join(os.path.dirname(__file__),'plan.json')))
ZONES={'v5p-64':'us-east5-a','v5p-32':'us-east5-a','v6e-32':'us-east5-b','v6e-64':'us-east5-b'}
def env(acc,zone=None):
 return patch.dict(os.environ,dict(TPU_ACCELERATOR=acc,TPU_ZONE=zone or ZONES[acc],GEMMA_GRPO_PRODUCTION='1',TPU_WORKER_COUNT=str(layouts.ALL_LAYOUTS[acc]['workers'])))
def resolved(acc):
 plan=layouts.apply(PLAN,acc);a=dict(x.split('=',1) for x in plan['command'] if '=' in x)
 c=dict(model_name='gemma4-26b',batch_size=32,train_micro_batch_size=int(a['train_micro_batch_size']),rollout_micro_batch_size=16,max_prefill_predict_length=256,max_target_length=4096,
  num_batches=int(a['num_batches']),num_test_batches=0,learning_rate_schedule_steps=int(a['learning_rate_schedule_steps']),ici_fsdp_parallelism=int(a['ici_fsdp_parallelism']),
  ici_tensor_parallelism=2,ici_expert_parallelism=1,rollout_data_parallelism=1,rollout_tensor_parallelism=2,rollout_expert_parallelism=int(a['rollout_expert_parallelism']),
  async_scheduling=False,use_pathways=False,use_weight_converter=False,enable_dp_attention=True,enable_expert_parallel=True,scan_layers=False,max_num_seqs=int(a['max_num_seqs']),
  rl_offload_to_cpu=a['rl_offload_to_cpu']=='true',vllm_num_gpu_blocks_override=int(a['vllm_num_gpu_blocks_override']),enable_wandb=True,reward_exact_answer=1.,
  reward_white_space_format_match=1.,reward_exact_format_match=.1,reward_partial_format_match=0.,decode_sampling_temperature=.9,decode_sampling_top_k=50,decode_sampling_nucleus_p=.95,
  weight_dtype=a['weight_dtype'],mu_dtype=a['mu_dtype'],grad_dtype=a['grad_dtype'],dtype=a['dtype'],rl=dict(num_generations=8,num_iterations=1,grpo_beta=float(a['rl.grpo_beta'])),
  load_parameters_path=a['load_parameters_path'],base_output_directory=a['base_output_directory'],use_tokamax_splash=False,global_num_kv_heads=2)
 if 'ici_context_parallelism' in a:c.update(ici_context_parallelism=int(a['ici_context_parallelism']),context_parallel_strategy=a['context_parallel_strategy'],context_parallel_load_balance=False)
 for pre in ('sa_','local_sa_'):
  for suf in ('block_q','block_kv','block_kv_compute','block_q_dkv','block_kv_dkv','block_kv_dkv_compute','block_q_dq','block_kv_dq'):c[pre+suf]=int(a[pre+suf])
  c[pre+'use_fused_bwd_kernel']=False
 return c
class Layouts(unittest.TestCase):
 def test_placements(self):
  self.assertEqual(sorted(layouts.LAYOUTS),sorted(PLAN['capacity_policy']['accelerators']))
  for acc in layouts.LAYOUTS:
   with env(acc):self.assertEqual(layouts.current()['accelerator'],acc)
  with env('v5p-64','us-central1-a'),self.assertRaises(RuntimeError):layouts.current()   # us-east5 only (user 2026-10-16)
  with patch.dict(os.environ,dict(TPU_ACCELERATOR='v6e-8',TPU_ZONE='us-east5-b',GEMMA_GRPO_PRODUCTION='1',TPU_WORKER_COUNT='1')),self.assertRaises(RuntimeError):layouts.current()
 def test_resolved_config_passes_entry_validation(self):
  for acc in layouts.LAYOUTS:
   dev=layouts.devices(layouts.LAYOUTS[acc])
   with env(acc):entry.validate_config(resolved(acc),dev,dev,'us-east5',dev)
 def test_entry_rejects_semantic_changes(self):
  dev=layouts.devices(layouts.LAYOUTS['v5p-64'])
  for k,v in (('weight_dtype','bfloat16'),('num_batches',233),('batch_size',16),('reward_exact_format_match',0.)):
   c=resolved('v5p-64');c[k]=v
   with env('v5p-64'),self.assertRaises(ValueError):entry.validate_config(c,dev,dev,'us-east5',dev)
  c=resolved('v5p-64');c['rl']['grpo_beta']=0.05
  with env('v5p-64'),self.assertRaises(ValueError):entry.validate_config(c,dev,dev,'us-east5',dev)
 def test_apply_rewrites_only_layout(self):
  other=[a for a in PLAN['command'] if a.split('=',1)[0] not in layouts.LAYOUT_KEYS]
  for acc,L in layouts.LAYOUTS.items():
   plan=layouts.apply(PLAN,acc);keys=[a.split('=',1)[0] for a in plan['command'] if '=' in a]
   self.assertEqual(len(keys),len(set(keys)),acc)
   self.assertEqual((plan['env']['TPU_ACCELERATOR'],plan['env']['TPU_WORKER_COUNT']),(acc,str(L['workers'])))
   self.assertEqual([a for a in plan['command'] if a.split('=',1)[0] not in layouts.LAYOUT_KEYS],other)
 def test_recipe_and_kv(self):
  a=dict(x.split('=',1) for x in layouts.apply(PLAN,'v5p-64')['command'] if '=' in x)
  self.assertEqual((a['weight_dtype'],a['mu_dtype'],a['grad_dtype'],a['dtype']),('float32','float32','float32','bfloat16'))
  self.assertEqual((a['checkpoint_period'],a['max_num_checkpoints_to_keep'],a['max_target_length'],a['rl.grpo_beta']),('5','2','4096','0.0'))
  for acc,L in layouts.LAYOUTS.items():
   self.assertEqual(32%L['micro'],0);self.assertTrue(layouts.kv_capacity_ok(L,L['kv_blocks']),acc)
if __name__=='__main__':unittest.main()
