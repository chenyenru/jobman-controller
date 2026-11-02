"""Resolved-config checks for this run's single layout, through the production entry's own validate_config."""
import os,json,unittest
from unittest.mock import patch
import layouts
import gemma_production_entry_20260919 as entry
PLAN=json.load(open(os.path.join(os.path.dirname(__file__),'plan.json')))
ACC=PLAN['capacity_policy']['accelerator'];ZONE=PLAN['env']['TPU_ZONE'];L=layouts.LAYOUTS[ACC];DEV=layouts.devices(L)
def env():return patch.dict(os.environ,dict(TPU_ACCELERATOR=ACC,TPU_ZONE=ZONE,GEMMA_GRPO_PRODUCTION='1',TPU_WORKER_COUNT=str(L['workers']),GRPO_TRAIN_FILE=PLAN['env']['GRPO_TRAIN_FILE']))
def resolved():
 plan=layouts.apply(PLAN,ACC);a=dict(x.split('=',1) for x in plan['command'] if '=' in x)
 c=dict(model_name='gemma4-26b',batch_size=32,train_micro_batch_size=int(a['train_micro_batch_size']),rollout_micro_batch_size=16,max_prefill_predict_length=256,max_target_length=4096,
  num_batches=int(a['num_batches']),num_test_batches=0,learning_rate_schedule_steps=int(a['learning_rate_schedule_steps']),ici_fsdp_parallelism=int(a['ici_fsdp_parallelism']),
  ici_tensor_parallelism=2,ici_expert_parallelism=1,rollout_data_parallelism=1,rollout_tensor_parallelism=2,rollout_expert_parallelism=int(a['rollout_expert_parallelism']),
  async_scheduling=False,use_pathways=False,use_weight_converter=False,enable_dp_attention=True,enable_expert_parallel=True,scan_layers=False,max_num_seqs=int(a['max_num_seqs']),
  rl_offload_to_cpu=a['rl_offload_to_cpu']=='true',vllm_num_gpu_blocks_override=int(a['vllm_num_gpu_blocks_override']),enable_wandb=True,reward_exact_answer=1.,
  reward_white_space_format_match=1.,reward_exact_format_match=.1,reward_partial_format_match=0.,decode_sampling_temperature=.9,decode_sampling_top_k=50,decode_sampling_nucleus_p=.95,
  weight_dtype=a['weight_dtype'],mu_dtype=a['mu_dtype'],grad_dtype=a['grad_dtype'],dtype=a['dtype'],rl=dict(num_generations=8,num_iterations=1,grpo_beta=float(a['rl.grpo_beta'])),
  load_parameters_path=a['load_parameters_path'],base_output_directory=a['base_output_directory'],use_tokamax_splash=False,global_num_kv_heads=2,
  hf_train_files=a['hf_train_files'],dataset_name='openai/gsm8k')
 if 'ici_context_parallelism' in a:c.update(ici_context_parallelism=int(a['ici_context_parallelism']),context_parallel_strategy=a['context_parallel_strategy'],context_parallel_load_balance=False)
 for pre in ('sa_','local_sa_'):
  for suf in ('block_q','block_kv','block_kv_compute','block_q_dkv','block_kv_dkv','block_kv_dkv_compute','block_q_dq','block_kv_dq'):c[pre+suf]=int(a[pre+suf])
  c[pre+'use_fused_bwd_kernel']=False
 return c
class Layout(unittest.TestCase):
 def test_only_this_placement(self):
  self.assertEqual(list(layouts.LAYOUTS),[ACC])
  with env():self.assertEqual(layouts.current()['accelerator'],ACC)
 def test_resolved_config_passes_entry_validation(self):
  with env():entry.validate_config(resolved(),DEV,DEV,ZONE.rsplit('-',1)[0],DEV)
 def test_entry_rejects_semantic_changes(self):
  for k,v in (('weight_dtype','bfloat16'),('num_batches',233),('hf_train_files','/elsewhere.parquet'),('batch_size',16)):
   c=resolved();c[k]=v
   with env(),self.assertRaises(ValueError):entry.validate_config(c,DEV,DEV,ZONE.rsplit('-',1)[0],DEV)
  c=resolved();c['rl']['grpo_beta']=0.05
  with env(),self.assertRaises(ValueError):entry.validate_config(c,DEV,DEV,ZONE.rsplit('-',1)[0],DEV)
 def test_effective_batch_and_kv(self):
  self.assertEqual(32%L['micro'],0);self.assertTrue(layouts.kv_capacity_ok(L,L['kv_blocks']))
  self.assertEqual(entry.TOTAL_STEPS,PLAN['total_steps'])
if __name__=='__main__':unittest.main()
