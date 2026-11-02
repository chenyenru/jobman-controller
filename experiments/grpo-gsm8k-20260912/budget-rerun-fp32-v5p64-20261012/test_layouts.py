import os,json,unittest
from unittest.mock import patch
import layouts
import gemma_production_entry_20260919 as entry
PLAN=json.load(open(os.path.join(os.path.dirname(__file__),'plan.json')))

def env(acc,zone):return patch.dict(os.environ,dict(TPU_ACCELERATOR=acc,TPU_ZONE=zone,GEMMA_GRPO_PRODUCTION='1',TPU_WORKER_COUNT='8'))

def config_for(acc,region='us-east5'):
 L=layouts.LAYOUTS[acc];plan=layouts.apply(PLAN,acc);args=dict(a.split('=',1) for a in plan['command'] if '=' in a)
 b='gs://'+{'us-east5':'rebecca_east5','us-central1':'rebecca_central1'}[region]+'/'
 c=dict(model_name='gemma4-26b',batch_size=32,train_micro_batch_size=L['micro'],rollout_micro_batch_size=16,max_prefill_predict_length=256,max_target_length=int(args['max_target_length']),
  num_batches=234,num_test_batches=0,learning_rate_schedule_steps=233,ici_fsdp_parallelism=L['fsdp'],ici_tensor_parallelism=2,ici_expert_parallelism=1,
  rollout_data_parallelism=1,rollout_tensor_parallelism=2,rollout_expert_parallelism=16,async_scheduling=False,use_pathways=False,use_weight_converter=False,
  enable_dp_attention=True,enable_expert_parallel=True,scan_layers=False,max_num_seqs=L['max_num_seqs'],rl_offload_to_cpu=L['offload'],vllm_num_gpu_blocks_override=L['kv_blocks'],
  enable_wandb=True,reward_exact_answer=1.,reward_white_space_format_match=1.,reward_exact_format_match=.1,reward_partial_format_match=0.,decode_sampling_temperature=.9,
  decode_sampling_top_k=50,decode_sampling_nucleus_p=.95,weight_dtype='float32',mu_dtype='float32',grad_dtype='float32',dtype='bfloat16',rl=dict(num_generations=8,num_iterations=1),
  load_parameters_path=b+'base',base_output_directory=b+'out',use_tokamax_splash=False,global_num_kv_heads=2)
 if L['context_parallel']>1:c.update(ici_context_parallelism=2,context_parallel_strategy='all_gather',context_parallel_load_balance=False)
 for pre in ('sa_','local_sa_'):
  for suf in ('block_q','block_kv','block_kv_compute','block_q_dkv','block_kv_dkv','block_kv_dkv_compute','block_q_dq','block_kv_dq'):c[pre+suf]=256
  c[pre+'use_fused_bwd_kernel']=False
 return c

class Layouts(unittest.TestCase):
 def test_placements(self):
  with env('v5p-64','us-east5-a'):self.assertEqual(layouts.current()['micro'],8)
  with env('v6e-32','us-central1-b'),self.assertRaises(RuntimeError):layouts.current()   # fp32 restart: v5p-64 only
  with env('v5p-64','us-central1-b'),self.assertRaises(RuntimeError):layouts.current()
  with env('v6e-8','europe-west4-a'),self.assertRaises(RuntimeError):layouts.current()
 def test_apply_rewrites_only_layout(self):
  for acc in layouts.LAYOUTS:
   plan=layouts.apply(PLAN,acc);keys=[a.split('=',1)[0] for a in plan['command']]
   self.assertEqual(len(keys),len(set(k for k in keys if '=' in k or True)))  # no duplicated arguments
   self.assertEqual(plan['env']['TPU_ACCELERATOR'],acc)
   other=[a for a in PLAN['command'] if a.split('=',1)[0] not in layouts.LAYOUT_KEYS]
   self.assertEqual([a for a in plan['command'] if a.split('=',1)[0] not in layouts.LAYOUT_KEYS],other)
  self.assertNotIn('ici_context_parallelism=2',plan['command'])
  self.assertNotIn('v6e-32',layouts.LAYOUTS)
 def test_fp32_master_weights_in_recipe(self):
  a=dict(x.split('=',1) for x in layouts.apply(PLAN,'v5p-64')['command'] if '=' in x)
  self.assertEqual((a['weight_dtype'],a['mu_dtype'],a['grad_dtype'],a['dtype']),('float32','float32','float32','bfloat16'))
  self.assertEqual(a['checkpoint_period'],'25');self.assertEqual(a['max_num_checkpoints_to_keep'],'2');self.assertEqual(a['max_target_length'],'4096')
 def test_kv_capacity(self):
  for acc,L in layouts.LAYOUTS.items():self.assertTrue(layouts.kv_capacity_ok(L,L['kv_blocks']),acc)
 def test_validate_config_both_layouts(self):
  with env('v5p-64','us-east5-a'):entry.validate_config(config_for('v5p-64','us-east5'),32,32,'us-east5',32)
  with env('v5p-64','us-east5-a'),self.assertRaises(ValueError):
   c=config_for('v5p-64','us-east5');c['weight_dtype']='bfloat16';entry.validate_config(c,32,32,'us-east5',32)
  with env('v5p-64','us-east5-a'),self.assertRaises(ValueError):
   c=config_for('v5p-64','us-east5');c['dtype']='float32';entry.validate_config(c,32,32,'us-east5',32)
 def test_engine_dtype_contract(self):
  import gemma_production_kernel_contract as kc
  self.assertEqual(kc.validate_backend(1,'torch.bfloat16','raw_logprobs',engine_dtype='torch.bfloat16')['engine_dtype'],'bfloat16')
  with self.assertRaises(ValueError):kc.validate_backend(1,'torch.bfloat16','raw_logprobs',engine_dtype='torch.float32')   # weight_dtype leaking into vLLM
  with self.assertRaises(ValueError):kc.validate_backend(1,'torch.float32','raw_logprobs',engine_dtype='torch.bfloat16')
 def test_grad_accumulation(self):
  self.assertEqual(layouts.grad_accumulation(layouts.LAYOUTS['v5p-64']),4)

if __name__=='__main__':unittest.main()
