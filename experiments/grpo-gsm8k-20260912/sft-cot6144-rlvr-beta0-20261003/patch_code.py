"""Adapt a copy of the fp32 stop-turn GRPO adapter to one SFT-start beta=0 run on one exact TPU.

Recipe is unchanged except: init checkpoint, train data restricted to rows unseen in SFT (hf_train_files),
num_batches/schedule = one pass over those rows, grpo_beta 0. Hardware mapping adds v5p-32 (4 hosts).
"""
import re,sys
from pathlib import Path
D=Path(sys.argv[1])
def sub(path,old,new,count=1):
    p=D/path;t=p.read_text()
    n=t.count(old)
    assert n==count if count else n>0,(path,old[:80],n)
    p.write_text(t.replace(old,new))

(D/'layouts.py').write_text('''"""Per-TPU layouts for the SFT-start beta=0 Gemma GRPO runs (one exact TPU per run, see plan.json).

The recipe (batch 32 x 8 generations, rewards, sampling, lr, 4096 total tokens, stop tokens, fp32 master
weights) is identical on every layout; only how it is mapped onto the hardware differs.
"""
import json
import os
from pathlib import Path

TOTAL_TOKENS = 4096
PROMPT_TOKENS = 256
ALL_LAYOUTS = {
    # Proven by the fp32 stop-turn run (5.7 min/step, FSDP16xTP2, offload=True).
    'v5p-64': dict(zones=('us-east5-a',), workers=8, micro=8, fsdp=16, context_parallel=1, max_num_seqs=16,
                   offload=True, kv_blocks=640, long_context_cache=False),
    # Same mapping on half the chips: FSDP8xTP2, rollout EP8xTP2. fp32 state ~26 GiB/chip; memory fit unverified.
    'v5p-32': dict(zones=('us-east5-a',), workers=4, micro=8, fsdp=8, context_parallel=1, max_num_seqs=16,
                   offload=True, kv_blocks=640, long_context_cache=False),
}
_PLAN = json.loads((Path(__file__).parent / 'plan.json').read_text())
LAYOUTS = {_PLAN['capacity_policy']['accelerator']: ALL_LAYOUTS[_PLAN['capacity_policy']['accelerator']]}
LAYOUT_KEYS = ('train_micro_batch_size', 'ici_fsdp_parallelism', 'ici_context_parallelism', 'context_parallel_strategy',
               'context_parallel_load_balance', 'max_num_seqs', 'rl_offload_to_cpu', 'vllm_num_gpu_blocks_override',
               'rollout_expert_parallelism')


def devices(layout):
    return layout['workers'] * 4


def current():
    """The layout for this process's TPU; refuses any other placement."""
    accelerator, zone = os.environ.get('TPU_ACCELERATOR'), os.environ.get('TPU_ZONE')
    layout = LAYOUTS.get(accelerator)
    if (layout is None or zone not in layout['zones'] or os.environ.get('GEMMA_GRPO_PRODUCTION') != '1'
            or os.environ.get('TPU_WORKER_COUNT') != str(layout['workers'])):
        raise RuntimeError('Unsupported production placement: %s in %s' % (accelerator, zone))
    return dict(layout, accelerator=accelerator)


def grad_accumulation(layout):
    return 32 // layout['micro']


def command_args(layout):
    args = ['train_micro_batch_size=%d' % layout['micro'], 'ici_fsdp_parallelism=%d' % layout['fsdp'],
            'max_num_seqs=%d' % layout['max_num_seqs'], 'rl_offload_to_cpu=%s' % str(layout['offload']).lower(),
            'vllm_num_gpu_blocks_override=%d' % layout['kv_blocks'], 'rollout_expert_parallelism=%d' % (devices(layout) // 2)]
    if layout['context_parallel'] > 1:
        args += ['ici_context_parallelism=%d' % layout['context_parallel'], 'context_parallel_strategy=all_gather',
                 'context_parallel_load_balance=false']
    return args


def apply(plan, accelerator):
    """Rewrite a resolved plan's hardware mapping for the TPU it will run on."""
    layout = LAYOUTS[accelerator]
    command = [a for a in plan['command'] if a.split('=', 1)[0] not in LAYOUT_KEYS]
    plan = dict(plan, command=command + command_args(layout),
                env=dict(plan['env'], TPU_ACCELERATOR=accelerator, TPU_WORKER_COUNT=str(layout['workers'])))
    plan['layout'] = accelerator
    return plan


def kv_capacity_ok(layout, blocks, block_tokens=128, buffer=PROMPT_TOKENS):
    groups = 4 if layout['long_context_cache'] else 1
    return blocks * block_tokens >= groups * layout['max_num_seqs'] * (TOTAL_TOKENS + buffer)
''')

E='gemma_production_entry_20260919.py'
sub(E,'"""233-update Gemma RLVR on eight hosts (v5p-64 or v6e-32, see layouts.py): base recipe with rollouts stopped at the end of the model turn, 4096 context."""',
    '"""SFT-start beta=0 Gemma RLVR (one pass over the SFT-unseen GSM8K train rows; v5p-64 or v5p-32, see layouts.py): fp32 stop-turn recipe, 4096 context."""\nimport os as _os\nTOTAL_STEPS=int(_os.environ[\'GRPO_TOTAL_STEPS\'])')
sub(E,'def validate_config(config, training_devices, sampling_devices, region="us-east5", devices=32, layout=None):\n    import layouts\n    layout=layout or layouts.current()\n    if devices!=32:raise ValueError("Unsupported topology")',
    'def validate_config(config, training_devices, sampling_devices, region="us-east5", devices=None, layout=None):\n    import layouts\n    layout=layout or layouts.current()\n    if devices is None:devices=layouts.devices(layout)\n    if devices!=layouts.devices(layout):raise ValueError("Unsupported topology")')
sub(E,'num_batches=233, num_test_batches=0, learning_rate_schedule_steps=233,','num_batches=TOTAL_STEPS, num_test_batches=0, learning_rate_schedule_steps=TOTAL_STEPS,')
sub(E,"    if config['rl']['num_iterations'] != 1:\n        raise ValueError('Exactly one GRPO iteration required')",
    "    if config['rl']['num_iterations'] != 1:\n        raise ValueError('Exactly one GRPO iteration required')\n    if config['rl'].get('grpo_beta') != 0.0:\n        raise ValueError('This run requires KL beta = 0')\n    if config.get('hf_train_files') != os.environ['GRPO_TRAIN_FILE'] or config.get('dataset_name') != 'openai/gsm8k':\n        raise ValueError('Train data must be the SFT-unseen GSM8K parquet')")
sub(E,"def main(devices=32):\n    import layouts\n    layout = layouts.current()\n    if devices != 32 or os.environ.get('GEMMA_GRPO_HOST_OPTIMIZER','0')!='0':",
    "def main():\n    import layouts\n    layout = layouts.current()\n    devices = layouts.devices(layout)\n    if os.environ.get('GEMMA_GRPO_HOST_OPTIMIZER','0')!='0':")
sub(E,"assert jax.process_count()==8 and jax.device_count()==32 and jax.local_device_count()==4","assert jax.process_count()==layout['workers'] and jax.device_count()==devices and jax.local_device_count()==4")
sub(E,"os.environ['GRPO_RUN_ID'], os.environ['TPU_ZONE'], 233)","os.environ['GRPO_RUN_ID'], os.environ['TPU_ZONE'], TOTAL_STEPS)")
sub(E,"hp['total_steps']=233","hp['total_steps']=TOTAL_STEPS")
sub(E,"'model_name','load_parameters_path','dataset_name','train_split','data_shuffle_seed']","'model_name','load_parameters_path','dataset_name','train_split','data_shuffle_seed','hf_train_files']")
sub(E,"total_optimizer_steps=233,","total_optimizer_steps=TOTAL_STEPS,")
sub(E,"    main(devices=32)","    main()")
assert '233' not in (D/E).read_text()

C='controller.py'
sub(C,'"""Idle-only eight-host production launcher; resume the same checkpoint root after preemption."""','"""Idle-only launcher for one SFT-start beta=0 GRPO run on one exact TPU; resume the same checkpoint root after preemption."""')
sub(C,"SHARD='gsm8k-grpo-stopturn4096-fp32'\nsys.path.insert(0,str(P))\nimport layouts",
    "SHARD=PLAN['shard_id'];TOTAL=int(PLAN['total_steps']);TPU=PLAN['capacity_policy']['tpu_name']\nsys.path.insert(0,str(P))\nimport layouts\nW=layouts.LAYOUTS[PLAN['capacity_policy']['accelerator']]['workers']")
sub(C,"_known_host_aliases(n,8,","_known_host_aliases(n,W,",count=3)
sub(C,"max_workers=8) as ex:return list(ex.map(fn,range(8)))","max_workers=W) as ex:return list(ex.map(fn,range(W)))")
sub(C,"'Exact all-eight-worker idle evidence before user-requested Gemma RLVR placement'","'Exact all-worker idle evidence before user-requested SFT-start Gemma RLVR placement on '+TPU")
sub(C,"DB.set_experiment_lifecycle(E,'ACTIVE',note='End-of-turn 4096 fp32-master-weight fresh start on '+n['acceleratorType']+'; batch32, bf16 compute, base recipe; '+str(P/'plan.json'))",
    "DB.set_experiment_lifecycle(E,'ACTIVE',note='SFT-start beta=0 fp32 stop-turn GRPO on '+TPU+'; '+str(P/'plan.json'))")
sub(C,"'--total-steps','233'","'--total-steps',str(q['total'])")
sub(C,"run=c['run_id'],wandb_key=wandb_key)))","run=c['run_id'],wandb_key=wandb_key,total=TOTAL)))")
sub(C,"total_steps=233,wandb_project","total_steps=TOTAL,wandb_project")
sub(C,"total_steps=233,wandb_url","total_steps=TOTAL,wandb_url")
sub(C,"if step>=233 and","if step>=TOTAL and")
sub(C,"+'/actor/233'","+'/actor/"+"'+str(TOTAL)+'"+"'")
sub(C,"optimizer_step=233,restore_verified","optimizer_step='+str(TOTAL)+',restore_verified")
sub(C,"note='All eight workers reached233 and committed full-state final checkpoint verified; '","note='All workers reached '+str(TOTAL)+' and committed full-state final checkpoint verified; '")
sub(C,"GUARD=controller_guard.Guard(P,'gemma-grpo-stopturn4096-fp32.service',required=['plan.json', 'publish_checkpoint.py', 'recipe-files.json', 'layouts.py', 'gemma_production_entry_20260919.py', 'gemma_shard_input_fix.py', 'deployment.tar',",
    "GUARD=controller_guard.Guard(P,PLAN['controller_unit'],required=['plan.json', 'publish_checkpoint.py', 'recipe-files.json', 'layouts.py', 'gemma_production_entry_20260919.py', 'gemma_shard_input_fix.py', 'deployment.tar', 'data/train.parquet',")
sub(C,"and len(n.get('networkEndpoints',[]))==8]   # user-designated nodes report no health field",
    "and len(n.get('networkEndpoints',[]))==W and n['name'].split('/')[-1]==TPU]   # only the user-selected TPU")
sub(C,"'gemma_rollout_audit.py','layouts.py']","'gemma_rollout_audit.py','layouts.py','data/train.parquet']")
sub(C,"# 2026-10-01: fresh fp32 run starts with a zero failure counter (state reset; guard restart 2)","")
t=(D/C).read_text();assert '233' not in t and ',8,' not in t,[l for l in t.splitlines() if '233' in l]
sub('publish_checkpoint.py',"REPO=='dureduck/gemma4-26b-a4b-gsm8k-grpo-stopturn4096-fp32-20261001'","REPO=='dureduck/'+json.loads((R/'plan.json').read_text())['experiment_id']")
print('patched',D)
