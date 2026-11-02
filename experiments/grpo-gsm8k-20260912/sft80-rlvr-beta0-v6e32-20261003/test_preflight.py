"""Registration preflight for one SFT-start beta=0 GRPO run directory (run with pytest from that directory)."""
import hashlib,json,os,py_compile,subprocess
from pathlib import Path
P=Path(__file__).parent;PLAN=json.loads((P/'plan.json').read_text())
REQUIRED=['plan.json','publish_checkpoint.py','recipe-files.json','layouts.py','gemma_production_entry_20260919.py','gemma_shard_input_fix.py',
          'data/train.parquet','prepare_and_run.sh','exec_plan.py','materialize.py','tracked_entry.py','regional_restore.py','source.tar.gz',
          '../regional_plan.py','../regional_restore.py','../tpu_inference-0.0.0.post2.tar.gz','../runtime_patch.py','../host_offload.py','../memory_diagnostic.py']
def test_required_files():
    assert [r for r in REQUIRED if not (P/r).exists()]==[]
def test_entry_hash_and_paths():
    assert hashlib.sha256((P/'gemma_production_entry_20260919.py').read_bytes()).hexdigest()==PLAN['entry_sha256']
    assert PLAN['command'][2]==str(P/'gemma_production_entry_20260919.py')
    assert 'stopturn4096-fp32' not in (P/'prepare_and_run.sh').read_text()+(P/'controller.py').read_text()
def test_recipe_overrides():
    c=dict(a.split('=',1) for a in PLAN['command'][3:] if '=' in a)
    n=PLAN['total_steps']
    assert c['num_batches']==c['learning_rate_schedule_steps']==str(n)==PLAN['env']['GRPO_TOTAL_STEPS']
    assert c['rl.grpo_beta']=='0.0' and c['hf_train_files']==PLAN['env']['GRPO_TRAIN_FILE']==str(P/'data/train.parquet')
    assert c['load_parameters_path'].startswith('gs://rebecca_east5/') and c['load_parameters_path'].endswith('/model_params')
    assert c['base_output_directory'].startswith('gs://rebecca_east5/') and PLAN['env']['TPU_ZONE']==PLAN['capacity_policy']['zone'] and PLAN['env']['TPU_ZONE'].startswith('us-east5-')
    assert c['weight_dtype']==c['mu_dtype']==c['grad_dtype']=='float32' and c['batch_size']=='32' and c['rl.num_generations']=='8'
    assert hashlib.sha256((P/'data/train.parquet').read_bytes()).hexdigest()==PLAN['data']['sha256']
    assert PLAN['data']['used_rows']==32*n<=PLAN['data']['rows']
def test_layout_resolves():
    env=dict(os.environ,TPU_ACCELERATOR=PLAN['capacity_policy']['accelerator'],TPU_ZONE=PLAN['env']['TPU_ZONE'],GEMMA_GRPO_PRODUCTION='1',TPU_WORKER_COUNT=PLAN['env']['TPU_WORKER_COUNT'])
    out=subprocess.run(['python3','-c','import layouts,json;l=layouts.current();print(json.dumps([layouts.devices(l),layouts.command_args(l),layouts.kv_capacity_ok(l,l["kv_blocks"])]))'],cwd=P,env=env,capture_output=True,text=True,check=True).stdout
    devices,args,kv=json.loads(out)
    assert devices==int(PLAN['env']['TPU_WORKER_COUNT'])*4 and kv and 'rollout_expert_parallelism=%d'%(devices//2) in args
def test_sources_compile():
    for f in ('controller.py','gemma_production_entry_20260919.py','layouts.py','exec_plan.py'):py_compile.compile(str(P/f),doraise=True)
