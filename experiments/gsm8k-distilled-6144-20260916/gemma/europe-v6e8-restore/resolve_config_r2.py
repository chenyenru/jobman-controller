import os,json,sys,hashlib,time,subprocess
from pathlib import Path
ROOT=Path(__file__).parent;WORK=Path('/home/rebecca/gemma4-cot6144-europe-v6e8-runtime')
os.chdir(WORK/'maxtext');sys.path.insert(0,str(WORK/'maxtext/src'))
from maxtext.trainers.post_train.sft import train_sft
import jax,numpy as np,wandb
from imported_restore import verify_import
recipe=json.loads((ROOT/'recipe.json').read_text());args=json.loads((ROOT/'argv-r2.json').read_text())
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==recipe['maxtext_revision']
config=train_sft.pyconfig.initialize_pydantic([str(ROOT/'run_train.py'),*args]);train_sft.validate_config(config)
expected=dict(model_name='gemma4-26b',ici_fsdp_parallelism=8,ici_tensor_parallelism=1,gradient_accumulation_steps=4,per_device_batch_size=1,use_tunix_gradient_accumulation=True,steps=233,learning_rate_schedule_steps=233,max_target_length=6144,packing=False,sft_train_on_completion_only=True,enable_data_shuffling=True,data_shuffle_seed=42,num_epoch=1,enable_dropout=False,dropout_rate=0.,weight_dtype='bfloat16',mu_dtype='bfloat16',dtype='bfloat16',num_vocab_tiling=16,gradient_clipping_threshold=0.,learning_rate=1e-5,load_parameters_path='',convert_checkpoint_if_possible=False)
for k,v in expected.items():
 got=getattr(config,k)
 if k.endswith('dtype'):got=np.dtype(got).name
 assert got==v,(k,str(got),v)
assert getattr(config,'max_seq_token_per_tpu',None) is None
assert config.global_batch_size_to_load==32 and 8*config.per_device_batch_size*config.gradient_accumulation_steps==32
assert jax.default_backend()=='tpu' and jax.device_count()==8 and jax.process_count()==1
from central_checkpoint import validate_path
validate_path(config.checkpoint_dir)
verify_import(os.environ['COT_RESTORE_RECEIPT'])
assert wandb.Api(timeout=30).viewer is not None
values=config.model_dump()
for k in ('hf_access_token','wandb_api_key'):
 if k in values:values[k]='REDACTED' if values[k] else None
raw=json.dumps(values,sort_keys=True,default=str)
result=dict(at=time.time(),run_id=os.environ['COT_RUN_ID'],boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),resolved_config=json.loads(raw),resolved_sha256=hashlib.sha256(raw.encode()).hexdigest(),argv=args,devices=8,processes=1,auth_verified=True,state='EXACT_CONFIG_VALIDATED_NO_TRAINER_CREATED')
(ROOT/'config-preflight.json').write_text(json.dumps(result,indent=2)+'\n');print('EXACT_CONFIG_VALIDATED',flush=True)
