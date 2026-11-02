"""Resolve the actual smoke CLI with MaxText, without constructing a trainer."""
import hashlib,json,os,re,shlex,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
WORK=Path('/home/rebecca/gemma4-cot6144-runtime')

def argv_from_script(text,step):
    if type(step) is not int or step not in (0,1):raise ValueError('Unsupported smoke restore phase')
    lines=text.replace('\\\n',' ').splitlines();commands=[x for x in lines if x.startswith('exec ')]
    if len(commands)!=1:raise ValueError('Expected one explicit training command')
    argv=shlex.split(commands[0])[1:]
    values={'root':str(ROOT),'work':str(WORK),'conversion':'gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2','output':str(WORK/'local-checkpoints')+('/restore-step1' if step else ''),'WANDB_RUN_ID':'gemma4-cot6144-restore1-20260917' if step else 'gemma4-cot6144-smoke-20260916'}
    def expand(value):
        result=re.sub(r'\$([A-Za-z_][A-Za-z_0-9]*)',lambda m:values[m[1]],value)
        if '$' in result or '`' in result:raise ValueError('Unresolved shell expression')
        return result
    argv=[expand(a) for a in argv]
    if argv[:3]!=[str(WORK/'venv/bin/python'),'-u',str(ROOT/'run_train.py')]:raise ValueError('Unexpected trainer entry')
    return argv[2:]

def check(config,recipe):
    expected={'model_name':'gemma4-26b','ici_fsdp_parallelism':8,'ici_tensor_parallelism':1,'gradient_accumulation_steps':4,'per_device_batch_size':1,'steps':233,'learning_rate_schedule_steps':233,'max_target_length':6144,'packing':False,'sft_train_on_completion_only':True,'enable_data_shuffling':True,'data_shuffle_seed':42,'num_epoch':1,'enable_dropout':False,'dropout_rate':0.0,'weight_dtype':'bfloat16','mu_dtype':'bfloat16','dtype':'bfloat16','num_vocab_tiling':16,'gradient_clipping_threshold':0.0,'learning_rate':recipe['learning_rate']}
    for key,value in expected.items():
        got=getattr(config,key)
        if key.endswith('dtype'):got=str(got)
        if got!=value:raise ValueError('Resolved configuration differs: '+key)
    if config.max_seq_token_per_tpu is not None:raise ValueError('Dynamic microbatching is unsupported')
    if 8*config.per_device_batch_size*config.gradient_accumulation_steps!=recipe['global_batch_size']:raise ValueError('Expanded SFT batch differs')
    if str(config.checkpoint_dir).startswith('gs://'):raise ValueError('Local checkpoint staging required')

def main():
    step=int(os.environ.get('COT_EXPECTED_RESTORE_STEP','0'));recipe=json.loads((ROOT/'recipe.json').read_text())
    if subprocess.check_output(['git','-C',str(WORK/'maxtext'),'rev-parse','HEAD'],text=True).strip()!=recipe['maxtext_revision']:raise ValueError('MaxText revision differs')
    os.chdir(WORK/'maxtext');sys.path.insert(0,str(WORK/'maxtext/src'))
    from maxtext.trainers.post_train.sft import train_sft
    import jax
    argv=argv_from_script((ROOT/'smoke_v6e8.sh').read_text(),step)
    config=train_sft.pyconfig.initialize_pydantic(argv);train_sft.validate_config(config);check(config,recipe)
    if jax.default_backend()!='tpu' or jax.device_count()!=8 or jax.process_count()!=1:raise ValueError('Exact one-worker eight-device TPU required')
    values=config.model_dump() if hasattr(config,'model_dump') else dict(config.get_keys())
    # Do not persist ambient credentials; they are not model configuration.
    for key in ('hf_access_token','wandb_api_key'):
        if key in values:values[key]='REDACTED' if values[key] else None
    raw=json.dumps(values,sort_keys=True,default=str).encode()
    result={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'payload_manifest_sha256':hashlib.sha256((ROOT/'payload-manifest.json').read_bytes()).hexdigest(),'run_id':os.environ['COT_RUN_ID'],'restore_step':step,'verified_at':time.time(),'argv':argv,'resolved_config':values,'resolved_sha256':hashlib.sha256(raw).hexdigest(),'script_sha256':hashlib.sha256((ROOT/'smoke_v6e8.sh').read_bytes()).hexdigest(),'state':'CONFIG_VALIDATED_NO_TRAINER_CREATED'}
    from checkpoint_lifecycle import atomic
    atomic(ROOT/'config-preflight.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('argv','resolved_config')}))
if __name__=='__main__':main()
