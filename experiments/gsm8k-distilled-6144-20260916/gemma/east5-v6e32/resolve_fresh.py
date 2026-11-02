"""Resolve the actual smoke CLI with MaxText, without constructing a trainer."""
import hashlib,json,os,re,shlex,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
WORK=Path('/home/rebecca/gemma4-cot6144-central-runtime')

def argv_from_script(text,step):
    if type(step) is not int or step not in (0,):raise ValueError('Unsupported smoke restore phase')
    lines=text.replace('\\\n',' ').splitlines();commands=[x for x in lines if x.startswith('exec ')]
    if len(commands)!=1:raise ValueError('Expected one explicit training command')
    argv=shlex.split(commands[0])[1:]
    values={'root':str(ROOT),'work':str(WORK),'conversion':'gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2','COT_RUN_ID':os.environ['COT_RUN_ID'],'output':'gs://rebecca_east5/afterpretraining/sft-gsm8k/gemma4-cot6144-east5-v6e32-fresh/'+os.environ['COT_RUN_ID'],'WANDB_RUN_ID':'gemma4-cot6144-central-v6e16-restore-r1' if step else 'gemma4-cot6144-central-v6e16-smoke-r7'}
    def expand(value):
        result=re.sub(r'\$([A-Za-z_][A-Za-z_0-9]*)',lambda m:values[m[1]],value)
        if '$' in result or '`' in result:raise ValueError('Unresolved shell expression')
        return result
    argv=[expand(a) for a in argv]
    if argv[:3]!=[str(WORK/'venv/bin/python'),'-u',str(ROOT/'run_train.py')]:raise ValueError('Unexpected trainer entry')
    return argv[2:]

def check(config,recipe):
    expected={'allow_split_physical_axes':True,'model_name':'gemma4-26b','ici_fsdp_parallelism':16,'ici_tensor_parallelism':2,'gradient_accumulation_steps':2,'per_device_batch_size':0.5,'expansion_factor_real_data':0.5,'global_batch_size_to_load':32,'global_batch_size_to_train_on':32,'micro_batch_size_to_train_on':16,'use_tunix_gradient_accumulation':True,'steps':233,'learning_rate_schedule_steps':233,'max_target_length':6144,'packing':False,'sft_train_on_completion_only':True,'enable_data_shuffling':True,'data_shuffle_seed':42,'num_epoch':1,'enable_dropout':False,'dropout_rate':0.0,'weight_dtype':'bfloat16','mu_dtype':'bfloat16','dtype':'bfloat16','num_vocab_tiling':16,'gradient_clipping_threshold':0.0,'learning_rate':recipe['learning_rate']}
    for key,value in expected.items():
        got=getattr(config,key)
        if key.endswith('dtype'):
            import numpy as np
            got=np.dtype(got).name
        if got!=value:raise ValueError('Resolved configuration differs: '+key)
    if getattr(config, 'max_seq_token_per_tpu', None) is not None:raise ValueError('Dynamic microbatching is unsupported')
    if 32*config.per_device_batch_size*config.gradient_accumulation_steps!=recipe['global_batch_size']:raise ValueError('Expanded SFT batch differs')
    from central_checkpoint import validate_path
    validate_path(config.checkpoint_dir)

def main():
    step=int(os.environ['COT_EXPECTED_RESTORE_STEP']);assert step==0;recipe=json.loads((ROOT/'recipe.json').read_text())
    if subprocess.check_output(['git','-C',str(WORK/'maxtext'),'rev-parse','HEAD'],text=True).strip()!=recipe['maxtext_revision']:raise ValueError('MaxText revision differs')
    os.chdir(WORK/'maxtext');sys.path.insert(0,str(WORK/'maxtext/src'))
    from maxtext.trainers.post_train.sft import train_sft
    import jax
    argv=argv_from_script((ROOT/'fresh_smoke.sh').read_text(),step)
    config=train_sft.pyconfig.initialize_pydantic(argv);train_sft.validate_config(config);check(config,recipe)
    if jax.default_backend()!='tpu' or jax.device_count()!=32 or jax.process_count()!=8:raise ValueError('Exact eight-worker 32-device TPU required')
    from maxtext.utils import maxtext_utils
    physical_mesh=maxtext_utils.create_device_mesh(config,jax.devices())
    assert physical_mesh.size==32
    import numpy as np
    from jax.sharding import Mesh
    from input_sharding import form_global_array
    input_mesh=Mesh(physical_mesh,config.mesh_axes)
    probe=form_global_array(None,np.arange(8,dtype=np.int32).reshape(2,4),input_mesh)
    assert probe.shape==(16,4)
    probe.block_until_ready()
    from central_checkpoint import validate_path
    validate_path(config.checkpoint_dir)
    values=config.model_dump() if hasattr(config,'model_dump') else dict(config.get_keys())
    # Do not persist ambient credentials; they are not model configuration.
    for key in ('hf_access_token','wandb_api_key'):
        if key in values:values[key]='REDACTED' if values[key] else None
    raw=json.dumps(values,sort_keys=True,default=str).encode()
    values=json.loads(raw)  # Persist the same canonical form used for the configuration hash.
    result={'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'payload_manifest_sha256':hashlib.sha256((ROOT/'payload-manifest.json').read_bytes()).hexdigest(),'run_id':os.environ['COT_RUN_ID'],'restore_step':step,'verified_at':time.time(),'argv':argv,'resolved_config':values,'resolved_sha256':hashlib.sha256(raw).hexdigest(),'script_sha256':hashlib.sha256((ROOT/'fresh_smoke.sh').read_bytes()).hexdigest(),'state':'CONFIG_VALIDATED_NO_TRAINER_CREATED'}
    from setup_util import atomic
    atomic(ROOT/'config-preflight.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('argv','resolved_config')}))
if __name__=='__main__':main()
