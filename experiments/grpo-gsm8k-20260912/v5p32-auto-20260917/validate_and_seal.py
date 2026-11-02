import ast,copy,hashlib,json,subprocess,sys,time,textwrap
from pathlib import Path
D=Path(sys.argv[1]);R=D.parent;sys.path.insert(0,str(D))
import recovery as r
from gemma_v6e32_train_entry import validate_config
import gemma_kernel_contract as kernel
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
target=json.loads((D/'target.json').read_text());identity=target['identity'];w=target['workers'];n=target['devices'];fs=target['fsdp'];micro=target['micro'];ad=target['attention_batch_shards'];size=int(identity['accelerator'].split('-')[1])
r.configure(identity);r.launch.validate_node(identity,target['node'])
state=dict(identity=identity,resource_id=r.RESOURCE,run_id='validation',cloud_node_id=target['node']['id'],cloud_create_time=target['node']['createTime'])
r.launch.verify_adapter(state)
for change in ({'zone':'us-central1-b'},{'accelerator':'v6e-32'},{'generation':7},{'config_hash':'wrong'}):
 try:r.validate_scope(dict(identity,**change))
 except ValueError:pass
 else:raise AssertionError('Scope accepted wrong identity')
assert r.decision({},[{'state':'SUCCEEDED'}]*w)[0]=='REVIEW_REQUIRED'
assert r.decision({},[{'state':'SUCCEEDED'}]*(w-1))[0]=='DISPATCHED'
for worker in range(w):
 command=r.launch.worker_command(state,worker)
 assert f'TPU_WORKER_COUNT={w}' in command and f'TPU_ACCELERATOR=v5p-{size}' in command and f'GEMMA_V5P{size}_AUTO_SMOKE=1' in command
 subprocess.run(['bash','-n'],input=command,text=True,check=True)
for p in D.glob('*.sh'):subprocess.run(['bash','-n',str(p)],check=True)
for p in D.glob('*.py'):compile(p.read_text(),str(p),'exec')
old=json.loads((R/'v5p16-r091-smoke/protocol.json').read_text());c=copy.deepcopy(old['resolved_recipe'])
shell=(D/'run_nonpathways.sh').read_text();body=shell[shell.index('topology_args=()'):shell.index('\nif test -n "$hf_token_file";',shell.index('topology_args=()'))]
command=f'set -eu\nconfig_name=rl_gsm8k_gemma4_26b_a4b_base_start.yml\ntotal_device_count={n}\nGEMMA_V5P{size}_AUTO_SMOKE=1\n'+body+'\nprintf "%s\\n" "train_micro_batch_size=$train_micro_batch_size" "${topology_args[@]}"\n'
for line in subprocess.run(['bash','-c',command],check=True,capture_output=True,text=True).stdout.splitlines():
 key,value=line.split('=',1)
 try:value=json.loads(value)
 except json.JSONDecodeError:pass
 c[key]=value
c['load_parameters_path']=r.launch.CHECKPOINT.rsplit('/',1)[0]+'/items';c['base_output_directory']=r.launch.OUTPUT
for key in ('run_name','wandb_run_name'):c[key]=r.JOB
c['checkpoint_dir']=r.launch.OUTPUT+'/'+r.JOB+'/checkpoints/'
c['micro_batch_size_to_train_on']=micro;c['ici_parallelism'][3]=fs;c['cluster']['rollout_expert_parallelism']=fs;c['dataset']['train_micro_batch_size']=micro
validate_config(c,n,n,'us-east5')
for key,val in [('train_micro_batch_size',micro+1),('ici_fsdp_parallelism',fs*2),('max_target_length',2560),('load_parameters_path','gs://rebecca_central1/wrong')]:
 try:validate_config(dict(c,**{key:val}),n,n,'us-east5')
 except ValueError:pass
 else:raise AssertionError('Bad config accepted '+key)
source=(R/'kernel-settings-audit-20260916/sources/tpu_inference.layers.common.sharding.py').read_text();start=source.index('            is_kv_fully_sharded_by_tp =');end=source.index('\n        else:',start)
ns=dict(attn_dp=1,tensor_parallelism=2,num_kv_heads_per_device_in_kv_cache=8,expert_parallelism=fs)
exec(textwrap.dedent(source[start:end]),ns);assert (ns['attn_dp_expert'],ns['expert_parallelism'])==(ad,4)
mesh=dict(data=1,attn_dp=1,attn_dp_expert=ad,expert=4,model=2,dcp=1,pcp=1)
rollout=copy.deepcopy(c);rollout.update(attention='vllm_rpa',prefuse_moe_weights=True,padded_base_moe_mlp_dim=1024,global_num_kv_heads=8)
hf=json.loads(Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/config.json').read_text())['text_config']
contract=kernel.validate_effective(c,rollout,hf,mesh);assert contract['kernel_expert_shards']==n
assert 'maxtext_config.get_keys()' in (D/'gemma_v6e32_train_entry.py').read_text()
protocol=copy.deepcopy(old);protocol.update(schema_version=7,job=r.JOB,resolved_recipe=c,topology=f'v5p-{size}; {w} workers x four JAX devices; us-east5-a',initial_target=[r.RESOURCE,identity['tpu_name']],shapes=dict(old['shapes'],actor_reference_microbatch_sequences=micro*8,accumulation_steps=32//micro))
protocol['placement_policy']=dict(resource_id=r.RESOURCE,**identity,retry='Authorized east5 v5p32/64 slots only; one shared logical placement; retry step zero only after exact source absent and prior claim LOST, with no recorded update or runtime failure')
protocol['resolved_config_provenance']='Proposed recipe derived from captured trainer plus actual isolated CLI shell overrides; runtime saves and validates fully resolved trainer, sampler and kernel config before generation.'
protocol['kernel_audit'].update(attention_batch_shards=ad,kernel_expert_shards=n)
protocol['regression_checklist']=['pinned_host/device transfer ordering','EP global gate/up packing and 704->1024 padding','actor-equivalent FP32 routing','global KV repetition','single rollout scheduler','actor/reference/rollout expanded batch divisibility','attention backward 256-token tiles','v5p VMEM cap 65472 KiB','legacy config get_keys serialization','all-worker tracked logs and exact physical identity','no step-zero recovery after an observed optimizer update','text/reward and before/after parity review']
protocol.pop('manifest_hash',None);protocol['manifest_hash']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest();(D/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
m=json.loads((R/'v5p16-r091-smoke/launch-manifest.json').read_text());files=[]
for f in m['files']:
 p=Path(f['source']);dest=Path(f['destination'])
 if p.parent==R/'v5p16-r091-smoke':p=D/p.name
 if dest.parent==R/'v5p16-r091-smoke':dest=D/dest.name
 # Unchanged files must still match their previous validated hash.
 if p==Path(f['source']):assert sha(p)==f['sha256'],str(p)
 files.append(dict(source=str(p),destination=str(dest),sha256=sha(p)))
validated={str(p):sha(p) for p in [D/'recovery.py',D/'auto_gemma_v6e32_smoke.py',D/'target.json',D/'protocol.json',D/'validate_and_seal.py',R/'launch_gemma_central.py',R/'launch_qwen_pair.py',Path('/home/rebecca/controller/four-experiments-20260905/board_activity_observer.py'),Path('/home/rebecca/controller/four-experiments-20260905/board_cloud_reader.py')]}
manifest=dict(schema_version=3,job_id=r.JOB,experiment=r.launch.EXPERIMENT,region='us-east5',accelerator=f'v5p-{size}',workers=w,devices=n,smoke_steps=1,production=False,files=files,validated_sources=validated,retry_protocol=protocol,created_at=time.time())
(D/'launch-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');r.launch.payload()
(D/'validation.json').write_text(json.dumps(dict(checked_at=time.time(),scope_and_observer='passed',worker_dispatch_shell='passed',resolved_shell_configuration='passed',negative_config_regressions='passed',pinned_mesh_algorithm='passed',kernel_contract=contract,actual_tpu_smoke='pending'),indent=2)+'\n')
print('PASS preflight',size,protocol['manifest_hash'])
