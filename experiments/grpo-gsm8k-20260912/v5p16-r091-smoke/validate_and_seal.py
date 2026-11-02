import ast,copy,hashlib,json,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
D=Path(__file__).resolve().parent;R=D.parent
import recovery as r
from gemma_v6e32_train_entry import validate_config
import gemma_kernel_contract as kernel
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
target=json.loads((R/'v5p16-r091-availability.json').read_text());identity=target['identity'];r.configure(identity)
r.launch.validate_node(identity,target['node'])
state=dict(identity=identity,resource_id=r.RESOURCE,run_id='validation',cloud_node_id=target['node']['id'],cloud_create_time=target['node']['createTime'])
r.launch.verify_adapter(state)
for change in ({'zone':'us-central1-b'},{'accelerator':'v6e-32'},{'generation':6}):
 try:r.validate_scope(dict(identity,**change))
 except ValueError:pass
 else:raise AssertionError('Scope accepted wrong identity')
assert r.decision({},[{'state':'SUCCEEDED'}]*2)[0]=='REVIEW_REQUIRED'
assert r.decision({},[{'state':'SUCCEEDED'}])[0]=='DISPATCHED'
for worker in range(2):
 command=r.launch.worker_command(state,worker)
 assert 'TPU_WORKER_COUNT=2' in command and 'TPU_ACCELERATOR=v5p-16' in command and 'GEMMA_V5P16_SMOKE=1' in command
 subprocess.run(['bash','-n'],input=command,text=True,check=True)
for name in ('external_entry.sh','run_nonpathways.sh'):subprocess.run(['bash','-n',str(D/name)],check=True)
for name in ('recovery.py','auto_gemma_v6e32_smoke.py','gemma_v6e32_train_entry.py','gemma_kernel_contract.py'):
 compile((D/name).read_text(),name,'exec')
old=json.loads((R/'central-v6e32-r6-validation/protocol.json').read_text())
c=copy.deepcopy(old['resolved_recipe'])
text=(D/'run_nonpathways.sh').read_text();body=text[text.index('topology_args=()'):text.index('\nif test -n "$hf_token_file";',text.index('topology_args=()'))]
command='set -eu\nconfig_name=rl_gsm8k_gemma4_26b_a4b_base_start.yml\ntotal_device_count=8\nGEMMA_V5P16_SMOKE=1\n'+body+'\nprintf "%s\\n" "train_micro_batch_size=$train_micro_batch_size" "${topology_args[@]}"\n'
lines=subprocess.run(['bash','-c',command],check=True,capture_output=True,text=True).stdout.splitlines()
for line in lines:
 key,value=line.split('=',1)
 try:value=json.loads(value)
 except json.JSONDecodeError:pass
 c[key]=value
c['load_parameters_path']=r.launch.CHECKPOINT.rsplit('/',1)[0]+'/items'
c['base_output_directory']=r.launch.OUTPUT
for key in ('run_name','wandb_run_name'):c[key]=r.JOB
c['checkpoint_dir']=r.launch.OUTPUT+'/'+r.JOB+'/checkpoints/'
c['micro_batch_size_to_train_on']=1;c['ici_parallelism'][3]=4
c['cluster']['rollout_expert_parallelism']=4
c['dataset']['train_micro_batch_size']=1
validate_config(c,8,8,'us-east5')
for key,val in [('train_micro_batch_size',2),('ici_fsdp_parallelism',16),('max_target_length',2560),('load_parameters_path','gs://rebecca_central1/wrong')]:
 try:validate_config(dict(c,**{key:val}),8,8,'us-east5')
 except ValueError:pass
 else:raise AssertionError('Bad config accepted '+key)
# Pinned inference mesh algorithm: EP4/(KV8/TP2) gives attention-DP-expert1,
# expert4 and model2. Check the actual pinned method's branch on these inputs.
source=(R/'kernel-settings-audit-20260916/sources/tpu_inference.layers.common.sharding.py').read_text()
start=source.index('            is_kv_fully_sharded_by_tp =');end=source.index('\n        else:',start)
import textwrap
ns=dict(attn_dp=1,tensor_parallelism=2,num_kv_heads_per_device_in_kv_cache=8,expert_parallelism=4)
exec(textwrap.dedent(source[start:end]),ns)
assert (ns['attn_dp_expert'],ns['expert_parallelism'])==(1,4)
mesh=dict(data=1,attn_dp=1,attn_dp_expert=1,expert=4,model=2,dcp=1,pcp=1)
rollout=copy.deepcopy(c);rollout.update(attention='vllm_rpa',prefuse_moe_weights=True,padded_base_moe_mlp_dim=1024,global_num_kv_heads=8)
hf=json.loads(Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/config.json').read_text())['text_config']
contract=kernel.validate_effective(c,rollout,hf,mesh)
assert contract['kernel_expert_shards']==8 and contract['attention_head_shards']==8
# The real legacy serialization regression (source expression) must remain fixed.
assert 'maxtext_config.get_keys()' in (D/'gemma_v6e32_train_entry.py').read_text()
protocol=copy.deepcopy(old)
protocol.update(schema_version=6,job=r.JOB,resolved_recipe=c,topology='v5p-16; two workers x four JAX devices; us-east5-a',initial_target=[r.RESOURCE,identity['tpu_name']],shapes=dict(old['shapes'],actor_reference_microbatch_sequences=8,accumulation_steps=32))
protocol['placement_policy']=dict(resource_id=r.RESOURCE,**identity)
protocol['placement_policy']['retry']='Same east5 slot/configuration, generation >=7; exact source absent and fenced LOST only; stop after known failure or observed update'
protocol['resolved_config_provenance']='Proposed topology-specific recipe from captured actual trainer config plus actual isolated shell overrides; device-derived fields updated for eight devices. Runtime revalidates and saves the actual fully resolved trainer/sampler before generation.'
protocol['checkpoint_metadata']={'uri':r.launch.CHECKPOINT,'region':'US-EAST5','commit':'verified again immediately before claim by launcher'}
protocol['kernel_audit'].update(attention_batch_shards=1,kernel_expert_shards=8)
protocol.pop('manifest_hash',None);protocol['manifest_hash']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
(D/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
m=json.loads((R/'central-v6e32-r6-validation/launch-manifest.json').read_text())
files=[]
for f in m['files']:
 p=Path(f['source']);dest=p
 if p.parent==R:
  dest=D/p.name
  if (D/p.name).exists():p=D/p.name
 files.append(dict(source=str(p),destination=str(dest),sha256=sha(p)))
validated={str(D/name):sha(D/name) for name in ('prepare.py','validate_and_seal.py','recovery.py','auto_gemma_v6e32_smoke.py','protocol.json')}
for name in ('launch_gemma_central.py','launch_qwen_pair.py'):
 validated[str(R/name)]=sha(R/name)
for name in ('board_activity_observer.py','board_cloud_reader.py'):
 p=Path('/home/rebecca/controller/four-experiments-20260905')/name;validated[str(p)]=sha(p)
manifest=dict(schema_version=3,job_id=r.JOB,experiment=r.launch.EXPERIMENT,region='us-east5',accelerator='v5p-16',workers=2,devices=8,smoke_steps=1,production=False,files=files,validated_sources=validated,retry_protocol=protocol,created_at=time.time())
(D/'launch-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
r.launch.payload()
(D/'validation.json').write_text(json.dumps(dict(checked_at=time.time(),scope_and_observer='passed',two_worker_dispatch_shell='passed',resolved_shell_configuration='passed',negative_config_regressions='passed',pinned_mesh_algorithm='passed',kernel_contract=contract,actual_tpu_smoke='pending'),indent=2)+'\n')
print('Preflight checks passed; sealed protocol',protocol['manifest_hash'])
