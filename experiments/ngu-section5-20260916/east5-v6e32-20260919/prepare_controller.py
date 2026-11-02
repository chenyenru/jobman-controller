import json,sys,shutil,time,hashlib,yaml
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
R=Path(__file__).parent;S=R.parent/'east5-v5p32-20260919'
for n in ['ops.py','common.py','agent.py','broker.py','generate.py','update.py','objective.py','setup_all.py','stage_setup.py','stage_workload.py','launch.py','monitor.py','inspect_run.py','hf_publish.py','test_multihost.py']:
 if not (R/n).exists():shutil.copy2(S/n,R/n)
name='rebecca-jobman-us-east5-v6e32-five-2026-r0f98087fd1ad91de940e';rid='us-east5-v6e32-five-20260914:2';eid='qwen3-4b-base-deepscaler-sync-grpo-20260917'
p=R/'ops.py';s=p.read_text().replace("RID='east5-v5p32-extra-20260915:0'","RID='"+rid+"'").replace("NAME='rebecca-jobman-east5-v5p32-extra-202609-re075e617e21c8f310b55'","NAME='"+name+"'").replace('_known_host_aliases(n,4,','_known_host_aliases(n,8,');p.write_text(s)
for n in ['setup_all.py','stage_workload.py','launch.py','monitor.py','inspect_run.py']:
 p=R/n;s=p.read_text().replace('max_workers=4','max_workers=8').replace('range(4)','range(8)').replace("'workers':4","'workers':8");p.write_text(s)
p=R/'update.py';s=p.read_text().replace('num_processes=4','num_processes=8').replace('len(jax.devices())==16 and jax.process_count()==4','len(jax.devices())==32 and jax.process_count()==8').replace("groups=[batch['group'],api('/batch/'+str(worker+4))['group']]","groups=[batch['group']]").replace('.reshape(4,3)','.reshape(8,3)');p.write_text(s)
p=R/'broker.py';s=p.read_text().replace('len(current)==4','len(current)==8').replace('len(ready)!=4','len(ready)!=8').replace('all four agents','all eight agents').replace('v5p32','v6e32')
s=s.replace("   with (R/'hf-publish.log').open('ab') as log:hf_process=subprocess.Popen([str(T/'venv/bin/python'),str(R/'hf_publish.py'),str(step+1)],stdout=log,stderr=subprocess.STDOUT)","   try:\n    with (R/('hf-publish-'+claim['run_id']+'.log')).open('ab') as log:hf_process=subprocess.Popen([str(T/'venv/bin/python'),str(R/'hf_publish.py'),str(step+1)],stdout=log,stderr=subprocess.STDOUT)\n   except OSError as exc:save(R/'hf-error.json',dict(step=step+1,error=str(exc),at=time.time()))")
p.write_text(s)
p=R/'hf_publish.py';p.write_text(p.read_text().replace("zone=='us-east5-a'","zone=='us-east5-b'"))
p=R/'stage_setup.py';p.write_text(p.read_text().replace('ngu-qwen-v5p32-setup-','ngu-qwen-v6e32-setup-'))
protocol=json.loads((S/'protocol.json').read_text());protocol['trainer'].update(ici_data_parallelism=8,ici_fsdp_parallelism=1,ici_tensor_parallelism=4,per_device_batch_size=0.25)
protocol['placement']={'accelerator':'v6e-32','workers':8,'devices':32,'region':'us-east5','actor_data_parallelism':8,'actor_tensor_parallelism':4,'groups_per_worker':1,'effective_completions_per_update':128}
protocol['checkpoint_policy']={'recovery_tier':'shared regional GCS bucket fallback; boot disks are not durable','save_every_optimizer_steps':1,'hf_upload_every_optimizer_steps':5,'final_upload':True,'max_lost_progress_target_minutes':15,'hf_repo':'dureduck/'+eid,'retention':'retain all unverified and pinned; cleanup only after classification review'}
protocol['parent_protocol_hash']=protocol.pop('protocol_hash');protocol['protocol_hash']=hashlib.sha256(json.dumps(protocol,sort_keys=True,separators=(',',':')).encode()).hexdigest();(R/'protocol.json').write_text(json.dumps(protocol,indent=2))
db=Database();store=ExternalRuns(db)
with request_lock(db.root):
 if not (R/'claim.json').exists():
  identity=db.resource_observation_identity(rid);assert identity['tpu_name']==name
  claim=store.claim(eid,'sync-grpo',rid,expected_tpu_name=name)
  node=json.load(open('/tmp/deepscaler-new-node.json'))
  claim.update(identity=identity,node_id=str(node['id']),coordinator=node['networkEndpoints'][0]['ipAddress'])
  (R/'claim.json').write_text(json.dumps(claim))
 else:claim=json.loads((R/'claim.json').read_text());identity=claim['identity']
 path=default_registry_path(db);raw=path.read_text();reg=yaml.safe_load(raw)
 if not (R/'registry-before.yaml').exists():(R/'registry-before.yaml').write_text(raw)
 for e in reg['experiments']:
  if e['id']==eid:
   e['assigned_resource_ids']=[rid];e['compatible_accelerators']=sorted(set(e.get('compatible_accelerators',[]))|{'v6e-32'});e['allowed_regions']=sorted(set(e.get('allowed_regions',[]))|{'us-east5'});e.setdefault('artifact_buckets',{})['us-east5']=['rebecca_east5']
  else:e['assigned_resource_ids']=[x for x in e.get('assigned_resource_ids',[]) if x!=rid]
 BoardRegistry.model_validate(reg);tmp=path.with_suffix('.launch.tmp');tmp.write_text(yaml.safe_dump(reg,sort_keys=False));tmp.replace(path)
 detail=dict(phase='STAGING_RUNTIME',restore_step=25,workers=8,devices=32,root=str(R),protocol_hash=protocol['protocol_hash'],checkpoint_policy=protocol['checkpoint_policy'],tracking=dict(schema_version=1,root=str(R),workers=8,total_steps=1000,resource_id=rid,identity=identity,log='worker.log',status='worker-status.json',adapter='sync-grpo-multihost'))
 store.observe(claim['claim_token'],'RUNNING',detail=json.dumps(detail))
(R/'monitor-state.json').write_text(json.dumps(dict(launch_attempt=1,last_progress_step=25,failures=1,handled_failure=None,reason='Carry forward prior failure count; checkpoint publisher log permissions fixed')))
print('Prepared continuation',claim['run_id'],rid,flush=True)
