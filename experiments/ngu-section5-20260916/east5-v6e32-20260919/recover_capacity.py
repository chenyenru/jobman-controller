
import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
"""Resume this experiment on the READY+idle replacement of its existing slot."""
from ops import *
from jobman.external import ExternalRuns
from google.cloud import storage
from concurrent.futures import ThreadPoolExecutor
import fcntl,hashlib,os
from checkpoint_policy import next_bucket_step
lock=(ROOT/'capacity-recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=json.loads((ROOT/'claim.json').read_text());db=Database();store=ExternalRuns(db)
row=next(r for r in store.rows(EID) if r['run_id']==old['run_id']);assert row['state']=='LOST','Prior placement not confirmed lost'
state=json.loads((ROOT/'monitor-state.json').read_text())
restored_step=json.loads((ROOT/'imported.json').read_text())['step']
capacity_interrupted=any(x.get('run_id')==old['run_id'] for x in state.get('confirmed_capacity_interruptions',[]))
if not capacity_interrupted and state['last_progress_step']<=restored_step and state.get('counted_capacity_loss_run_id')!=old['run_id']:
 state['failures']+=1;state['counted_capacity_loss_run_id']=old['run_id']
 (ROOT/'monitor-state.json').write_text(json.dumps(state,indent=2))
if len(sys.argv)>1:
 target=json.loads(Path(sys.argv[1]).read_text());RID=target['resource_id']
 identity=store.resolve_resources([RID]).get(RID)
 assert identity==target['expected_identity'],'Selected resource identity changed after dispatch'
else:identity=store.resolve_resources([RID]).get(RID)
assert identity and identity!=old['identity'],'Prior placement is not a recovery destination'
from topology import topology
layout=topology(identity['accelerator']);WORKERS=layout['workers']
assert identity['zone'] in {'us-east5-a','us-east5-b','europe-west4-a','us-central1-b'}
destination_bucket={'us-east5-a':'rebecca_east5','us-east5-b':'rebecca_east5','europe-west4-a':'rebecca_europe_west4','us-central1-b':'rebecca_central1'}[identity['zone']]
try:node=ExactTpuReader().describe(identity)
except ValueError as error:
 print('WAITING_FOR_REPLACEMENT_OBSERVATION',str(error),flush=True);raise SystemExit(75)
if node.get('state')!='READY' or node.get('health')!='HEALTHY':
 print('WAITING_FOR_READY_REPLACEMENT',flush=True);raise SystemExit(75)
assert len(node['networkEndpoints'])==WORKERS
assert retry_permitted(state,node,'failures'),'Five failed recoveries on this TPU instance'
(ROOT/'monitor-state.json').write_text(json.dumps(state,indent=2))
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920');from regional_reads import query,BUCKET_REGION
class Missing(Exception):pass
def committed(bucket_name,name):
 # Exact read executed inside the bucket's own region (no cross-region reads).
 text=query(bucket_name,read=[name])['text'][name]
 if text is None:raise Missing(name)
 return json.loads(text)
source=json.loads((ROOT/'imported.json').read_text());source_bucket=source['source_committed_uri'].split('/')[2] if state.get('last_durable_step')==source['step'] else source['bucket'];source_region=BUCKET_REGION[source_bucket]
step=state.get('last_durable_step',state['last_progress_step']);prefix='ngu-sync-grpo/multihost-20260919/'+old['run_id']
source=json.loads((ROOT/'imported.json').read_text())
# A preempted replacement may not have produced its own checkpoint yet.
# In that case retain the source checkpoint's original run namespace.
if step==source['step']:
 latest=committed(source_bucket,source['source_committed_uri'].split('gs://'+source_bucket+'/',1)[1])
else:
 latest=committed(source_bucket,prefix+f'/step-{step:05d}/COMMITTED.json')
from google.api_core.exceptions import NotFound
# Exact deterministic reads, no listing. A commit may have landed after the last observation.
while next_bucket_step(latest['step']) is not None:
 try:following=committed(source_bucket,prefix+f'/step-{next_bucket_step(latest["step"]):05d}/COMMITTED.json')
 except Missing:break
 latest=following
assert latest['update']['parameter_delta_norm']>0
# Cross-region policy (user, 2026-09-21): if the target region already holds a
# checkpoint of this lineage within REGION_LOCAL_MAX_GAP steps of the latest,
# resume from it rather than waiting on an HF publication; beyond that gap, use
# the source-region HF publisher. An HF copy of exactly the latest step, if one
# already exists, loses nothing and is preferred.
from region_local import region_local_checkpoint
hf=None
if source_region!=identity['zone'].rsplit('-',1)[0]:
 hf=json.loads((ROOT/'hf-recovery.json').read_text()) if (ROOT/'hf-recovery.json').exists() else None
 exact_hf=bool(hf) and hf['step']==latest['step'] and hf['checkpoint']['training']==latest['training']
 local=None if exact_hf else region_local_checkpoint(ROOT,latest,destination_bucket)
 if local is not None:
  hf=None
  print('REGION_LOCAL_FALLBACK from step %d to region-local step %d in %s'%(latest['step'],local['step'],destination_bucket),flush=True)
  state.setdefault('region_local_fallbacks',[]).append(dict(at=time.time(),from_step=latest['step'],to_step=local['step'],lost_steps=latest['step']-local['step'],bucket=destination_bucket,checkpoint=local['training']))
  latest=local
 elif not exact_hf:
  (ROOT/'hf-needed.json').write_text(json.dumps({'step':latest['step'],'committed':latest,'bucket':source_bucket,'region':source_region}));raise SystemExit('Latest checkpoint needs source-region CPU publication to HF')
check="import pathlib,subprocess;d=[f'/dev/vfio/{i}' for i in range(4)];assert all(pathlib.Path(p).is_char_device() for p in d);p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip(),'Devices not verified idle';print('DEEPSCALER_IDLE_VERIFIED')"
if hf:check+=";import shutil;free=shutil.disk_usage('/home/rebecca').free;required="+str(hf['bytes']+1024**3)+";assert free>=required,f'INSUFFICIENT_RESTORE_STORAGE free={free} required={required}'"
probe=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',identity['tpu_name'],'--project=vision-mix','--zone='+identity['zone'],'--worker=all','--command=python3 -c '+shlex.quote(check)],capture_output=True,text=True,timeout=180)
(ROOT/'replacement-device-check.log').write_text(probe.stdout+probe.stderr)
assert probe.returncode==0 and probe.stdout.count('DEEPSCALER_IDLE_VERIFIED')==WORKERS,'Replacement device check incomplete'
history=ROOT/'history'/old['run_id'];history.mkdir(parents=True,exist_ok=True)
for name in ['claim.json','imported.json','monitor-state.json']:(history/name).write_bytes((ROOT/name).read_bytes())
claim=store.claim(EID,'sync-grpo',RID,expected_identity=identity);claim.update(identity=identity,node_id=str(node['id']),coordinator=node['networkEndpoints'][0]['ipAddress']);(ROOT/'claim.json').write_text(json.dumps(claim));os.chmod(ROOT/'claim.json',0o600)
imported=dict(latest,prefix='ngu-sync-grpo/multihost-20260919/'+claim['run_id'],bucket=destination_bucket,source_committed_uri=latest['training'].rsplit('/',1)[0]+'/COMMITTED.json',restored_from_step=latest['step']);
if hf:
 imported.update(weights=str(ROOT/'hf-checkpoints'/str(latest['step'])/'weights'),training=str(ROOT/'hf-checkpoints'/str(latest['step'])/'training'),hf_restore=hf)
(ROOT/'imported.json').write_text(json.dumps(imported,indent=2))
state.update(lost_progress_steps=max(0,state['last_progress_step']-latest['step']),last_durable_step=latest['step'],launch_attempt=1,last_progress_step=latest['step'],handled_failure=None,phase='STAGING_REPLACEMENT',restore_verified=False,reason='Prior TPU preempted; recover full durable state on existing replacement');(ROOT/'monitor-state.json').write_text(json.dumps(state,indent=2))
(ROOT/'resolved-topology.json').write_text(json.dumps(dict(layout=layout,effective_batch_prompts=8,completions_per_prompt=16,global_batch=128,restore_step=latest['step']),indent=2))
protocol=json.loads((ROOT/'protocol.json').read_text());detail=dict(phase='STAGING_REPLACEMENT',restore_step=latest['step'],last_durable_optimizer_step=latest['step'],recovery_failures_without_progress=state['failures'],root=str(ROOT),previous_run_id=old['run_id'],checkpoint_source=imported['source_committed_uri'],checkpoint_policy=protocol['checkpoint_policy'],tracking=dict(schema_version=1,root=str(ROOT),workers=WORKERS,total_steps=1000,resource_id=RID,identity=identity,log='worker.log',status='worker-status.json',adapter='sync-grpo-multihost'),hf_upload_status='ON_DEMAND_REGIONAL_BRIDGE')
# Publish the chosen placement through the supported registry model.
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
import yaml
with request_lock(db.root):
 registry_path=default_registry_path(db);registry=yaml.safe_load(registry_path.read_text())
 for experiment in registry['experiments']:
  if experiment['id']==EID:experiment['assigned_resource_ids']=[RID]
  else:experiment['assigned_resource_ids']=[x for x in experiment.get('assigned_resource_ids',[]) if x!=RID]
 BoardRegistry.model_validate(registry);tmp=registry_path.with_suffix('.recovery.tmp');tmp.write_text(yaml.safe_dump(registry,sort_keys=False));tmp.replace(registry_path)
detail['recovery_adapter']='deepscaler-sync-grpo';detail['recovery_config']=str(db.root/'deepscaler-recovery.json')
store.observe(claim['claim_token'],'RUNNING',detail=json.dumps(detail));print('STAGING_REPLACEMENT',claim['run_id'],'restore_step',latest['step'],flush=True)
# Claim-bound ops use the new exact identity from this point.
subprocess.run([sys.executable,str(ROOT/'setup_all.py')],check=True,timeout=1800)
from importlib import reload
import ops
reload(ops)
def runtime_status(w):
 code="import json,pathlib;p=pathlib.Path("+repr(str(ROOT/f'installer-worker-{w}/setup-status.json'))+");print(p.read_text() if p.exists() else '{}')"
 return json.loads(ops.ssh('python3 -c '+shlex.quote(code),worker=w,timeout=45))
deadline=time.time()+2400
while True:
 with ThreadPoolExecutor(max_workers=WORKERS) as pool:statuses=list(pool.map(runtime_status,range(WORKERS)))
 (ROOT/'replacement-setup-status.json').write_text(json.dumps(statuses,indent=2))
 ready=[s.get('exit_code')==0 and s.get('run_id')==claim['run_id'] for s in statuses]
 if all(ready):break
 failed=[s for s in statuses if s.get('run_id')==claim['run_id'] and s.get('exit_code') not in [None,0]]
 if failed:raise RuntimeError('Replacement runtime setup failed: '+str(failed))
 if time.time()>deadline:raise RuntimeError('Replacement setup timed out')
 print('RUNTIME_SETUP',sum(ready),'/'+str(WORKERS),flush=True);time.sleep(20)
subprocess.run([sys.executable,str(ROOT/'stage_workload.py')],check=True,timeout=600)
if hf:
 for w in range(WORKERS):ops.put(ROOT/'hf-recovery.json',json.dumps(hf).encode(),worker=w)
 def restore_worker(w):
  return ops.ssh('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python '+str(ROOT/'hf_bridge.py')+' restore '+str(ROOT/'hf-recovery.json')+' --directory '+str(ROOT/'hf-checkpoints'),worker=w,timeout=3600)
 with ThreadPoolExecutor(max_workers=WORKERS) as pool:list(pool.map(restore_worker,range(WORKERS)))
subprocess.run([sys.executable,str(ROOT/'launch.py'),'1'],check=True,timeout=600)
print('REPLACEMENT_LAUNCHED',flush=True)
