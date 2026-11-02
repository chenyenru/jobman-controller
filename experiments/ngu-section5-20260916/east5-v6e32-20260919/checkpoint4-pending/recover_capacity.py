"""Resume this experiment on the READY+idle replacement of its existing slot."""
from ops import *
from jobman.external import ExternalRuns
from google.cloud import storage
from concurrent.futures import ThreadPoolExecutor
import fcntl,hashlib,os
lock=(ROOT/'capacity-recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=json.loads((ROOT/'claim.json').read_text());db=Database();store=ExternalRuns(db)
row=next(r for r in store.rows(EID) if r['run_id']==old['run_id']);assert row['state']=='LOST','Prior placement not confirmed lost'
state=json.loads((ROOT/'monitor-state.json').read_text())
restored_step=json.loads((ROOT/'imported.json').read_text())['step']
if state['last_progress_step']<=restored_step and state.get('counted_capacity_loss_run_id')!=old['run_id']:
 state['failures']+=1;state['counted_capacity_loss_run_id']=old['run_id']
 (ROOT/'monitor-state.json').write_text(json.dumps(state,indent=2))
if state['failures']>=3:
 state.update(phase='PAUSED_RETRIES_PENDING',reason='Three recovery attempts lost without optimizer progress');(ROOT/'monitor-state.json').write_text(json.dumps(state,indent=2));raise SystemExit(76)
if len(sys.argv)>1:
 target=json.loads(Path(sys.argv[1]).read_text());RID=target['resource_id']
 identity=store.resolve_resources([RID]).get(RID)
 assert identity==target['expected_identity'],'Selected resource identity changed after dispatch'
else:identity=store.resolve_resources([RID]).get(RID)
assert identity and identity!=old['identity'],'Prior placement is not a recovery destination'
assert identity['zone']=='us-east5-b' and identity['accelerator']=='v6e-32'
try:node=ExactTpuReader().describe(identity)
except ValueError as error:
 print('WAITING_FOR_REPLACEMENT_OBSERVATION',str(error),flush=True);raise SystemExit(75)
if node.get('state')!='READY' or node.get('health')!='HEALTHY':
 print('WAITING_FOR_READY_REPLACEMENT',flush=True);raise SystemExit(75)
assert len(node['networkEndpoints'])==8
assert state['failures']<3
client=storage.Client(project='vision-mix');bucket=client.get_bucket('rebecca_east5');assert bucket.location.upper()=='US-EAST5'
step=state.get('last_durable_step',state['last_progress_step']);prefix='ngu-sync-grpo/multihost-20260919/'+old['run_id']
source=json.loads((ROOT/'imported.json').read_text())
# A preempted replacement may not have produced its own checkpoint yet.
# In that case retain the source checkpoint's original run namespace.
if step==source['step']:
 latest=json.loads(bucket.blob(source['source_committed_uri'].split('gs://rebecca_east5/',1)[1]).download_as_text(timeout=30))
else:
 latest=json.loads(bucket.blob(prefix+f'/step-{step:05d}/COMMITTED.json').download_as_text(timeout=30))
from google.api_core.exceptions import NotFound
# Exact deterministic reads, no listing. A commit may have landed after the last observation.
from checkpoint_policy import next_durable_step
interval=json.loads((ROOT/'protocol.json').read_text())['checkpoint_policy']['save_every_optimizer_steps']
while True:
 next_step=next_durable_step(latest['step'],interval)
 try:following=json.loads(bucket.blob(prefix+f'/step-{next_step:05d}/COMMITTED.json').download_as_text(timeout=30))
 except NotFound:break
 latest=following
assert latest['update']['parameter_delta_norm']>0
check="import pathlib,subprocess;d=[f'/dev/vfio/{i}' for i in range(4)];assert all(pathlib.Path(p).is_char_device() for p in d);p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip(),'Devices not verified idle';print('DEEPSCALER_IDLE_VERIFIED')"
probe=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',identity['tpu_name'],'--project=vision-mix','--zone=us-east5-b','--worker=all','--command=python3 -c '+shlex.quote(check)],capture_output=True,text=True,timeout=180)
(ROOT/'replacement-device-check.log').write_text(probe.stdout+probe.stderr)
assert probe.returncode==0 and probe.stdout.count('DEEPSCALER_IDLE_VERIFIED')==8,'Replacement device check incomplete'
history=ROOT/'history'/old['run_id'];history.mkdir(parents=True,exist_ok=True)
for name in ['claim.json','imported.json','monitor-state.json']:(history/name).write_bytes((ROOT/name).read_bytes())
claim=store.claim(EID,'sync-grpo',RID,expected_identity=identity);claim.update(identity=identity,node_id=str(node['id']),coordinator=node['networkEndpoints'][0]['ipAddress']);(ROOT/'claim.json').write_text(json.dumps(claim));os.chmod(ROOT/'claim.json',0o600)
imported=dict(latest,prefix='ngu-sync-grpo/multihost-20260919/'+claim['run_id'],bucket='rebecca_east5',source_committed_uri=latest['training'].rsplit('/',1)[0]+'/COMMITTED.json',restored_from_step=latest['step']);(ROOT/'imported.json').write_text(json.dumps(imported,indent=2))
state.update(lost_optimizer_steps=max(0,state['last_progress_step']-latest['step']),launch_attempt=1,last_durable_step=latest['step'],last_progress_step=latest['step'],handled_failure=None,phase='STAGING_REPLACEMENT',restore_verified=False,reason='Prior TPU preempted; recover full durable state on existing replacement');(ROOT/'monitor-state.json').write_text(json.dumps(state,indent=2))
protocol=json.loads((ROOT/'protocol.json').read_text());detail=dict(phase='STAGING_REPLACEMENT',restore_step=latest['step'],last_durable_optimizer_step=latest['step'],recovery_failures_without_progress=state['failures'],root=str(ROOT),previous_run_id=old['run_id'],checkpoint_source=imported['source_committed_uri'],checkpoint_policy=protocol['checkpoint_policy'],tracking=dict(schema_version=1,root=str(ROOT),workers=8,total_steps=1000,resource_id=RID,identity=identity,log='worker.log',status='worker-status.json',adapter='sync-grpo-multihost'),hf_upload_status='TOKEN_TRANSFER_APPROVAL_PENDING')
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
 with ThreadPoolExecutor(max_workers=8) as pool:statuses=list(pool.map(runtime_status,range(8)))
 (ROOT/'replacement-setup-status.json').write_text(json.dumps(statuses,indent=2))
 ready=[s.get('exit_code')==0 and s.get('run_id')==claim['run_id'] for s in statuses]
 if all(ready):break
 failed=[s for s in statuses if s.get('run_id')==claim['run_id'] and s.get('exit_code') not in [None,0]]
 if failed:raise RuntimeError('Replacement runtime setup failed: '+str(failed))
 if time.time()>deadline:raise RuntimeError('Replacement setup timed out')
 print('RUNTIME_SETUP',sum(ready),'/8',flush=True);time.sleep(20)
subprocess.run([sys.executable,str(ROOT/'setup_handoff.py')],check=True,timeout=600)
subprocess.run([sys.executable,str(ROOT/'stage_workload.py')],check=True,timeout=600)
subprocess.run([sys.executable,str(ROOT/'launch.py'),'1'],check=True,timeout=600)
print('REPLACEMENT_LAUNCHED',flush=True)
