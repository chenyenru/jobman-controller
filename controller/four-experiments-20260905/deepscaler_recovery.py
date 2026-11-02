"""Jobman fleet adapter for idle-only DeepScaleR checkpoint continuation."""
import json,subprocess,sys,time,shlex,fcntl
from pathlib import Path
from jobman.external import ExternalRuns
from board_cloud_reader import ExactTpuReader
EXPERIMENT='qwen3-4b-base-deepscaler-sync-grpo-20260917'
ADAPTER='deepscaler-sync-grpo'
ROOT=Path('/home/rebecca/ngu-section5-20260916/east5-v6e32-20260919')
POLICY_DIR=ROOT  # region_local.py ships with the run; tests may repoint ROOT at scratch data
UNIT='jobman-deepscaler-recovery.service'
ACTIVE={'LAUNCHING','RUNNING','UNKNOWN'}

HOSTS={'v6e-32':8,'v5p-64':8,'v5p-32':4,'v5p-16':2}  # accelerators with a DeepScaleR layout in topology.py

def compatible(identity):
 return identity.get('project')=='vision-mix' and identity.get('zone') in {'us-east5-a','us-east5-b','europe-west4-a','us-central1-b'} and identity.get('accelerator') in HOSTS

def eligible(resource_id,identity,node,prior):
 return compatible(identity) and identity!=prior and node.get('state')=='READY' and node.get('health')=='HEALTHY' and len(node.get('networkEndpoints',[]))==HOSTS[identity.get('accelerator')]

def idle(identity):
 code="import pathlib,subprocess;d=[f'/dev/vfio/{i}' for i in range(4)];assert all(pathlib.Path(p).is_char_device() for p in d);p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip();print('DEEPSCALER_IDLE_VERIFIED')"
 p=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',identity['tpu_name'],'--project=vision-mix','--zone='+identity['zone'],'--worker=all','--command=python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=180)
 return p.returncode==0 and p.stdout.count('DEEPSCALER_IDLE_VERIFIED')==HOSTS[identity.get('accelerator')]

def tick(database,launch=False,*,reader=None,probe=idle,run=subprocess.run):
 config_path=database.root/'deepscaler-recovery.json'
 if not config_path.exists():return {'phase':'DISABLED'}
 config=json.loads(config_path.read_text())
 if not config.get('enabled'):return {'phase':'DISABLED'}
 with (database.root/'deepscaler-dispatch.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return {'phase':'DISPATCH_IN_PROGRESS'}
  def receipt(phase,**fields):
   value=dict(adapter=ADAPTER,experiment_id=EXPERIMENT,phase=phase,at=time.time(),**fields)
   path=database.root/'deepscaler-recovery-status.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path);return value
  with database.connect() as c:
   lifecycle=c.execute('SELECT lifecycle FROM experiment_states WHERE experiment_id=?',(EXPERIMENT,)).fetchone()
  if not lifecycle or lifecycle[0]!='ACTIVE':return receipt('INACTIVE_EXPERIMENT')
  store=ExternalRuns(database);rows=store.rows(EXPERIMENT)
  active=[r for r in rows if r['state'] in ACTIVE]
  state=json.loads((ROOT/'monitor-state.json').read_text())
  if state.get('phase')=='PAUSED_RETRIES_PENDING':return receipt('TARGETED_FIX_REQUIRED')
  if active:return receipt('ACTIVE_PLACEMENT',run_id=active[-1]['run_id'],resource_id=active[-1]['resource_id'],optimizer_step=state['last_progress_step'])
  if not rows or rows[-1]['state']!='LOST':return receipt('NO_LOST_PLACEMENT')
  if run(['systemctl','--user','is-active','--quiet',UNIT],capture_output=True).returncode==0:return receipt('RECOVERY_IN_PROGRESS')
  claim=json.loads((ROOT/'claim.json').read_text());prior=claim['identity']
  discovered={}
  if config.get('name_based_discovery'):
   sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
   from rebecca_capacity import scan
   fleet=scan(max_age=60,register=True)
   discovered={r['resource_id']:r for r in fleet['nodes'] if r.get('resource_id') and r['node']['name'].split('/')[3] in {'us-east5-a','us-east5-b','europe-west4-a','us-central1-b'}}
   with database.connect() as connection:
    v5p_ids=[r['id'] for r in connection.execute("SELECT id,tpu_name FROM resources") if 'rebecca' in r['tpu_name'].lower()]
   extra=store.resolve_resources(v5p_ids)
   resolved=store.resolve_resources(list(discovered));resolved.update({rid:i for rid,i in extra.items() if i.get('accelerator') in ('v5p-64','v5p-32','v5p-16')})
  else:resolved=store.resolve_resources(config['approved_resource_ids'])
  reader=reader or ExactTpuReader();observations=[]
  for rid,identity in resolved.items():
   if not compatible(identity):continue
   try:
    node=discovered[rid]['node'] if rid in discovered else reader.describe(identity)
    sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
    from staging_reservations import reservations
    owner=reservations().get(node['name'].split('/')[-1])
    if owner and owner!=EXPERIMENT:
     observations.append({'resource_id':rid,'state':'RESERVED_FOR_OTHER_TRAINING'});continue
    if str(node.get('id'))==str(state.get('diagnosis_failed_instance_id', '')):
     observations.append({'resource_id':rid,'state':'PRIOR_FAILED_INSTANCE_REQUIRES_DIAGNOSIS'});continue
    if not eligible(rid,identity,node,prior):observations.append({'resource_id':rid,'state':node.get('state')});continue
    imported_path=ROOT/'imported.json'
    if imported_path.exists():
     source=json.loads(imported_path.read_text());source_region={'rebecca_east5':'us-east5','rebecca_europe_west4':'europe-west4','rebecca_central1':'us-central1'}.get(source.get('bucket'))
     if source_region!=identity['zone'].rsplit('-',1)[0]:
      hf=json.loads((ROOT/'hf-recovery.json').read_text()) if (ROOT/'hf-recovery.json').exists() else {}
      if hf.get('step')!=state.get('last_durable_step',source['step']):
       # A region-local commit within region_local.MAX_GAP steps is resumable
       # without publication (user policy); only a larger gap waits on HF.
       sys.path.insert(0,str(POLICY_DIR));from region_local import region_local_checkpoint,candidate_uris,REGION_BUCKET
       target_bucket=REGION_BUCKET[identity['zone'].rsplit('-',1)[0]];latest_path=ROOT/'observed-durable.json';local=None
       if latest_path.exists() and candidate_uris(ROOT,target_bucket):
        local=region_local_checkpoint(ROOT,json.loads(latest_path.read_text()),target_bucket)
       if local is None:
        observations.append({'resource_id':rid,'state':'WAITING_FOR_LATEST_HF_CHECKPOINT'});continue
    if not launch:return receipt('READY_NEEDS_DEVICE_CHECK',resource_id=rid)
    if not probe(identity):observations.append({'resource_id':rid,'state':'BUSY_OR_DEVICE_CHECK_FAILED'});continue
    target=database.root/'deepscaler-recovery-target.json';target.write_text(json.dumps({'resource_id':rid,'expected_identity':identity}))
    # Active-unit guard above prevents interrupting an existing attempt.
    run(['systemctl','--user','reset-failed',UNIT],capture_output=True,text=True)
    args=['systemd-run','--collect','--user','--unit='+UNIT.removesuffix('.service'),'--property=RuntimeMaxSec=5400','--property=UMask=0077',sys.executable,str(ROOT/'jobman_recovery_entry.py'),str(target)]
    result=run(args,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr[-1000:])
    return receipt('RECOVERY_DISPATCHED',resource_id=rid,unit=UNIT,restore_step=state['last_progress_step'])
   except Exception as e:
    if 'HTTP 404: exact resource not found' in str(e):observations.append({'resource_id':rid,'state':'CAPACITY_NOT_FOUND'})
    else:observations.append({'resource_id':rid,'error':str(e)[:500]})
  return receipt('RECOVERY_CHECK_OR_LAUNCH_FAILED' if any('error' in o for o in observations) else 'WAITING_FOR_IDLE_CAPACITY',observations=observations,restore_step=state['last_progress_step'])

if __name__=='__main__':
 import argparse
 from jobman.database import Database
 parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');args=parser.parse_args()
 print(json.dumps(tick(Database(),launch=args.launch)))
