"""Track real progress and recover known transient failures on this exact TPU."""
from ops import *
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select
from jobman.external import ExternalRuns
import fcntl,hashlib
from concurrent.futures import ThreadPoolExecutor
lock=(ROOT/'monitor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.path.insert(0,'/home/rebecca/controller');import controller_guard
GUARD=controller_guard.Guard(ROOT,'jobman-deepscaler-v6e32-20260919.service',required=['ops.py', 'common.py', 'broker.py', 'agent.py', 'claim.json', 'protocol.json', 'hf_bridge.py', 'recover_capacity.py', 'jobman_recovery_entry.py'],watch=[ROOT/'monitor.py',ROOT/'ops.py',ROOT/'common.py','/home/rebecca/controller/central-recovery-20260920/instance_retry.py'])
GUARD.preflight()
claim=json.loads((ROOT/'claim.json').read_text());store=ExternalRuns(Database())
path=ROOT/'monitor-state.json'
state=json.loads(path.read_text()) if path.exists() else dict(launch_attempt=2,last_progress_step=19,failures=2,handled_failure=None)
def save():
 state['at']=time.time();temp=path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2));temp.replace(path)
def read_worker(w):
 code="import pathlib,json;r=pathlib.Path("+repr(str(ROOT))+");v={n:json.loads((r/n).read_text()) for n in ['worker-status.json','coordinator-status.json','latest-committed.json','latest-local.json','wandb.json'] if (r/n).exists()};v['error_log']=(r/'worker.log').read_bytes()[v.get('worker-status.json',{}).get('log_start_offset',0):][-12000:].decode('utf-8','replace') if (r/'worker.log').exists() else '';print(json.dumps(v))"
 return json.loads(ssh('python3 -c '+shlex.quote(code),worker=w,timeout=45))
def record(phase,detail):
 row=next(r for r in store.rows(EID) if r['run_id']==claim['run_id'])
 if row['state'] in {'LOST','SUCCEEDED'}:return False
 data=json.loads(row.get('detail') or '{}');data.update(phase=phase,monitor_state=str(path),recovery_failures_without_progress=state['failures'],monitor_observed_at=time.time(),**detail)
 if phase in {'TRAINING','PREPARING','COMPLETED'}:data.pop('recovery_blocker',None)
 if phase=='COMPLETED':
  assert latest.get('step')==1000 and latest.get('update',{}).get('parameter_delta_norm',0)>0
  store.observe(claim['claim_token'],'SUCCEEDED',detail=json.dumps(data),output_uri=latest['training'].rsplit('/',1)[0]+'/COMMITTED.json',output_checksum=hashlib.sha256(json.dumps(latest,sort_keys=True).encode()).hexdigest())
 else:
  store.observe(claim['claim_token'],'RUNNING' if phase in {'TRAINING','PREPARING'} else 'UNKNOWN',detail=json.dumps(data))
 return True
while True:
 try:
  GUARD.tick()
  if not state.get('retry_instance_id_failures'):
   retry_select(state,binding()[1],'failures');save()
  with ThreadPoolExecutor(max_workers=WORKERS) as p:rows=list(p.map(read_worker,range(WORKERS)))
  workers=[r.get('worker-status.json',{}) for r in rows]
  if any(w.get('run_id')!=claim['run_id'] for w in workers):raise RuntimeError('Worker status identity differs')
  if any(time.time()-w.get('heartbeat_at',0)>120 for w in workers):raise RuntimeError('Worker heartbeat is stale; activity is unconfirmed')
  coordinator=rows[0].get('coordinator-status.json',{});latest=rows[0].get('latest-committed.json',{})
  durable_step=latest.get('step',json.loads((ROOT/'imported.json').read_text())['step'])
  local=rows[0].get('latest-local.json',{})
  if local.get('run_id')!=claim['run_id']:local={}
  step=max(durable_step,local.get('step',0))
  state['last_durable_step']=durable_step
  if latest:(ROOT/'observed-durable.json').write_text(json.dumps(latest))
  if step>state['last_progress_step']:
   state.update(last_progress_step=step,failures=0,restore_verified=True,progress_observed_at=(local if local.get('step',0)>durable_step else latest).get('at'));save()
  if coordinator.get('phase')=='COMPLETED':
   state['phase']='COMPLETED';save();record('COMPLETED',{'last_measured_optimizer_step':step,'last_durable_optimizer_step':durable_step});break
  if coordinator.get('phase')=='FAILED':
   key=(state['launch_attempt'],coordinator.get('at'))
   if state.get('handled_failure')!=list(key):state.update(failures=state['failures']+1,handled_failure=list(key));save()
   error='\n'.join(r['error_log'] for r in rows)
   # Preserve exact-attempt diagnostics before the TPU can be replaced.
   import re
   evidence={'at':time.time(),'run_id':claim['run_id'],'coordinator':coordinator,'workers':workers,'error_logs':[re.sub(r'(?:hf_[A-Za-z0-9]+|(?i:api[_-]?key|token|password)\s*[=:]\s*[^\s,]+)','<redacted>',r['error_log']) for r in rows]}
   dst=ROOT/('failure-'+claim['run_id']+'.json');tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(evidence));tmp.chmod(0o600);tmp.replace(dst)
   transient=any(x in error for x in ['UNAVAILABLE:','Connection reset by peer','DEADLINE_EXCEEDED:'])
   if state['failures']>=5 or not transient:
    state.update(phase='INSTANCE_RETRIES_EXHAUSTED' if transient else 'PAUSED_RETRIES_PENDING',reason=coordinator.get('error'),diagnostic='Inspect worker.log; new runtime errors need a targeted correction');save();record(state['phase'],{'recovery_blocker':state['reason']});break
   tag=claim['run_id'][:8]+'-r'+str(state['launch_attempt'])
   def stop(w):
    unit='ngu-qwen-multihost-'+tag+'-w'+str(w)+'.service'
    code="import subprocess;u="+repr(unit)+";p=subprocess.run(['systemctl','show','--property=LoadState','--value',u],capture_output=True,text=True);assert p.returncode==0;if_loaded=p.stdout.strip()!='not-found';subprocess.run(['sudo','-n','systemctl','stop',u],check=True) if if_loaded else None"
    ssh('python3 -c '+shlex.quote(code),worker=w,timeout=120)
   with ThreadPoolExecutor(max_workers=WORKERS) as p:list(p.map(stop,range(WORKERS)))
   unit='ngu-qwen-coordinator-'+tag+'.service'
   code="import subprocess;u="+repr(unit)+";p=subprocess.run(['systemctl','show','--property=LoadState','--value',u],capture_output=True,text=True);assert p.returncode==0;subprocess.run(['sudo','-n','systemctl','stop',u],check=True) if p.stdout.strip()!='not-found' else None"
   ssh('python3 -c '+shlex.quote(code),timeout=120)
   state['launch_attempt']+=1;save()
   subprocess.run([sys.executable,str(ROOT/'launch.py'),str(state['launch_attempt'])],check=True,timeout=300)
  else:
   state['phase']=coordinator.get('phase','PREPARING');state.pop('reason',None);state.pop('diagnostic',None);save()
   if not record('TRAINING' if state.get('restore_verified') else 'PREPARING',{'last_measured_optimizer_step':step,'last_durable_optimizer_step':durable_step,'restore_verified':state.get('restore_verified',False),'progress_observed_at':state.get('progress_observed_at'),'worker_phases':[w.get('phase') for w in workers],'wandb_urls':[rows[0]['wandb.json']['url']] if rows[0].get('wandb.json') else []}):break
 except Exception as e:
  prior=next(r for r in store.rows(EID) if r['run_id']==claim['run_id'])
  if prior['state']=='LOST':
   state.update(phase='WAITING_FOR_JOBMAN_RECOVERY',reason='Placement lost; Jobman selects compatible idle capacity');save();break
  state.update(phase='OBSERVATION_OR_CAPACITY_BLOCKED',reason=str(e));save()
 time.sleep(45)
