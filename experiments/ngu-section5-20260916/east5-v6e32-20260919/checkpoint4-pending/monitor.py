"""Track real progress and recover known transient failures on this exact TPU."""
from ops import *
from jobman.external import ExternalRuns
import fcntl,hashlib
from concurrent.futures import ThreadPoolExecutor
lock=(ROOT/'monitor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
claim=json.loads((ROOT/'claim.json').read_text());store=ExternalRuns(Database())
path=ROOT/'monitor-state.json'
state=json.loads(path.read_text()) if path.exists() else dict(launch_attempt=2,last_progress_step=19,failures=2,handled_failure=None)
def save():
 state['at']=time.time();temp=path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2));temp.replace(path)
def read_worker(w):
 code="import pathlib,json;r=pathlib.Path("+repr(str(ROOT))+");v={n:json.loads((r/n).read_text()) for n in ['worker-status.json','coordinator-status.json','latest-committed.json','latest-local.json','wandb.json'] if (r/n).exists()};v['error_log']=(r/'worker.log').read_text()[-12000:] if (r/'worker.log').exists() else '';print(json.dumps(v))"
 return json.loads(ssh('python3 -c '+shlex.quote(code),worker=w,timeout=45))
def record(phase,detail):
 row=next(r for r in store.rows(EID) if r['run_id']==claim['run_id'])
 if row['state'] in {'LOST','SUCCEEDED'}:return False
 data=json.loads(row.get('detail') or '{}');data.update(phase=phase,monitor_state=str(path),recovery_failures_without_progress=state['failures'],monitor_observed_at=time.time(),**detail)
 if phase=='COMPLETED':
  assert latest.get('step')==1000 and latest.get('update',{}).get('parameter_delta_norm',0)>0
  store.observe(claim['claim_token'],'SUCCEEDED',detail=json.dumps(data),output_uri=latest['training'].rsplit('/',1)[0]+'/COMMITTED.json',output_checksum=hashlib.sha256(json.dumps(latest,sort_keys=True).encode()).hexdigest())
 else:
  store.observe(claim['claim_token'],'RUNNING' if phase in {'TRAINING','PREPARING'} else 'UNKNOWN',detail=json.dumps(data))
 return True
while True:
 try:
  with ThreadPoolExecutor(max_workers=8) as p:rows=list(p.map(read_worker,range(8)))
  workers=[r.get('worker-status.json',{}) for r in rows]
  if any(w.get('run_id')!=claim['run_id'] for w in workers):raise RuntimeError('Worker status identity differs')
  if any(time.time()-w.get('heartbeat_at',0)>120 for w in workers):raise RuntimeError('Worker heartbeat is stale; activity is unconfirmed')
  coordinator=rows[0].get('coordinator-status.json',{});latest=rows[0].get('latest-committed.json',{})
  durable_step=latest.get('step',json.loads((ROOT/'imported.json').read_text())['step'])
  local=rows[0].get('latest-local.json',{})
  progress=local if local.get('run_id')==claim['run_id'] and local.get('step',0)>durable_step else latest
  step=max(durable_step,progress.get('step',0))
  state['last_durable_step']=durable_step
  if latest:(ROOT/'verified-progress.json').write_text(json.dumps(latest,indent=2))
  if step>state['last_progress_step']:
   state.update(last_progress_step=step,failures=0,restore_verified=True,progress_observed_at=progress.get('at'));save()
  if coordinator.get('phase')=='COMPLETED':
   state['phase']='COMPLETED';save();record('COMPLETED',{'last_durable_optimizer_step':durable_step,'last_measured_optimizer_step':step});break
  if coordinator.get('phase')=='FAILED':
   key=(state['launch_attempt'],coordinator.get('at'))
   if state.get('handled_failure')!=list(key):state.update(failures=state['failures']+1,handled_failure=list(key));save()
   error='\n'.join(r['error_log'] for r in rows)
   transient=any(x in error for x in ['UNAVAILABLE:','Connection reset by peer','DEADLINE_EXCEEDED:'])
   if state['failures']>=3 or not transient:
    state.update(phase='PAUSED_RETRIES_PENDING',reason=coordinator.get('error'),diagnostic='Inspect worker.log; new runtime errors need a targeted correction');save();record(state['phase'],{'recovery_blocker':state['reason']});break
   tag=claim['run_id'][:8]+'-r'+str(state['launch_attempt'])
   def stop(w):
    ssh('sudo -n systemctl stop ngu-qwen-multihost-'+tag+'-w'+str(w)+'.service',worker=w,timeout=45)
   with ThreadPoolExecutor(max_workers=8) as p:list(p.map(stop,range(8)))
   ssh('sudo -n systemctl stop ngu-qwen-coordinator-'+tag+'.service',timeout=45)
   state['launch_attempt']+=1;save()
   subprocess.run([sys.executable,str(ROOT/'launch.py'),str(state['launch_attempt'])],check=True,timeout=300)
  else:
   state['phase']=coordinator.get('phase','PREPARING');save()
   if not record('TRAINING' if state.get('restore_verified') else 'PREPARING',{'last_durable_optimizer_step':durable_step,'last_measured_optimizer_step':step,'restore_verified':state.get('restore_verified',False),'progress_observed_at':state.get('progress_observed_at'),'worker_phases':[w.get('phase') for w in workers],'wandb_urls':[rows[0]['wandb.json']['url']] if rows[0].get('wandb.json') else []}):break
 except Exception as e:
  prior=next(r for r in store.rows(EID) if r['run_id']==claim['run_id'])
  if prior['state']=='LOST':
   state.update(phase='WAITING_FOR_JOBMAN_RECOVERY',reason='Placement lost; Jobman selects compatible idle capacity');save();break
  state.update(phase='OBSERVATION_OR_CAPACITY_BLOCKED',reason=str(e));save()
 time.sleep(45)
