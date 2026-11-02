from ops import *
import sys,fcntl
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.external import ExternalRuns
from recover import recover
import wandb
lock=(R/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=json.loads((R/'protocol.json').read_text());c=json.loads((R/'claim.json').read_text())
w=wandb.init(entity='yec01764',project='ngu-base-replication',id=EXP,name=EXP,resume='allow',config=p,allow_val_change=True,dir=str(R))
save(R/'wandb.json',{'url':w.url,'id':w.id});ssh('cat > '+str(R/'wandb.json'),input=json.dumps({'url':w.url,'id':w.id}))
d=Database();store=ExternalRuns(d);last_result=None;last_failure=None
while True:
 try:
  identity=d.resource_observation_identity(RID)
  if not identity or identity['tpu_name']!=TPU:
   detail=dict(phase='RECOVERY_BLOCKED',reason='Replacement TPU requires verified same-region full-state download and trusted runtime staging; same-host recovery cannot silently switch placement',at=time.time())
   save(R/'controller-status.json',detail);w.summary.update(detail);time.sleep(45);continue
  snap=rpc("import pathlib,json;r=pathlib.Path("+repr(str(R))+");print(json.dumps({n:json.loads((r/n).read_text()) for n in ['worker-status.json','progress.json','latest-committed.json','latest-durable.json','production-approved.json'] if (r/n).exists()}))")
  for n,x in snap.items():save(R/n,x)
  progress=snap.get('progress.json',{});worker=snap.get('worker-status.json',{});committed=snap.get('latest-committed.json',{})
  phase_name=worker.get('phase','AWAITING_WORKER');approved=snap.get('production-approved.json',{}).get('protocol_hash')==p['protocol_hash']
  step=committed.get('optimizer_step',0) if approved else 0
  detail=dict(phase=phase_name,optimizer_step=step,optimizer_step_observed_at=committed.get('at') if approved else None,progress=progress,status_path=str(R/'worker-status.json'),log_path=str(R/'worker.log'),wandb_urls=[w.url],protocol_path=str(R/'protocol.json'),at=time.time())
  save(R/'controller-status.json',detail)
  state='UNKNOWN' if worker.get('exit_code') not in (None,0) or time.time()-worker.get('heartbeat_at',0)>90 else 'RUNNING'
  store.observe(c['claim_token'],state,detail=json.dumps(detail))
  w.log({'optimizer_step':step,'phase':phase_name,'phase_age_seconds':time.time()-progress.get('at',time.time())})
  w.summary.update({'production_started':approved,'validated_production_optimizer_steps':step,'current_phase':phase_name})
  if step>0:
   result=rpc('import json;print(json.dumps(json.load(open('+repr(str(R/f'step-{step-1:05d}'/'update.json'))+'))))')
   key=(step,result['protocol_hash'])
   if key!=last_result:
    save(R/f'step-{step-1:05d}'/'update.json',result);w.log({k:v for k,v in result.items() if isinstance(v,(float,int))});last_result=key
  if phase_name=='COMPLETE' and worker.get('exit_code')==0 and step==1000:
   durable=snap['latest-durable.json'];assert durable['optimizer_step']==1000
   store.observe(c['claim_token'],'SUCCEEDED',detail=json.dumps(detail),output_uri=durable['manifest_uri'],output_checksum=durable['manifest_sha256']);w.finish();break
  if worker.get('exit_code') not in (None,0):
   tail=ssh('tail -c 16000 '+str(R/'worker.log'));tail=tail.rsplit('TRACKED_ATTEMPT_START',1)[-1]
   failure_id=(worker.get('systemd_unit'),worker.get('child_pid'))
   if failure_id!=last_failure:
    save(R/'failure.json',dict(at=time.time(),worker=worker,tail=tail));last_failure=failure_id
   if approved:
    result=recover(d,store,c,worker,tail);save(R/'recovery-status.json',dict(result,at=time.time()));w.summary['recovery']=result
  elif time.time()-worker.get('heartbeat_at',0)>90:
   save(R/'recovery-status.json',dict(action='needs-verification',reason='Stale heartbeat is not proof of failure; no duplicate launch',at=time.time()))
 except Exception as e:
  save(R/'controller-error.json',dict(error=str(e),at=time.time()));w.summary['monitor_error']=str(e)
 time.sleep(45)
