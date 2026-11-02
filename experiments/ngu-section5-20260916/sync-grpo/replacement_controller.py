"""Authenticated observation of the one replacement; never auto-relaunch."""
import fcntl,json,os,shlex,time
from pathlib import Path
import wandb
from jobman.database import Database
from jobman.external import ExternalRuns
from replacement_transport import for_claim,EXPERIMENT
R=Path(__file__).parent;M=R/'replacement-monitor';M.mkdir(exist_ok=True)
lock=(M/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
a=json.loads((R/'replacement-attempt.json').read_text());store=ExternalRuns(Database());t=for_claim(a['run_id'])
c=next(r for r in store.rows() if r['run_id']==a['run_id'])
w=wandb.init(entity='yec01764',project='ngu-base-replication',id=EXPERIMENT,name=EXPERIMENT,resume='must',dir=str(M))
def save(name,data):
 p=M/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(p)
save('wandb.json',{'url':w.url,'id':w.id,'authenticated':True,'at':time.time()})
source="import json,pathlib;r=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo');print(json.dumps({n:json.loads((r/n).read_text()) for n in ['worker-status.json','progress.json','latest-committed.json','latest-durable.json','replacement-restore-verified.json','replacement-smoke.json','production-approved.json'] if (r/n).exists()}))"
last_logged=None
while True:
 try:
  snap=json.loads(t.ssh('python3 -c '+shlex.quote(source),timeout=60));worker=snap.get('worker-status.json',{});progress=snap.get('progress.json',{})
  if worker and worker.get('run_id')!=a['run_id']:raise ValueError('Different worker identity')
  committed=snap.get('latest-committed.json',{});restore=snap.get('replacement-restore-verified.json',{})
  step=committed.get('optimizer_step') if restore.get('run_id')==a['run_id'] else None
  detail={'phase':progress.get('phase','AWAITING_REPLACEMENT_WORKER'),'optimizer_step':step,'optimizer_step_observed_at':committed.get('at') if step is not None else None,'status_path':str(R/'worker-status.json'),'log_path':str(R/'worker.log'),'wandb_urls':[w.url],'observed_at':time.time(),'production_started':bool(snap.get('production-approved.json')),'replacement_run_id':a['run_id']}
  save('snapshot.json',snap);save('status.json',detail)
  state='RUNNING' if worker.get('exit_code') is None and time.time()-worker.get('heartbeat_at',0)<90 else 'UNKNOWN'
  store.observe(c['claim_token'],state,detail=json.dumps(detail))
  w.summary.update({'replacement_phase':detail['phase'],'replacement_run_id':a['run_id'],'replacement_checked_at':detail['observed_at']})
  if step is not None:w.summary['replacement_measured_optimizer_step']=step
  if step is not None and step>12 and step!=last_logged:
   result=json.loads(t.ssh('python3 -c '+shlex.quote("import json;print(json.dumps(json.load(open("+repr(str(R/f'step-{step-1:05d}'/'update.json'))+"))))"),timeout=60))
   w.log({k:v for k,v in result.items() if isinstance(v,(int,float))});last_logged=step
 except Exception as e:save('error.json',{'at':time.time(),'error':str(e)})
 time.sleep(45)
