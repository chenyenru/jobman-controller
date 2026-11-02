"""Scoped supervisor for existing Jobman workload adapters; never provisions TPUs."""
import argparse,fcntl,json,os,subprocess,time
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from claim_recovery import stale_loss_block
import preflight
ROOT=Path(__file__).resolve().parent
ACTIVE={'RUNNING','LAUNCHING','UNKNOWN'}

def read(path,default=None):
 try:return json.loads(Path(path).read_text())
 except FileNotFoundError:return {} if default is None else default

def write(path,value):
 p=Path(path);t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)

def unit_state(unit):
 p=subprocess.run(['systemctl','--user','show',unit,'--property=ActiveState','--value'],capture_output=True,text=True,timeout=15)
 return p.stdout.strip() if p.returncode==0 else 'unknown'

def ensure(unit,apply,actions):
 state=unit_state(unit)
 if state in {'active','activating','reloading','deactivating'}:return state
 actions.append({'action':'start','unit':unit})
 if apply:
  if state=='failed':
   subprocess.run(['systemctl','--user','reset-failed',unit],capture_output=True,text=True,timeout=15)
  p=subprocess.run(['systemctl','--user','start','--no-block',unit],capture_output=True,text=True,timeout=15)
  if p.returncode:raise RuntimeError(p.stderr[-700:])
 return 'start-requested' if apply else 'would-start'

def allowed(lifecycle,failures):return lifecycle=='ACTIVE' and failures<5

def decide(kind,lifecycle,state,active,recovery_active=False):
 failures=state.get('failures_without_progress',state.get('failures',state.get('recovery_failures',0)))
 if isinstance(failures,dict):failures=state.get('recovery_failures',0)
 if lifecycle!='ACTIVE':return 'preserve-inactive'
 if state.get('phase') in {'PAUSED_RETRIES_PENDING','pending-recovery','STAGING_BLOCKED'}:return 'targeted-fix-required'
 if (state.get('phase') or '').startswith('PAUSED_') or state.get('phase') in {'PENDING_DIAGNOSIS','PENDING_RECOVERY_PAUSED'}:return 'targeted-fix-required'
 if kind.startswith('gemma_grpo'):return 'supervise-gemma-grpo'
 if kind=='gemma_sft_evaluation':return 'supervise-evaluation'
 if recovery_active:return 'recovery-in-progress'
 return 'supervise-monitor' if active else 'dispatch-recovery'

def snapshot(config,apply=False):
 db=Database();lives={k:dict(v) for k,v in db.experiment_states().items()};rows=ExternalRuns(db).rows();report={'at':time.time(),'mode':'manage' if apply else 'inspect','workloads':{},'actions':[]}
 for kind,spec in config['workloads'].items():
  eid=spec['experiment_id'];root=Path(spec['root']);active=[r for r in rows if r['experiment_id']==eid and r['state'] in ACTIVE]
  lifecycle=lives.get(eid,{}).get('lifecycle','UNREGISTERED')
  path=root/('controller-state.json' if (kind=='qwen3vl' or kind.startswith('gemma_grpo')) else 'monitor-state.json' if kind=='deepscaler' else 'state.json')
  try:
   state=read(path);recovering=kind=='deepscaler' and any(unit_state(u) in {'active','activating'} for u in ['jobman-deepscaler-recovery.service','jobman-deepscaler-staging-resume.service'])
   decision=decide(kind,lifecycle,state,bool(active),recovering)
   gaps=preflight.missing(kind,root)+[f for f in preflight.child_preflight_gaps(root) if f not in preflight.missing(kind,root)]
   if gaps:decision='targeted-fix-required'
   item={'experiment_id':eid,'lifecycle':lifecycle,'decision':decision,'phase':state.get('phase'),'state_path':str(path),'state_modified_at':path.stat().st_mtime if path.exists() else None,'placements':[{'run_id':r['run_id'],'resource_id':r['resource_id'],'tpu':r['tpu_name'],'state':r['state']} for r in active]}
   if gaps:item['blocker']='Preflight: workload root is missing '+', '.join(gaps)+'; fix the directory, nothing is supervised or relayed until then'
   if kind=='qwen3vl':
    item.update(optimizer_step=state.get('optimizer_step'),progress_at=state.get('last_progress_at'),failures_without_progress=state.get('failures_without_progress'),durable_checkpoint_step=state.get('durable_checkpoint',{}).get('step'),hf_publication_enabled='on-demand regional recovery',continuation=read(root/'capacity-continuation.json'))
    if decision=='supervise-monitor':
     item['unit']=ensure('geo3k-parity-20260919-controller.service',apply,report['actions'])
     item['loss_watch']=ensure('geo3k-parity-20260919-idle-continuation.service',apply,report['actions'])
    elif decision=='dispatch-recovery':
     history=[r for r in rows if r['experiment_id']==eid]
     if stale_loss_block(item['continuation'],history):
      item['continuation']=dict(phase='pending-capacity',at=time.time(),reason='Previous claim authoritatively LOST; stale observer race reconciled')
      if apply:write(root/'capacity-continuation.json',item['continuation'])
     if item['continuation'].get('phase')=='blocked':item['decision']='targeted-fix-required'
     else:item['unit']=ensure('geo3k-parity-20260919-idle-continuation.service',apply,report['actions'])
   elif kind=='deepscaler':
    item.update(optimizer_step=state.get('last_progress_step'),progress_at=state.get('progress_observed_at'),failures_without_progress=state.get('failures'),durable_checkpoint_step=state.get('last_durable_step'),dispatch=read(db.root/'deepscaler-recovery-status.json'))
    if decision=='supervise-monitor':item['unit']=ensure('jobman-deepscaler-v6e32-20260919.service',apply,report['actions'])
    elif decision=='dispatch-recovery':item['unit']=ensure('jobman-deepscaler-dispatch.service',apply,report['actions'])
   elif kind.startswith('gemma_grpo'):
    evidence=read(root/'workers-latest.json');verification=read(root/'resume-verification.json');publication=read(root/'publication-state.json')
    item.update(optimizer_step=state.get('last_optimizer_step'),current_worker_step=state.get('optimizer_step'),resume_step=spec['resume_step'],total_optimizer_steps=spec['total_optimizer_steps'],failures_without_progress=state.get('failures_without_progress'),reason=state.get('reason') if state.get('phase') not in {'TRAINING','INITIALIZING','STAGING_RUNTIME'} else None,worker_evidence_at=evidence.get('at'),restore_verification=verification,publication={'phase':publication.get('phase'),'at':publication.get('at')},workers=[{'worker':i,'active':w.get('active'),'progress':w.get('progress'),'fatal_error':w.get('fatal_error')} for i,w in enumerate(evidence.get('workers',[]))])
    if decision=='supervise-gemma-grpo':
     item['unit']=ensure(spec['recovery_unit'],apply,report['actions'])
     item['publication_unit']='disabled' if spec.get('publication_enabled') is False else unit_state(spec['publication_unit']) if publication.get('phase') in {'PENDING_DIAGNOSIS','COMPLETE'} else ensure(spec['publication_unit'],apply,report['actions'])
     if publication.get('phase')=='PENDING_DIAGNOSIS':item['publication']['blocker']='Publisher failed; targeted diagnosis required'
   else:
    item.update(checkpoint_steps=spec['checkpoint_steps'],datasets=spec['datasets'],summary=read(root/'summary.json'),recovery_failures=state.get('recovery_failures',0),paused_steps=state.get('paused_steps',{}),workers=[{'step':w['step'],'completed':w.get('completed',0),'last_progress_at':w.get('last_progress_at'),'retired':w.get('retired',False),'phase':(w.get('progress') or {}).get('phase'),'observation_error':w.get('observation_error')} for w in state.get('workers',{}).values()])
    if decision=='supervise-evaluation':item['unit']=ensure('gemma-eval-minishards-20260919.service',apply,report['actions'])
   report['workloads'][kind]=item
  except Exception as exc:report['workloads'][kind]={'experiment_id':eid,'decision':'controller-error','error':str(exc),'at':time.time()}
 return report

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');parser.add_argument('--inspect',action='store_true');args=parser.parse_args()
 with (ROOT/'controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  previous=None;code=preflight.code_fingerprint(ROOT);started=time.time()
  while True:
   config=read(ROOT/'config.json');assert config.get('schema')==1
   if preflight.code_fingerprint(ROOT)!=code:
    write(ROOT/'status.json',dict(read(ROOT/'status.json'),controller_restart={'at':time.time(),'reason':'controller code changed on disk; exiting so systemd restarts it on the current code'}));print('controller code changed on disk; exiting for restart',flush=True);return
   if not config.get('enabled'):return
   capacity=None
   if not args.inspect and config.get('name_based_capacity_discovery'):
    from rebecca_capacity import scan
    capacity=scan(max_age=60,register=True)
   report=snapshot(config,apply=not args.inspect)
   report['controller']={'code_sha':code,'started_at':started,'pid':os.getpid()}
   if capacity is not None:report['capacity_discovery']={'at':capacity['at'],'matching_nodes':len(capacity['nodes']),'matching_queued_resources':len(capacity.get('queued_resources',[])),'v6e32_queued_resources':sum(any(n.get('node',{}).get('acceleratorType')=='v6e-32' for n in q.get('tpu',{}).get('nodeSpec',[])) for q in capacity.get('queued_resources',[])),'verified_idle':[r['node']['name'] for r in capacity['nodes'] if r['verified_idle']],'errors':capacity['errors']}
   if not args.inspect and config.get('checkpoint_relays'):
    from relay_manager import tick as relay_tick
    report['checkpoint_relays']=relay_tick(config)
    from regional_bridge_dispatch import tick as regional_tick
    report['regional_publications']=regional_tick(config)
   write(ROOT/'status.json',report)
   significant={k:{x:v.get(x) for x in ['decision','phase','optimizer_step','durable_checkpoint_step','paused_steps','error']} for k,v in report['workloads'].items()}
   if significant!=previous:
    with (ROOT/'events.jsonl').open('a') as out:out.write(json.dumps({'at':report['at'],'workloads':significant})+'\n')
    print(json.dumps(significant),flush=True);previous=significant
   if args.once:return
   time.sleep(config['interval_seconds'])
if __name__=='__main__':main()
