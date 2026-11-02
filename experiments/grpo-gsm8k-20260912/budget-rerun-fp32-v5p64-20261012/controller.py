
import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
"""Idle-only eight-host production launcher; resume the same checkpoint root after preemption."""
import json,sys,time,subprocess,shlex,fcntl,hashlib,tarfile,io,netrc,concurrent.futures,yaml,traceback
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.board_probe import _known_host_aliases
P=Path(__file__).parent;G=P.parent;TPU_USER='rebecca';TPU_HOME='/home/'+TPU_USER;TPU_P=TPU_HOME+'/'+str(P.relative_to(Path.home()));PLAN=json.loads((P/'plan.json').read_text());E=PLAN['experiment_id'];DB=Database();STORE=ExternalRuns(DB);STATE={}
sys.path.insert(0,str(G))
from regional_plan import resolve as regional_plan, ZONES, RestorePending
ACTIVE={'RUNNING','UNKNOWN','LAUNCHING'}
# The first pass's shard SUCCEEDED at step 232; the user-requested 233rd update is claimed as its own shard.
SHARD='gsm8k-grpo-fp32-budget-rerun'
# First pass ended at step 232 (2026-10-03): train_rl filters prompts over 256 tokens (1 of the 7,473
# GSM8K train prompts) before slicing num_batches*32 rows, leaving 7,455 rows = 232 full batches. User
# 2026-10-03: finish step 233 -> resume from actor/232 with num_batches=234 (same shuffled stream, so the
# 233rd batch is the 31 dropped rows plus the next one); LR schedule unchanged at 233.
FINAL_STEP=233
sys.path.insert(0,str(P))
import layouts
def set_lifecycle(state, note):
 others=[r for r in STORE.rows(E) if r['state'] in ACTIVE and r['shard_id']!=SHARD]
 DB.set_experiment_lifecycle(E,'ACTIVE' if others else state,note=note)
def placement_conflict(r,rid):
 if r['state'] not in ACTIVE:return False
 if r['resource_id']==rid:return True
 # One logical run: at most one active placement for this experiment on any TPU type.
 return r['experiment_id']==E
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def save():atomic(P/'controller-state.json',STATE)
def status(phase,**kw):
 STATE.update(phase=phase,observed_at=time.time(),**kw);save();print(json.dumps(dict(phase=phase,**kw),default=str)[:2000],flush=True)
def cloud():
 nodes=[]
 explicit=set(PLAN.get('capacity_policy',{}).get('explicit_nodes',[])) if explicit_nodes_eligible() else set()
 for zone in list(ZONES)+['us-east5-a','us-central1-a']:
  p=subprocess.run(['gcloud','compute','tpus','tpu-vm','list','--project=vision-mix','--zone='+zone,'--format=json'],capture_output=True,text=True,timeout=45)
  if p.returncode:raise RuntimeError(p.stderr[-900:])
  nodes.extend(n for n in json.loads(p.stdout) if 'rebecca' in n['name'].split('/')[-1].lower() or n['name'].split('/')[-1] in explicit)
 return nodes
def explicit_nodes_eligible():
 # A user-designated node joins the candidate set only after the fp32 smoke on it finished cleanly.
 policy=PLAN.get('capacity_policy',{})
 if not policy.get('explicit_nodes_approved'):return False   # user go after reviewing the smoke
 gate=policy.get('explicit_node_gate')
 if not gate:return True
 try:return json.loads(Path(gate).read_text()).get('phase')=='SMOKE_COMPLETE'
 except Exception:return False
def trust(n):
 try:return _known_host_aliases(n,8,Path('/home/rebecca/.ssh/google_compute_known_hosts'))
 except ValueError as e:
  if 'missing' not in str(e):raise
  subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU_USER+'@'+n['name'].split('/')[-1],'--project=vision-mix','--zone='+n['name'].split('/')[3],'--worker=all','--ssh-key-file=/home/rebecca/.ssh/google_compute_engine','--quiet','--command=true'],capture_output=True,text=True,check=True,timeout=120)
  return _known_host_aliases(n,8,Path('/home/rebecca/.ssh/google_compute_known_hosts'))
def ssh(n,w):
 a=_known_host_aliases(n,8,Path('/home/rebecca/.ssh/google_compute_known_hosts'))[w];e=n['networkEndpoints'][w];ip=e.get('accessConfig',{}).get('externalIp') or e['ipAddress']
 return ['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+a,'-o','ConnectTimeout=15',TPU_USER+'@'+ip]
def remote(n,w,code,data=None,timeout=45):
 p=subprocess.run(ssh(n,w)+['python3 -c '+shlex.quote(code)],input=json.dumps(data) if data is not None else None,text=True,capture_output=True,timeout=timeout)
 if p.returncode:raise RuntimeError(f'worker{w}: '+p.stderr[-1400:]+p.stdout[-1400:])
 return json.loads(p.stdout)
def parallel(fn):
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:return list(ex.map(fn,range(8)))
def idle(n):
 code="import glob,subprocess,json;d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);print(json.dumps(dict(devices=len(d),idle=len(d)==4 and p.returncode==1 and not p.stdout and not p.stderr)))"
 return parallel(lambda w:remote(n,w,code))
def bundle():
 dest=P/'deployment.tar'
 with tarfile.open(dest,'w') as t:
  names=['regional_restore.py','maxtext_source.py','maxtext-source-manifest.json','recipe-files.json','plan.json','prepare_and_run.sh','exec_plan.py','materialize.py','gemma_production_entry_20260919.py','gemma_production_safe_transfer.py','gemma_production_kernel_contract.py','gemma_serial_residency.py','gemma_split_train_step.py','gemma_intermediate_cache.py','gemma_bounded_init.py','gemma_direct_sync_guard.py','gemma_rollout_ownership.py','gemma_shard_input_fix.py','memory_kind_transfer.py','memory_diagnostic.py','tracked_entry.py','gemma_rollout_audit.py','layouts.py','budget_metrics.py','gemma_grpo_budget.py']
  for name in names:t.add(P/name,arcname=str((P/name).relative_to('/home/rebecca')))
  t.add(P/'maxtext-overlay',arcname=str((P/'maxtext-overlay').relative_to('/home/rebecca')))  # MaxText from GitHub plus these (maxtext_source.py)
  t.add(G/'tpu_inference-0.0.0.post2.tar.gz',arcname=str((P/'tpu_inference-0.0.0.post2.tar.gz').relative_to('/home/rebecca')))
  for name in ['runtime_patch.py','memory_diagnostic.py','host_offload.py']:t.add(G/name,arcname=str((G/name).relative_to('/home/rebecca')))
  assets=Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets')
  for name in ['config.json','generation_config.json','model.safetensors.index.json','processor_config.json','tokenizer.json','tokenizer_config.json']:t.add(assets/name,arcname=str((assets/name).relative_to('/home/rebecca')))
 return dest
def stage(n,resolved):
 tar=bundle()
 with tarfile.open(tar) as archive:
  manifest={m.name:hashlib.sha256(archive.extractfile(m).read()).hexdigest() for m in archive.getmembers() if m.isfile() and not m.name.endswith('/plan.json')}
 verify_code="import sys,json,pathlib,hashlib;q=json.load(sys.stdin);base=pathlib.Path('"+TPU_HOME+"');bad=[name for name,digest in q['manifest'].items() if not (base/name).is_file() or hashlib.sha256((base/name).read_bytes()).hexdigest()!=digest];assert not bad,bad;sys.path.insert(0,q['root']);import regional_restore;assert callable(regional_restore.seed);print(json.dumps({'verified_files':len(q['manifest'])}))"
 auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
 def worker(w):
  with tar.open('rb') as f:
   p=subprocess.run(ssh(n,w)+['tar -C '+TPU_HOME+' -xf -'],stdin=f,capture_output=True,timeout=180);assert p.returncode==0,p.stderr[-1000:]
  code="import pathlib,netrc,json,sys,os;q=json.load(sys.stdin);p=pathlib.Path('"+TPU_HOME+"/.netrc');a=netrc.netrc(str(p)).authenticators('api.wandb.ai') if p.exists() else None;assert not a or a[2]==q['password'];\nif not p.exists():\n fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\\n login '+q['login']+'\\n password '+q['password']+'\\n')\nprint('{}')"
  # A reused host may hold another W&B key in ~/.netrc: leave it; the key travels in the unit env (WANDB_API_KEY).
  remote(n,w,"import sys,json,pathlib;q=json.load(sys.stdin);pathlib.Path(q['path']).write_text(json.dumps(q['plan']));print('{}')",dict(path=TPU_P+'/plan.json',plan=resolved));proof=remote(n,w,verify_code,dict(manifest=manifest,root=TPU_P),timeout=90);return dict(worker=w,staged=True,verification=proof)
 return parallel(worker)
def reserved_elsewhere(rid):
 """Fail closed: launch only on capacity the board shows unreserved or reserved for this experiment."""
 import urllib.request
 try:
  with urllib.request.urlopen('http://127.0.0.1:8787/api/snapshot',timeout=25) as r:snap=json.load(r)
  row=next(x for x in snap['resources'] if x['resource_id']==rid)
 except Exception as exc:
  status('PENDING_CAPACITY',reason='Board reservation unavailable for '+rid+': '+str(exc)[:200]);return True
 owner=(row.get('reservation') or {}).get('experiment_id')
 assigned=[e['id'] for e in yaml.safe_load(default_registry_path(DB).read_text())['experiments'] if rid in e.get('assigned_resource_ids',[])]
 # Central capacity_reservations (e.g. Qwen3.5 on east5-v5p64-extra-20260915:0) hold while their supervisor is active.
 try:
  sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920');import staging_reservations
  held=staging_reservations.reservations()
 except Exception as exc:
  status('PENDING_CAPACITY',reason='Central reservations unavailable: '+str(exc)[:200]);return True
 central=[x for name,x in held.items() if name==row.get('tpu_name')]
 others=[x for x in [owner]+assigned+central if x and x!=E]
 if others:status('PENDING_CAPACITY',reason=rid+' is reserved for '+', '.join(sorted(set(others))));return True
 return False
PRIORITY_RUNS=[G/'rlzero-beta0-fp32-20261016',G/'rlzero-beta0-fp32-r2-20261019']
def yields_to_priority():
 """User 2026-10-16: the KL-off RL-Zero runs go first on shared capacity (2026-10-20, Fable review: both r1 and its replicate r2).
 Yield while any of their controllers is live and has no placement."""
 for d in PRIORITY_RUNS:
  try:s=json.loads((d/'controller-state.json').read_text())
  except Exception:continue
  if time.time()-float(s.get('observed_at',0))>900 or s.get('attempt') or s.get('phase')=='TRAINING_COMPLETE':continue
  status('PENDING_CAPACITY',reason='Yielding to the KL-off RL-Zero run '+d.name+' (user priority) while it waits for capacity');return True
 return False
def launch(n,rid):
 if PLAN.get('migration',{}).get('status')=='AWAITING_EXPERIMENT_SELECTION':
  status('AWAITING_EXPERIMENT_SELECTION',reason='Existing base experiment is active on Europe v6e-16');return
 if not retry_permitted(STATE,n):save();return
 save()
 if reserved_elsewhere(rid):return   # idle capacity reserved for another experiment is not ours to take
 if yields_to_priority():return
 trust(n);evidence=idle(n)
 if not all(x['idle'] for x in evidence):return
 for r in STORE.rows():
  if r['resource_id']==rid and r['state'] in ACTIVE:STORE.observe(r['claim_token'],'ABSENT',detail='Exact all-eight-worker idle evidence before user-requested Gemma RLVR placement')
 if any(placement_conflict(r,rid) for r in STORE.rows()):return
 status('STAGING_DEPLOYMENT',target=n['name'],resource_id=rid)
 resolved=layouts.apply(regional_plan(PLAN,STATE,n,P),n['acceleratorType'])
 stage(n,resolved)
 if not all(x['idle'] for x in idle(n)):status('PENDING_CAPACITY',reason='Target became busy while staging');return
 with request_lock(DB.root):
  registry=default_registry_path(DB);data=yaml.safe_load(registry.read_text());
  if any(other['id']!=E and rid in other.get('assigned_resource_ids',[]) for other in data['experiments']):
   status('PENDING_CAPACITY',reason='Resource became assigned to another experiment before claim');return
  if any(placement_conflict(r,rid) for r in STORE.rows()):return
  e=next(v for v in data['experiments'] if v['id']==E);e['assigned_resource_ids']=list(dict.fromkeys(e.get('assigned_resource_ids',[])+[rid]));BoardRegistry.model_validate(data);tmp=registry.with_suffix('.tmp');tmp.write_text(yaml.safe_dump(data,sort_keys=False));tmp.replace(registry)
  DB.set_experiment_lifecycle(E,'ACTIVE',note='Instrumented budget re-run (fresh start) of the fp32 stop-turn GRPO on '+n['acceleratorType']+'; batch32, bf16 compute, base recipe; '+str(P/'plan.json'))
  DB.register_experiment_shards(E,[SHARD])
  c=STORE.claim(E,SHARD,rid,expected_tpu_name=n['name'].split('/')[-1])
 # A region-local resume restarts from an earlier committed step: lower the progress
 # baseline only once the placement is claimed, and record the steps given up.
 if resolved.get('regional_fallback'):STATE.setdefault('regional_fallbacks',[]).append(dict(resolved['regional_fallback'],at=time.time()));STATE['last_optimizer_step']=resolved['regional_fallback']['to_step']
 STATE['attempt']=dict(node=n,resource_id=rid,claim=c,started_at=time.time(),resolved_plan=resolved);STATE['additional_attempt_authorized']=False;save()
 code="""import json,sys,pathlib,subprocess,glob,hashlib
q=json.load(sys.stdin);p=q['plan'];r=pathlib.Path(q['root']);w=q['worker'];d=glob.glob('/dev/vfio/[0-9]*');x=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);assert len(d)==4 and x.returncode==1 and not x.stdout and not x.stderr
assert hashlib.sha256((r/'gemma_production_entry_20260919.py').read_bytes()).hexdigest()==p['entry_sha256']
for suffix in ['.log','.status.json','.ready.json','.audit']:
 old=r/(p['job_id']+'.worker-'+str(w)+suffix)
 if old.exists():old.rename(old.with_name(old.name+'.before-'+q['run']))
env=dict(p['env'],TPU_NAME=q['name'],GRPO_WORKER=str(w),GRPO_RUN_ID=q['run'],WANDB_RESUME='allow',**({'WANDB_API_KEY':q['wandb_key']} if q.get('wandb_key') else {}));unit='gemma-rlvr32-'+q['run'][:12]+'-w'+str(w)
cmd=['sudo','-n','systemd-run','--collect','--uid=rebecca','--unit='+unit,'--property=WorkingDirectory='+str(r),'--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576']+['--setenv='+k+'='+v for k,v in env.items()]
_unit=next(x.split('=',1)[1] for x in cmd if x.startswith('--unit='))
subprocess.run((['sudo','-n'] if 'sudo' in cmd else [])+['systemctl']+(['--user'] if '--user' in cmd else [])+['reset-failed',_unit],capture_output=True,text=True)
cmd+=['python3',str(r/'tracked_entry.py'),'--log',str(r/(p['job_id']+'.worker-'+str(w)+'.log')),'--status',str(r/(p['job_id']+'.worker-'+str(w)+'.status.json')),'--run-id',q['run'],'--job-id',p['job_id'],'--worker',str(w),'--total-steps','233','--wandb-project','gsm8k-grpo-maxtext-tunix','--wandb-run-name',p['job_id'],'--','bash',str(r/'prepare_and_run.sh')]
x=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert x.returncode==0,x.stderr;print(json.dumps(dict(worker=w,unit=unit)))
"""
 wandb_key=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai')[2]
 receipts=parallel(lambda w:remote(n,w,code,dict(plan=resolved,root=TPU_P,worker=w,name=n['name'].split('/')[-1],run=c['run_id'],wandb_key=wandb_key)))
 STATE['attempt']['workers']=receipts;save();STORE.observe(c['claim_token'],'RUNNING',detail=json.dumps(dict(phase='STAGING_RUNTIME',tracking=dict(schema_version=1,root=TPU_P,job_id=PLAN['job_id'],total_steps=233,wandb_project='gsm8k-grpo-maxtext-tunix',wandb_run_name=PLAN['job_id']))));status('STAGING_RUNTIME',workers=receipts)
def observe(a):
 code="""import pathlib,json,sys,subprocess
q=json.load(sys.stdin);r=pathlib.Path(q['root']);w=q['worker'];j=q['job'];paths={'status':r/(j+'.worker-'+str(w)+'.status.json'),'progress':r/(j+'.worker-'+str(w)+'.audit/production-progress.json'),'ready':r/(j+'.worker-'+str(w)+'.ready.json')};out={k:json.loads(p.read_text()) if p.exists() else None for k,p in paths.items()};p=r/(j+'.worker-'+str(w)+'.log');f=p.open('rb') if p.exists() else None;f.seek(max(0,p.stat().st_size-65536)) if f else None;out['tail']=f.read().decode('utf-8','replace')[-20000:] if f else '';f.close() if f else None;out['active']=subprocess.run(['systemctl','is-active','--quiet','gemma-rlvr32-'+q['run'][:12]+'-w'+str(w)]).returncode==0;print(json.dumps(out))
"""
 return parallel(lambda w:remote(a['node'],w,code,dict(root=TPU_P,worker=w,job=PLAN['job_id'],run=a['claim']['run_id'])))
def capture_provenance(a):
 """Copy worker 0's runtime provenance off the TPU once per attempt.

 The runtime manifest is otherwise written only to the worker's disk, so when a
 behaviour change coincides with a restart (the v5p64 KL jump at attempt
 3bd8eb) there is nothing left to diff once the node is gone.
 """
 if a.get('provenance_saved'):return
 audit=TPU_P+'/'+PLAN['job_id']+'.worker-0.audit/'
 def fetch(name):
  try:
   p=subprocess.run(ssh(a['node'],0)+['cat '+shlex.quote(audit+name)],capture_output=True,text=True,timeout=60)
   return p.stdout if p.returncode==0 and p.stdout.strip() else None
  except Exception:return None
 manifest=fetch('runtime-provenance.json')
 if manifest is None:return   # written once the rollout engine is up; retry next poll
 got={'runtime-provenance.json':manifest}
 for name in ('resolved-trainer.json','resolved-sampler.json','resolved-kernel-contract.json','resolved-vllm-adapter.json'):
  text=fetch(name)
  if text is not None:got[name]=text
 d=P/'provenance'/a['claim']['run_id'][:12];d.mkdir(parents=True,exist_ok=True)
 for name,text in got.items():(d/name).write_text(text)
 try:digest=json.loads(manifest).get('manifest_hash')
 except Exception:digest=None
 a['provenance_saved']=dict(at=time.time(),dir=str(d),manifest_hash=digest,files=sorted(got));save()
LOG_HEAD,LOG_TAIL=1<<20,8<<20  # bytes kept per worker log: at most 72 MB per failure across 8 workers
def archive_worker_logs(a):
 """Copy worker logs (head+tail when large) off the TPU before the node can disappear. A 2500-char
 tail is not failure evidence: the host holding the real traceback is routinely
 deleted before anyone reads the snapshot."""
 d=P/'failures'/a['claim']['run_id'][:12];d.mkdir(parents=True,exist_ok=True)
 def one(w):
  out=d/('worker-%d.log'%w)
  try:
   # Head (startup/config) and tail (traceback) only: an uncapped cat of 8 long logs is unmetered egress once the controller is off GCP
   f=shlex.quote(TPU_P+'/'+PLAN['job_id']+'.worker-'+str(w)+'.log')
   cmd='s=$(stat -c %%s %s); if [ "$s" -gt %d ]; then head -c %d %s; printf "\\n[... %%d bytes omitted by archive_worker_logs ...]\\n" $((s-%d)); tail -c %d %s; else cat %s; fi'%(f,LOG_HEAD+LOG_TAIL,LOG_HEAD,f,LOG_HEAD+LOG_TAIL,LOG_TAIL,f,f)
   p=subprocess.run(ssh(a['node'],w)+[cmd],capture_output=True,text=True,errors='replace',timeout=300)
   out.write_text(p.stdout if p.returncode==0 else 'ARCHIVE FAILED rc=%d\n%s'%(p.returncode,p.stderr[-4000:]))
  except Exception as exc:out.write_text('ARCHIVE FAILED: '+str(exc)[:4000])
  return out.stat().st_size
 try:sizes=parallel(one)
 except Exception as exc:sizes=['parallel failed: '+str(exc)[:200]]
 atomic(d/'archive.json',dict(at=time.time(),run_id=a['claim']['run_id'],node=a['node']['name'],bytes=list(sizes)))
 return str(d)
def failure_diagnosis(archive,limit=6):
 """Last error-looking lines of each archived worker log: the notification payload, not the evidence."""
 import re
 out={}
 for log in sorted(Path(archive).glob('worker-*.log')):
  lines=[l.strip()[:300] for l in log.read_text(errors='replace').splitlines() if re.search(r'Error|Traceback|RESOURCE_EXHAUSTED|Killed|exit code|FAILED|Exception',l)]
  if lines:out[log.stem]=lines[-limit:]
 return out
def observe_absence(attempt,detail):
 # The independent observer can finalize LOST before this controller sees it.
 # Reuse that terminal observation instead of submitting an invalid heartbeat.
 row=next((r for r in STORE.rows() if r['run_id']==attempt['claim']['run_id']),None)
 if row is not None and row['state']=='LOST':return row
 return STORE.observe(attempt['claim']['claim_token'],'ABSENT',detail=detail)
def maintenance_since(node,since):
 """True when Cloud reports a maintenance event after `since`, even once health is back."""
 import re,datetime
 m=re.search(r'maintenance event at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)',(node or {}).get('healthDescription') or '')
 at=datetime.datetime.fromisoformat(m.group(1)).replace(tzinfo=datetime.timezone.utc).timestamp() if m else None
 return at if at is not None and at>=since else None
MAINTENANCE_WINDOW=2*3600
def maintenance_recent(a):
 seen=a.get('infrastructure_outage_seen')
 return seen is True or (isinstance(seen,(int,float)) and time.time()-seen<MAINTENANCE_WINDOW)
sys.path.insert(0,'/home/rebecca/controller');import controller_guard
GUARD=controller_guard.Guard(P,'gemma-grpo-fp32-budget-rerun.service',required=['plan.json', 'publish_checkpoint.py', 'budget_metrics.py', 'gemma_grpo_budget.py', 'recipe-files.json', 'layouts.py', 'gemma_production_entry_20260919.py', 'gemma_shard_input_fix.py', 'maxtext_source.py', 'maxtext-source-manifest.json', 'maxtext-overlay', '../regional_plan.py', '../regional_restore.py'],watch=[P/'controller.py',P/'layouts.py',P/'plan.json',G/'regional_plan.py',G/'regional_restore.py','/home/rebecca/controller/central-recovery-20260920/instance_retry.py'])
def main():
 global STATE
 lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 GUARD.preflight()
 STATE=json.loads((P/'controller-state.json').read_text()) if (P/'controller-state.json').exists() else dict(failures_without_progress=0,additional_attempt_authorized=True,last_optimizer_step=0)
 if not STATE.get('retry_instance_id_failures_without_progress'):
  previous=STATE.get('attempt') or next(iter(reversed(STATE.get('history',[]))),None)
  if previous:retry_select(STATE,previous['node']);save()
 while True:
  try:
   GUARD.tick()
   if STATE.get('attempt'):retry_select(STATE,STATE['attempt']['node']);save()
   nodes=cloud();a=STATE.get('attempt')
   if a:
    matching=next((n for n in nodes if n['name']==a['node']['name'] and str(n['id'])==str(a['node']['id'])),None)
    if not matching:
     check=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',a['node']['name'].split('/')[-1],'--project=vision-mix','--zone='+a['node']['name'].split('/')[3],'--format=json'],capture_output=True,text=True,timeout=40)
     if check.returncode and 'NOT_FOUND' in check.stderr:
      row=observe_absence(a,'Exact Cloud TPU NOT_FOUND; preserve same full-state checkpoint root for recovery')
      if row['state']=='LOST':
       STATE.setdefault('history',[]).append(a);STATE.pop('attempt');status('PENDING_RECOVERY',lost_after_step=STATE['last_optimizer_step'])
     else:status('OBSERVATION_UNAVAILABLE',reason='Cloud node not currently visible; no replacement launched')
    elif matching.get('state')=='PREEMPTED':
     row=observe_absence(a,json.dumps({'capacity_recovery':{'vm_state':'PREEMPTED','observed_at':time.time()}}))
     if row['state']=='LOST':
      STATE.setdefault('history',[]).append(a);STATE.pop('attempt');status('PENDING_RECOVERY',reason='Preemption excluded from retry budget')
    elif matching.get('health')=='UNHEALTHY_MAINTENANCE':
     a['infrastructure_outage_seen']=time.time()
     status('WAITING_TPU_MAINTENANCE',reason='Cloud reports UNHEALTHY_MAINTENANCE; do not infer worker idleness or launch a duplicate')
    else:
     at=maintenance_since(matching,a.get('started_at',0))
     if at and not maintenance_recent(a):a['infrastructure_outage_seen']=at
     workers=observe(a);atomic(P/'workers-latest.json',dict(at=time.time(),workers=workers))
     try:capture_provenance(a)
     except Exception as exc:a['provenance_error']=str(exc)[:300]
     steps=[int((w.get('progress') or {}).get('optimizer_step',0)) for w in workers];step=min(steps)
     if not a.get('production_released') and all(w['active'] and (w.get('ready') or {}).get('run_id')==a['claim']['run_id'] for w in workers):
      code="import pathlib,json,sys;q=json.load(sys.stdin);p=pathlib.Path(q['path']);t=p.with_suffix('.tmp');t.write_text(json.dumps({'run_id':q['run_id']}));t.replace(p);print('{}')"
      parallel(lambda w:remote(a['node'],w,code,dict(path=str(P/('start-'+a['claim']['run_id']+'.json')),run_id=a['claim']['run_id'])))
      a['production_released']=True;save()
     if step>STATE['last_optimizer_step']:STATE['last_optimizer_step']=step;STATE['failures_without_progress']=0
     if any(not w['active'] for w in workers):
      if step>=FINAL_STEP and all((w.get('status') or {}).get('exit_code')==0 for w in workers):
       status('TRAINING_FINISHED_VERIFYING_CHECKPOINT',optimizer_step=step)
       code="import pathlib,json,hashlib,urllib.request;from google.cloud import storage;r=pathlib.Path("+repr(str(P))+ ");config=json.loads((r/("+repr(PLAN['job_id'])+"+'.worker-0.audit/resolved-trainer.json')).read_text());uri=config['checkpoint_dir'].rstrip('/')+'/actor/"+str(FINAL_STEP)+"';region=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1].rsplit('-',1)[0];bucket={'europe-west4':'rebecca_europe_west4','us-east5':'rebecca_east5','us-central1':'rebecca_central1'}[region];assert uri.startswith('gs://'+bucket+'/');b=storage.Client().bucket(bucket);b.reload();assert b.location.upper()==region.upper();name=uri.split('/',3)[3]+'/_CHECKPOINT_METADATA';blob=b.blob(name);raw=blob.download_as_bytes();m=json.loads(raw);assert m.get('commit_timestamp_nsecs') and {'model_params','optimizer_state'}<=set(m.get('item_handlers',{}));print(json.dumps(dict(uri=uri,metadata_sha256=hashlib.sha256(raw).hexdigest(),generation=blob.generation,optimizer_step=233,restore_verified=False)))"
       # The verified Europe worker performs the direct metadata read.
       cmd='JAX_PLATFORMS=cpu '+TPU_HOME+'/grpo-gsm8k-runtime/venv/bin/python -c '+shlex.quote(code)
       v=subprocess.run(ssh(a['node'],0)+[cmd],capture_output=True,text=True,timeout=60);assert v.returncode==0,v.stderr[-1200:];receipt=json.loads(v.stdout);atomic(P/'completion.json',receipt)
       STORE.observe(a['claim']['claim_token'],'SUCCEEDED',detail=json.dumps(dict(phase='TRAINING_COMPLETE',**receipt)),output_uri=receipt['uri'],output_checksum=receipt['metadata_sha256']);set_lifecycle('COMPLETED',note='All eight workers reached the final optimizer step and committed full-state final checkpoint verified; '+receipt['uri']);status('TRAINING_COMPLETE',checkpoint=receipt);return
      archive=archive_worker_logs(a)
      # Do not blindly rerun a deterministic failure or leave peers stuck in collectives.
      def stop(w):
       unit='gemma-rlvr32-'+a['claim']['run_id'][:12]+'-w'+str(w)
       return subprocess.run(ssh(a['node'],w)+['sudo -n systemctl stop '+unit],capture_output=True,text=True,timeout=45).returncode
      parallel(stop)
      if maintenance_recent(a):
       # Maintenance killed the workers: an infrastructure loss, not a training failure.
       observe_absence(a,json.dumps(dict(phase='PENDING_RECOVERY',cause='Cloud maintenance interrupted workers',workers=workers)))
       STATE.setdefault('capacity_interruptions',[]).append(dict(run_id=a['claim']['run_id'],state='MAINTENANCE',at=time.time(),log_archive=archive))
       STATE.setdefault('history',[]).append(a);STATE.pop('attempt')
       status('PENDING_RECOVERY',optimizer_step=STATE['last_optimizer_step'],reason='Cloud maintenance interrupted workers; resume same durable checkpoint after READY+IDLE')
       time.sleep(45);continue
      STATE['failures_without_progress']+=1
      # A recorded failure never by itself stops the run (AGENTS.md): keep the diagnosis and the
      # per-instance counter, archive the attempt and return to recovery. instance_retry.permitted
      # applies JOBMAN_RETRY_LIMIT when a blocking cap is wanted.
      diagnosis=failure_diagnosis(archive)
      STORE.observe(a['claim']['claim_token'],'ABSENT',detail=json.dumps(dict(phase='FAILED',workers=workers,diagnosis=diagnosis,log_archive=archive)))
      STATE.setdefault('failure_log',[]).append(dict(run_id=a['claim']['run_id'],at=time.time(),step=step,failures_without_progress=STATE['failures_without_progress'],log_archive=archive,diagnosis=diagnosis))
      STATE.setdefault('history',[]).append(a);STATE.pop('attempt')
      status('PENDING_RECOVERY',optimizer_step=STATE['last_optimizer_step'],reason='Production worker exited (failure %d without progress on this instance); peers stopped, logs archived; retrying from the durable checkpoint'%STATE['failures_without_progress'],log_archive=archive,diagnosis=diagnosis)
      time.sleep(45);continue
     STORE.observe(a['claim']['claim_token'],'RUNNING',detail=json.dumps(dict(phase='TRAINING' if step else 'INITIALIZING',optimizer_step=max(step,STATE['last_optimizer_step']),current_worker_step=step,observed_at=time.time(),tracking=dict(root=str(P),job_id=PLAN['job_id'],total_steps=233,wandb_url=PLAN.get('wandb_url')),workers=workers)))
     # Report the last measured step, not this attempt's pre-update worker value (0 while restoring).
     status('TRAINING' if step else 'INITIALIZING',optimizer_step=max(step,STATE['last_optimizer_step']),current_worker_step=step)
   else:
    candidates=[n for n in nodes if n.get('acceleratorType') in layouts.LAYOUTS and n['name'].split('/')[3] in layouts.LAYOUTS[n['acceleratorType']]['zones'] and n.get('state')=='READY' and (n.get('health')=='HEALTHY' or (n.get('health') is None and n['name'].split('/')[-1] in PLAN.get('capacity_policy',{}).get('explicit_nodes',[]))) and len(n.get('networkEndpoints',[]))==8]   # user-designated nodes report no health field
    with DB.transaction() as con:observations=[r['id'] for r in con.execute('SELECT id FROM resources')]
    ids={}
    for rid in observations:
     identity=DB.resource_observation_identity(rid)
     if identity and identity.get('accelerator') in layouts.LAYOUTS and identity.get('zone') in layouts.LAYOUTS[identity['accelerator']]['zones']:ids[identity['tpu_name']]=rid
    # Prefer the v5p-64 (proven layout, large HBM), then the planned resource.
    candidates.sort(key=lambda n:(n.get('acceleratorType')!='v5p-64',ids.get(n['name'].split('/')[-1])!=PLAN['resource_id']))
    status('PENDING_CAPACITY',requested_resource=PLAN['resource_id'],compatible_ready=len(candidates),provisioning='Existing requests remain managed by Jobman; this controller never provisions')
    for n in candidates:
     rid=ids.get(n['name'].split('/')[-1])
     if rid:
      try:launch(n,rid)
      except RestorePending as exc:status('WAITING_FOR_REGIONAL_CHECKPOINT',reason=str(exc));continue
     if STATE.get('attempt'):break
  except Exception as exc:
   status('CONTROLLER_ERROR',error=str(exc)[:1800]);atomic(P/'controller-error.json',dict(at=time.time(),traceback=traceback.format_exc()))
  time.sleep(45)
if __name__=='__main__':main()


