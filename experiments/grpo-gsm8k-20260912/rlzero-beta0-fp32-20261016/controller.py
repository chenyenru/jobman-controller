
import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
"""Idle-only launcher for the KL-off (beta=0) RL-Zero GRPO run on v5p-64, v5p-32 or v6e-32 in us-east5; resume the same checkpoint root after preemption."""
import json,sys,time,subprocess,shlex,fcntl,hashlib,tarfile,io,netrc,concurrent.futures,yaml,traceback
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.board_probe import _known_host_aliases
P=Path(__file__).parent;G=P.parent;PLAN=json.loads((P/'plan.json').read_text());E=PLAN['experiment_id'];DB=Database();STORE=ExternalRuns(DB);STATE={}
sys.path.insert(0,str(G))
from regional_plan import resolve as regional_plan, ZONES, RestorePending
ACTIVE={'RUNNING','UNKNOWN','LAUNCHING'}
SHARD=PLAN['shard_id']
# 233 updates as in RL-Zero: train_rl filters the one GSM8K train prompt over 256 tokens before slicing
# num_batches*32 rows, so num_batches=234 holds 233 full batches; the LR schedule is 233 steps.
FINAL_STEP=int(PLAN['total_steps'])
sys.path.insert(0,str(P))
import layouts
import kloff_priority as KP   # slice priority between the two KL-off runs (user 2026-10-19)
# Host count follows the TPU being used (v5p-64 / v6e-32: 8 hosts, v5p-32: 4 hosts).
def nworkers(n):return layouts.LAYOUTS[n['acceleratorType']]['workers']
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
 try:return _known_host_aliases(n,nworkers(n),Path('/home/rebecca/.ssh/google_compute_known_hosts'))
 except ValueError as e:
  if 'missing' not in str(e):raise
  subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',n['name'].split('/')[-1],'--project=vision-mix','--zone='+n['name'].split('/')[3],'--worker=all','--ssh-key-file=/home/rebecca/.ssh/google_compute_engine','--quiet','--command=true'],capture_output=True,text=True,check=True,timeout=120)
  return _known_host_aliases(n,nworkers(n),Path('/home/rebecca/.ssh/google_compute_known_hosts'))
def ssh(n,w):
 a=_known_host_aliases(n,nworkers(n),Path('/home/rebecca/.ssh/google_compute_known_hosts'))[w];e=n['networkEndpoints'][w];ip=e.get('accessConfig',{}).get('externalIp') or e['ipAddress']
 return ['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+a,'-o','ConnectTimeout=15','rebecca@'+ip]
def remote(n,w,code,data=None,timeout=45):
 p=subprocess.run(ssh(n,w)+['python3 -c '+shlex.quote(code)],input=json.dumps(data) if data is not None else None,text=True,capture_output=True,timeout=timeout)
 if p.returncode:raise RuntimeError(f'worker{w}: '+p.stderr[-1400:]+p.stdout[-1400:])
 return json.loads(p.stdout)
def parallel(fn,n):
 k=nworkers(n)
 with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:return list(ex.map(fn,range(k)))
def idle(n):
 code="import glob,subprocess,json;d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);print(json.dumps(dict(devices=len(d),idle=len(d)==4 and p.returncode==1 and not p.stdout and not p.stderr)))"
 return parallel(lambda w:remote(n,w,code),n)
def bundle():
 dest=P/'deployment.tar'
 with tarfile.open(dest,'w') as t:
  names=['regional_restore.py','source.tar.gz','recipe-files.json','plan.json','prepare_and_run.sh','exec_plan.py','materialize.py','gemma_production_entry_20260919.py','gemma_production_safe_transfer.py','gemma_production_kernel_contract.py','gemma_serial_residency.py','gemma_split_train_step.py','gemma_intermediate_cache.py','gemma_bounded_init.py','gemma_direct_sync_guard.py','gemma_rollout_ownership.py','gemma_shard_input_fix.py','memory_kind_transfer.py','memory_diagnostic.py','tracked_entry.py','gemma_rollout_audit.py','layouts.py','budget_metrics.py','gemma_grpo_budget.py']
  for name in names:t.add(P/name,arcname=str((P/name).relative_to('/home/rebecca')))
  t.add(G/'tpu_inference-0.0.0.post2.tar.gz',arcname=str((P/'tpu_inference-0.0.0.post2.tar.gz').relative_to('/home/rebecca')))
  for name in ['runtime_patch.py','memory_diagnostic.py','host_offload.py']:t.add(G/name,arcname=str((G/name).relative_to('/home/rebecca')))
  assets=Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets')
  for name in ['config.json','generation_config.json','model.safetensors.index.json','processor_config.json','tokenizer.json','tokenizer_config.json']:t.add(assets/name,arcname=str((assets/name).relative_to('/home/rebecca')))
 return dest
def stage(n,resolved):
 tar=bundle()
 with tarfile.open(tar) as archive:
  manifest={m.name:hashlib.sha256(archive.extractfile(m).read()).hexdigest() for m in archive.getmembers() if m.isfile() and not m.name.endswith('/plan.json')}
 verify_code="import sys,json,pathlib,hashlib;q=json.load(sys.stdin);base=pathlib.Path('/home/rebecca');bad=[name for name,digest in q['manifest'].items() if not (base/name).is_file() or hashlib.sha256((base/name).read_bytes()).hexdigest()!=digest];assert not bad,bad;sys.path.insert(0,q['root']);import regional_restore;assert callable(regional_restore.seed);print(json.dumps({'verified_files':len(q['manifest'])}))"
 auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
 def worker(w):
  with tar.open('rb') as f:
   p=subprocess.run(ssh(n,w)+['tar -C /home/rebecca -xf -'],stdin=f,capture_output=True,timeout=180);assert p.returncode==0,p.stderr[-1000:]
  code="import pathlib,netrc,json,sys,os;q=json.load(sys.stdin);p=pathlib.Path('/home/rebecca/.netrc');a=netrc.netrc(str(p)).authenticators('api.wandb.ai') if p.exists() else None;assert not a or a[2]==q['password'];\nif not p.exists():\n fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\\n login '+q['login']+'\\n password '+q['password']+'\\n')\nprint('{}')"
  # A reused host may hold another W&B key in ~/.netrc: leave it; the key travels in the unit env (WANDB_API_KEY).
  remote(n,w,"import sys,json,pathlib;q=json.load(sys.stdin);pathlib.Path(q['path']).write_text(json.dumps(q['plan']));print('{}')",dict(path=str(P/'plan.json'),plan=resolved));proof=remote(n,w,verify_code,dict(manifest=manifest,root=str(P)),timeout=90);return dict(worker=w,staged=True,verification=proof)
 return parallel(worker,n)
# Experiments that only borrow this run's slices and yield them on demand (never a reason to wait).
LENDEES={'gemma4-base-sampling-gsm8k-east5-helper-20261020'}
def reserved_elsewhere(rid,accelerator=None,node_name=None,quiet=False):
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
 others=[x for x in [owner]+assigned+central if x and x!=E and x not in LENDEES and not KP.may_borrow(E,x,accelerator,node_name)]
 if others:
  if not quiet:status('PENDING_CAPACITY',reason=rid+' is reserved for '+', '.join(sorted(set(others))))
  return True
 return False
def launch(n,rid):
 if PLAN.get('migration',{}).get('status')=='AWAITING_EXPERIMENT_SELECTION':
  status('AWAITING_EXPERIMENT_SELECTION',reason='Existing base experiment is active on Europe v6e-16');return
 if not retry_permitted(STATE,n):save();return
 save()
 if reserved_elsewhere(rid,n['acceleratorType'],n['name']):return   # idle capacity reserved for another experiment is not ours to take
 if KP.should_wait(E,n['acceleratorType']):status('PENDING_CAPACITY',reason='Waiting: the sibling KL-off run has more progress and needs this TPU type (user 2026-10-19)');return
 trust(n);evidence=idle(n)
 if not all(x['idle'] for x in evidence):return
 for r in STORE.rows():
  # Never fence the sibling KL-off run's claim (review 2026-10-20): its own controller closes it; until then placement_conflict waits.
  # A lendee's claim (the sampling helper) is fenced like any other once all hosts are idle.
  if r['resource_id']==rid and r['state'] in ACTIVE and not (r['experiment_id'] in KP.RUNS and r['experiment_id']!=E):STORE.observe(r['claim_token'],'ABSENT',detail='Exact all-worker idle evidence before user-requested KL-off RL-Zero placement')
 if any(placement_conflict(r,rid) for r in STORE.rows()):return
 status('STAGING_DEPLOYMENT',target=n['name'],resource_id=rid)
 resolved=regional_plan(PLAN,STATE,n,P)
 # 2026-10-20 fix: the resolved plan is built from the last attempt's plan, whose capacity_policy predates later layout additions
 # (the worker's layouts.py reads it), so the 10-19 v6e-64 attempt refused to start. Always carry the current policy and layouts.
 resolved=dict(resolved,capacity_policy=PLAN['capacity_policy'],layouts=PLAN.get('layouts'))
 resolved=layouts.apply(resolved,n['acceleratorType'])
 stage(n,resolved)
 if not all(x['idle'] for x in idle(n)):status('PENDING_CAPACITY',reason='Target became busy while staging');return
 with request_lock(DB.root):
  registry=default_registry_path(DB);data=yaml.safe_load(registry.read_text());
  if any(other['id']!=E and rid in other.get('assigned_resource_ids',[]) and not KP.may_borrow(E,other['id'],n['acceleratorType'],n['name']) for other in data['experiments']):
   status('PENDING_CAPACITY',reason='Resource became assigned to another experiment before claim');return
  for other in data['experiments']:   # a slice borrowed from the sibling KL-off run moves with the claim (one owner per resource)
   if other['id']!=E and rid in other.get('assigned_resource_ids',[]):other['assigned_resource_ids'].remove(rid);STATE.setdefault('borrowed',[]).append(dict(at=time.time(),resource_id=rid,from_experiment=other['id']))
  if any(placement_conflict(r,rid) for r in STORE.rows()):return
  e=next(v for v in data['experiments'] if v['id']==E);e['assigned_resource_ids']=list(dict.fromkeys(e.get('assigned_resource_ids',[])+[rid]));BoardRegistry.model_validate(data);tmp=registry.with_suffix('.tmp');tmp.write_text(yaml.safe_dump(data,sort_keys=False));tmp.replace(registry)
  DB.set_experiment_lifecycle(E,'ACTIVE',note='KL-off (beta=0) RL-Zero fp32 stop-turn GRPO from base on '+n['acceleratorType']+'; batch32, bf16 compute, budget instrumentation; '+str(P/'plan.json'))
  DB.register_experiment_shards(E,[SHARD])
  c=STORE.claim(E,SHARD,rid,expected_tpu_name=n['name'].split('/')[-1])
 # A region-local resume restarts from an earlier committed step: lower the progress
 # baseline only once the placement is claimed, and record the steps given up.
 if resolved.get('regional_fallback'):STATE.setdefault('regional_fallbacks',[]).append(dict(resolved['regional_fallback'],at=time.time()));STATE['last_optimizer_step']=resolved['regional_fallback']['to_step']
 STATE['attempt']=dict(node=n,resource_id=rid,claim=c,started_at=time.time(),resolved_plan=resolved,start_step=STATE['last_optimizer_step'],restore_step=restore_baseline(resolved));STATE.pop('migrating_to',None);STATE['additional_attempt_authorized']=False;save()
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
cmd+=['python3',str(r/'tracked_entry.py'),'--log',str(r/(p['job_id']+'.worker-'+str(w)+'.log')),'--status',str(r/(p['job_id']+'.worker-'+str(w)+'.status.json')),'--run-id',q['run'],'--job-id',p['job_id'],'--worker',str(w),'--total-steps',str(p['total_steps']),'--wandb-project','gsm8k-grpo-maxtext-tunix','--wandb-run-name',p['job_id'],'--','bash',str(r/'prepare_and_run.sh')]
x=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert x.returncode==0,x.stderr;print(json.dumps(dict(worker=w,unit=unit)))
"""
 wandb_key=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai')[2]
 receipts=parallel(lambda w:remote(n,w,code,dict(plan=resolved,root=str(P),worker=w,name=n['name'].split('/')[-1],run=c['run_id'],wandb_key=wandb_key)),n)
 STATE['attempt']['workers']=receipts;save();STORE.observe(c['claim_token'],'RUNNING',detail=json.dumps(dict(phase='STAGING_RUNTIME',tracking=dict(schema_version=1,root=str(P),job_id=PLAN['job_id'],total_steps=FINAL_STEP,wandb_project='gsm8k-grpo-maxtext-tunix',wandb_run_name=PLAN['job_id']))));status('STAGING_RUNTIME',workers=receipts)
def observe(a):
 code="""import pathlib,json,sys,subprocess
q=json.load(sys.stdin);r=pathlib.Path(q['root']);w=q['worker'];j=q['job'];paths={'status':r/(j+'.worker-'+str(w)+'.status.json'),'progress':r/(j+'.worker-'+str(w)+'.audit/production-progress.json'),'ready':r/(j+'.worker-'+str(w)+'.ready.json')};out={k:json.loads(p.read_text()) if p.exists() else None for k,p in paths.items()};p=r/(j+'.worker-'+str(w)+'.log');f=p.open('rb') if p.exists() else None;f.seek(max(0,p.stat().st_size-65536)) if f else None;out['tail']=f.read().decode('utf-8','replace')[-20000:] if f else '';f.close() if f else None;out['active']=subprocess.run(['systemctl','is-active','--quiet','gemma-rlvr32-'+q['run'][:12]+'-w'+str(w)]).returncode==0;print(json.dumps(out))
"""
 return parallel(lambda w:remote(a['node'],w,code,dict(root=str(P),worker=w,job=PLAN['job_id'],run=a['claim']['run_id'])),a['node'])
def capture_provenance(a):
 """Copy worker 0's runtime provenance off the TPU once per attempt.

 The runtime manifest is otherwise written only to the worker's disk, so when a
 behaviour change coincides with a restart (the v5p64 KL jump at attempt
 3bd8eb) there is nothing left to diff once the node is gone.
 """
 if a.get('provenance_saved'):return
 audit=str(P)+'/'+PLAN['job_id']+'.worker-0.audit/'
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
def archive_worker_logs(a):
 """Copy full worker logs off the TPU before the node can disappear. A 2500-char
 tail is not failure evidence: the host holding the real traceback is routinely
 deleted before anyone reads the snapshot."""
 d=P/'failures'/a['claim']['run_id'][:12];d.mkdir(parents=True,exist_ok=True)
 def one(w):
  out=d/('worker-%d.log'%w)
  try:
   p=subprocess.run(ssh(a['node'],w)+['cat '+shlex.quote(str(P)+'/'+PLAN['job_id']+'.worker-'+str(w)+'.log')],capture_output=True,text=True,timeout=300)
   out.write_text(p.stdout if p.returncode==0 else 'ARCHIVE FAILED rc=%d\n%s'%(p.returncode,p.stderr[-4000:]))
  except Exception as exc:out.write_text('ARCHIVE FAILED: '+str(exc)[:4000])
  return out.stat().st_size
 try:sizes=parallel(one,a['node'])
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
def restore_baseline(resolved):
 """Step the attempt restores from: the latest committed checkpoint at or below the high-water mark (0 = fresh start).
 Review 2026-10-20: the hand-over 'no new progress' test must compare against this, not the high-water mark."""
 period=int(PLAN.get('checkpoint_period') or 5);k=(int(STATE.get('last_optimizer_step') or 0)//period)*period
 while k>0:
  if checkpoint_committed(dict(resolved_plan=resolved),k):return k
  k-=period
 return 0
def rid_for(n):
 name=n['name'].split('/')[-1]
 with DB.transaction() as con:ids=[r['id'] for r in con.execute('SELECT id FROM resources')]
 for rid in ids:
  i=DB.resource_observation_identity(rid)
  if i and i.get('tpu_name')==name:return rid
 return None
def preferred_target(nodes,acc):
 """User 2026-10-20 ('Make it the preferred slice for the second copy'): a READY, usable slice of the plan's preferred TPU type
 while this run trains on another type. None if no preference, already there, the preferred layout is disabled, or none is usable."""
 pref=PLAN['capacity_policy'].get('preferred')
 if not pref or acc==pref or pref in (STATE.get('disabled_layouts') or {}) or pref not in layouts.LAYOUTS:return None
 for n in nodes:
  if n.get('acceleratorType')!=pref or n.get('state')!='READY' or n.get('health') not in ('HEALTHY',None) or len(n.get('networkEndpoints',[]))!=layouts.LAYOUTS[pref]['workers']:continue
  rid=rid_for(n)
  if rid and not reserved_elsewhere(rid,pref,n['name'],quiet=True):return dict(n,_rid=rid)
 return None
def checkpoint_committed(a,step):
 """Full-state checkpoint for `step` committed in the run's bucket (direct metadata read; only at checkpoint steps)."""
 period=int(PLAN.get('checkpoint_period') or 5)
 if step<=0 or step%period:return False
 try:
  from google.cloud import storage
  out=(a.get('resolved_plan') or PLAN)['output_uri'].rstrip('/');bucket,prefix=out[5:].split('/',1)
  blob=storage.Client().bucket(bucket).blob(prefix+'/'+PLAN['job_id']+'/checkpoints/actor/'+str(step)+'/_CHECKPOINT_METADATA')
  m=json.loads(blob.download_as_bytes(timeout=30))
  return bool(m.get('commit_timestamp_nsecs')) and {'model_params','optimizer_state'}<=set(m.get('item_handlers',{}))
 except Exception:return False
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
GUARD=controller_guard.Guard(P,PLAN['controller_unit'],required=['plan.json', 'publish_checkpoint.py', 'budget_metrics.py', 'gemma_grpo_budget.py', 'recipe-files.json', 'layouts.py', 'gemma_production_entry_20260919.py', 'gemma_shard_input_fix.py', 'deployment.tar', '../regional_plan.py', '../regional_restore.py'],watch=[P/'controller.py',P/'layouts.py',P/'plan.json',G/'regional_plan.py',G/'regional_restore.py',G/'kloff_priority.py','/home/rebecca/controller/central-recovery-20260920/instance_retry.py'])
def main():
 global STATE
 lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 GUARD.preflight()
 PLANFIX_AT=1792457500   # 2026-10-20 00:51 UTC: layout disables recorded before the capacity_policy fix came from that bug
 STATE=json.loads((P/'controller-state.json').read_text()) if (P/'controller-state.json').exists() else dict(failures_without_progress=0,additional_attempt_authorized=True,last_optimizer_step=0)
 if not STATE.get('retry_instance_id_failures_without_progress'):
  previous=STATE.get('attempt') or next(iter(reversed(STATE.get('history',[]))),None)
  if previous:retry_select(STATE,previous['node']);save()
 EP32_AT=1792478000   # 2026-10-20 ~07:00 UTC: EP32 allowed by the kernel contract (user); earlier v6e-64 disables with that error are lifted
 for acc,d in list((STATE.get('disabled_layouts') or {}).items()):
  diag=json.dumps(next((f.get('diagnosis') for f in STATE.get('failure_log',[]) if f.get('run_id')==d.get('run_id')),None))
  if (float(d.get('at',0))<PLANFIX_AT and 'Unsupported production placement' in diag) or (float(d.get('at',0))<EP32_AT and 'Unvalidated requested inference mesh' in diag):
   STATE['disabled_layouts'].pop(acc);STATE.setdefault('reenabled_layouts',[]).append(dict(at=time.time(),accelerator=acc,disabled=d,reason='disable came from the stale capacity_policy bug (fixed 2026-10-20), not from the layout'));save()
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
      parallel(lambda w:remote(a['node'],w,code,dict(path=str(P/('start-'+a['claim']['run_id']+'.json')),run_id=a['claim']['run_id'])),a['node'])
      a['production_released']=True;save()
     if step>STATE['last_optimizer_step']:STATE['last_optimizer_step']=step;STATE['failures_without_progress']=0
     acc=a['node'].get('acceleratorType')
     if step>0 and acc in PLAN['capacity_policy'].get('unvalidated_layouts',[]) and acc not in (STATE.get('validated_layouts') or {}):
      STATE.setdefault('validated_layouts',{})[acc]=dict(at=time.time(),run_id=a['claim']['run_id'],optimizer_step=step);save()
     # Safe points (review 2026-10-20): before the first new step after the restored checkpoint (attempts without a recorded
     # restore_step never use this path), or exactly at a committed checkpoint.
     # Preferred slice (user 2026-10-20): announce the want (the sampling helper yields it), then move at a committed checkpoint
     # once every host of the preferred slice is idle.
     target=preferred_target(nodes,acc) if all(w['active'] for w in workers) else None
     if target:STATE['wants']=dict(accelerator=target['acceleratorType'],node=target['name'],at=time.time())
     else:STATE.pop('wants',None)
     migrate=bool(target) and checkpoint_committed(a,step) and all(x['idle'] for x in idle(target))
     if all(w['active'] for w in workers) and (migrate or (KP.should_hand_over(E,acc) and ((a.get('restore_step') is not None and step<=a['restore_step']) or checkpoint_committed(a,step)))):
      # User 2026-10-19: the sibling run with more progress is waiting for this TPU type. Hand the slice over at a safe point:
      # before this attempt's first new step, or right after a committed checkpoint (no completed step is lost).
      def stop_unit(w):
       unit='gemma-rlvr32-'+a['claim']['run_id'][:12]+'-w'+str(w)
       return subprocess.run(ssh(a['node'],w)+['sudo -n systemctl stop '+unit],capture_output=True,text=True,timeout=45).returncode
      rcs=parallel(stop_unit,a['node'])
      # Release the placement only after every worker is confirmed stopped (review 2026-10-20); otherwise retry next poll.
      if any(rcs) or any(w['active'] for w in observe(a)):
       a['handover_stop_failed']=dict(at=time.time(),returncodes=rcs);status('HANDOVER_STOP_RETRY',reason='stop not confirmed on every worker; retrying',returncodes=rcs)
       time.sleep(45);continue
      if migrate:
       observe_absence(a,json.dumps(dict(phase='MOVING_TO_PREFERRED',reason='preferred slice '+target['name']+' is idle (user 2026-10-20)',optimizer_step=step)))
       STATE['migrating_to']=dict(node=target['name'],at=time.time(),from_node=a['node']['name'],optimizer_step=step)
       STATE.setdefault('history',[]).append(a);STATE.pop('attempt')
       status('PENDING_CAPACITY',reason='Moving to the preferred slice %s from optimizer step %d'%(target['name'].split('/')[-1],step))
       time.sleep(45);continue
      observe_absence(a,json.dumps(dict(phase='YIELDED_TO_SIBLING',reason='sibling KL-off run with more progress needs this TPU (user 2026-10-19)',optimizer_step=step)))
      STATE.setdefault('yields',[]).append(dict(at=time.time(),run_id=a['claim']['run_id'],optimizer_step=step,node=a['node']['name']))
      STATE.setdefault('history',[]).append(a);STATE.pop('attempt')
      status('PENDING_CAPACITY',reason='Handed the slice to the sibling KL-off run (more progress); resumes from optimizer step %d'%step)
      time.sleep(45);continue
     if any(not w['active'] for w in workers):
      if step>=FINAL_STEP and all((w.get('status') or {}).get('exit_code')==0 for w in workers):
       status('TRAINING_FINISHED_VERIFYING_CHECKPOINT',optimizer_step=step)
       code="import pathlib,json,hashlib,urllib.request;from google.cloud import storage;r=pathlib.Path("+repr(str(P))+ ");config=json.loads((r/("+repr(PLAN['job_id'])+"+'.worker-0.audit/resolved-trainer.json')).read_text());uri=config['checkpoint_dir'].rstrip('/')+'/actor/"+str(FINAL_STEP)+"';region=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1].rsplit('-',1)[0];bucket={'europe-west4':'rebecca_europe_west4','us-east5':'rebecca_east5','us-central1':'rebecca_central1'}[region];assert uri.startswith('gs://'+bucket+'/');b=storage.Client().bucket(bucket);b.reload();assert b.location.upper()==region.upper();name=uri.split('/',3)[3]+'/_CHECKPOINT_METADATA';blob=b.blob(name);raw=blob.download_as_bytes();m=json.loads(raw);assert m.get('commit_timestamp_nsecs') and {'model_params','optimizer_state'}<=set(m.get('item_handlers',{}));print(json.dumps(dict(uri=uri,metadata_sha256=hashlib.sha256(raw).hexdigest(),generation=blob.generation,optimizer_step="+str(FINAL_STEP)+",restore_verified=False)))"
       # The verified Europe worker performs the direct metadata read.
       cmd='JAX_PLATFORMS=cpu /home/rebecca/grpo-gsm8k-runtime/venv/bin/python -c '+shlex.quote(code)
       v=subprocess.run(ssh(a['node'],0)+[cmd],capture_output=True,text=True,timeout=60);assert v.returncode==0,v.stderr[-1200:];receipt=json.loads(v.stdout);atomic(P/'completion.json',receipt)
       STORE.observe(a['claim']['claim_token'],'SUCCEEDED',detail=json.dumps(dict(phase='TRAINING_COMPLETE',**receipt)),output_uri=receipt['uri'],output_checksum=receipt['metadata_sha256']);set_lifecycle('COMPLETED',note='All workers reached the final optimizer step and committed full-state final checkpoint verified; '+receipt['uri']);status('TRAINING_COMPLETE',checkpoint=receipt);return
      archive=archive_worker_logs(a)
      # Do not blindly rerun a deterministic failure or leave peers stuck in collectives.
      def stop(w):
       unit='gemma-rlvr32-'+a['claim']['run_id'][:12]+'-w'+str(w)
       return subprocess.run(ssh(a['node'],w)+['sudo -n systemctl stop '+unit],capture_output=True,text=True,timeout=45).returncode
      parallel(stop,a['node'])
      if maintenance_recent(a):
       # Maintenance killed the workers: an infrastructure loss, not a training failure.
       observe_absence(a,json.dumps(dict(phase='PENDING_RECOVERY',cause='Cloud maintenance interrupted workers',workers=workers)))
       STATE.setdefault('capacity_interruptions',[]).append(dict(run_id=a['claim']['run_id'],state='MAINTENANCE',at=time.time(),log_archive=archive))
       STATE.setdefault('history',[]).append(a);STATE.pop('attempt')
       status('PENDING_RECOVERY',optimizer_step=STATE['last_optimizer_step'],reason='Cloud maintenance interrupted workers; resume same durable checkpoint after READY+IDLE')
       time.sleep(45);continue
      STATE['failures_without_progress']+=1
      acc=a['node'].get('acceleratorType')
      if acc in PLAN['capacity_policy'].get('unvalidated_layouts',[]) and acc not in (STATE.get('validated_layouts') or {}) and step==0:
       # User 2026-10-18 v6e-64 layout is unproven: a failure before its first optimizer step disables it (not retried unchanged).
       STATE.setdefault('disabled_layouts',{})[acc]=dict(at=time.time(),run_id=a['claim']['run_id'],reason='unvalidated layout failed before its first optimizer step',log_archive=archive)
      # A recorded failure never by itself stops the run (AGENTS.md): keep the diagnosis and the
      # per-instance counter, archive the attempt and return to recovery. instance_retry.permitted
      # applies JOBMAN_RETRY_LIMIT when a blocking cap is wanted.
      diagnosis=failure_diagnosis(archive)
      STORE.observe(a['claim']['claim_token'],'ABSENT',detail=json.dumps(dict(phase='FAILED',workers=workers,diagnosis=diagnosis,log_archive=archive)))
      STATE.setdefault('failure_log',[]).append(dict(run_id=a['claim']['run_id'],at=time.time(),step=step,failures_without_progress=STATE['failures_without_progress'],log_archive=archive,diagnosis=diagnosis))
      STATE.setdefault('history',[]).append(a);STATE.pop('attempt')
      status('PENDING_RECOVERY',optimizer_step=STATE['last_optimizer_step'],reason='Production worker exited (failure %d without progress on this instance); peers stopped, logs archived; retrying from the durable checkpoint'%STATE['failures_without_progress'],log_archive=archive,diagnosis=diagnosis)
      time.sleep(45);continue
     STORE.observe(a['claim']['claim_token'],'RUNNING',detail=json.dumps(dict(phase='TRAINING' if step else 'INITIALIZING',optimizer_step=max(step,STATE['last_optimizer_step']),current_worker_step=step,observed_at=time.time(),tracking=dict(root=str(P),job_id=PLAN['job_id'],total_steps=FINAL_STEP,wandb_url=PLAN.get('wandb_url')),workers=workers)))
     # Report the last measured step, not this attempt's pre-update worker value (0 while restoring).
     status('TRAINING' if step else 'INITIALIZING',optimizer_step=max(step,STATE['last_optimizer_step']),current_worker_step=step)
   else:
    # Fable review 2026-10-20: Jobman marks a claim LOST only after a second ABSENT >= 30 s after the first; a released attempt's
    # claim otherwise stays UNKNOWN and placement_conflict blocks this run from every slice. Re-observe until LOST.
    released={h['claim']['run_id'] for h in STATE.get('history',[])}
    for r in STORE.rows(E):
     if r['state'] in ACTIVE and r['run_id'] in released:
      try:STORE.observe(r['claim_token'],'ABSENT',detail='Released attempt (failure, preemption or hand-over); closing the claim')
      except ValueError:pass
    stuck=[r['run_id'][:12] for r in STORE.rows(E) if r['state'] in ACTIVE]
    if stuck:status('PENDING_CAPACITY',reason='Closing released claims before relaunch: '+', '.join(stuck))
    disabled=STATE.get('disabled_layouts') or {}
    candidates=[n for n in nodes if n.get('acceleratorType') in layouts.LAYOUTS and n.get('acceleratorType') not in disabled and n['name'].split('/')[3] in layouts.LAYOUTS[n['acceleratorType']]['zones'] and n.get('state')=='READY' and (n.get('health')=='HEALTHY' or (n.get('health') is None and n['name'].split('/')[-1] in PLAN.get('capacity_policy',{}).get('explicit_nodes',[]))) and len(n.get('networkEndpoints',[]))==layouts.LAYOUTS[n['acceleratorType']]['workers']]   # user-designated nodes report no health field
    with DB.transaction() as con:observations=[r['id'] for r in con.execute('SELECT id FROM resources')]
    ids={}
    for rid in observations:
     identity=DB.resource_observation_identity(rid)
     if identity and identity.get('accelerator') in layouts.LAYOUTS and identity.get('zone') in layouts.LAYOUTS[identity['accelerator']]['zones']:ids[identity['tpu_name']]=rid
    # User 2026-10-16: v5p-64 (proven layout) first, then v5p-32 (micro 4), then v6e-32; all us-east5.
    order=PLAN['capacity_policy']['accelerators']
    mig=STATE.get('migrating_to')
    pref=PLAN['capacity_policy'].get('preferred')
    if mig and time.time()-mig['at']<900 and pref not in (STATE.get('disabled_layouts') or {}):
     # Committed to the preferred slice for 15 min after leaving the old one (no fall-back thrash while a lendee's claim closes).
     candidates=[x for x in candidates if x['name']==mig['node']]
    elif mig:STATE.pop('migrating_to',None)
    candidates.sort(key=lambda n:(order.index(n['acceleratorType']),ids.get(n['name'].split('/')[-1])!=PLAN['resource_id']))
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


