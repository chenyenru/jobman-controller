"""Launcher and recovery supervisor of one Gemma 4 26B-A4B PostTraining9.8k -> RLVR (beta 0) run (plan.json): run A (SFT
update 309), run B (SFT update 103) or run C (RL-Zero from the base, 2026-10-22).

Capacity: the slots board-assigned to this run (Jobman replacements followed), in the plan's layout preference (run A:
the us-east5-a v5p-64, then us-east5-b v6e-32; B and C: v6e-32), only when READY, healthy, every chip idle, no active
claim, no reservation for another experiment, and the Jobman lifecycle is ACTIVE. One active placement per run.
Recovery resumes the run's own latest committed checkpoint on any enabled layout (tunix restores it and fast-forwards
the data). The 8192-token v6e-32 layout is guarded: a training-program failure before its first new step disables it.
Derived from the GSM8K KL-off GRPO controller (rlzero-beta0-fp32-r2-20261019).
"""
import sys
sys.path.insert(0, '/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
import json,time,subprocess,shlex,fcntl,hashlib,tarfile,netrc,concurrent.futures,yaml,traceback,copy
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.board_probe import _known_host_aliases
P=Path(__file__).parent;G=P.parent;PLAN=json.loads((P/'plan.json').read_text());E=PLAN['experiment_id'];DB=Database();STORE=ExternalRuns(DB);STATE={}
ACTIVE={'RUNNING','UNKNOWN','LAUNCHING'}
SHARD=PLAN['shard_id'];RID=PLAN['resource_id'];FINAL_STEP=int(PLAN['total_steps']);PERIOD=int(PLAN['checkpoint_period'])
CENTRAL=Path('/home/rebecca/controller/central-recovery-20260920/config.json')
sys.path.insert(0,str(P))
import layouts
def nworkers(n):return layouts.LAYOUTS[n['acceleratorType']]['workers']
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,default=str));t.replace(p)
def save():atomic(P/'controller-state.json',STATE)
def status(phase,**kw):
 for k in ('reason','error','diagnosis','log_archive','workers','results','replaced_by','lost_after_step','idle','lifecycle','restore','retention','wandb',
           'ready','layouts_off','compatible_ready','hardware','target'):   # display-only keys; persistent records are never listed here   # a phase reports only its own details
  if k not in kw:STATE.pop(k,None)
 STATE.update(phase=phase,observed_at=time.time(),**kw);save();print(json.dumps(dict(phase=phase,**kw),default=str)[:2000],flush=True)
def cloud():
 nodes=[]
 for zone in sorted({z for l in layouts.LAYOUTS.values() for z in l['zones']}):   # one listing per zone of this run's layouts
  p=subprocess.run(['gcloud','compute','tpus','tpu-vm','list','--project=vision-mix','--zone='+zone,'--format=json'],capture_output=True,text=True,timeout=60)
  if p.returncode:raise RuntimeError(p.stderr[-900:])
  nodes+=[n for n in json.loads(p.stdout) if 'rebecca' in n['name'].split('/')[-1].lower()]
 return nodes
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
BUNDLE=['source.tar.gz','recipe-files.json','plan.json','prepare_and_run.sh','exec_plan.py','materialize.py','gemma_production_entry_20260919.py',
 'gemma_production_safe_transfer.py','gemma_production_kernel_contract.py','gemma_serial_residency.py','gemma_split_train_step.py','gemma_intermediate_cache.py',
 'gemma_bounded_init.py','gemma_direct_sync_guard.py','gemma_rollout_ownership.py','gemma_shard_input_fix.py','memory_kind_transfer.py','memory_diagnostic.py',
 'tracked_entry.py','gemma_rollout_audit.py','layouts.py','budget_metrics.py','gemma_grpo_budget.py','pt98k_reward.py','pt98k_process_data.py','pt98k_runtime.py','answers.py',
 'data/train.parquet','data/step-blocks.json','data/manifest.json','compile_cache.py']
def bundle():
 dest=P/'deployment.tar'
 with tarfile.open(dest,'w') as t:
  for name in BUNDLE:t.add(P/name,arcname=str((P/name).relative_to('/home/rebecca')))
  t.add(G/'tpu_inference-0.0.0.post2.tar.gz',arcname=str((P/'tpu_inference-0.0.0.post2.tar.gz').relative_to('/home/rebecca')))
  for name in ['runtime_patch.py','memory_diagnostic.py','host_offload.py']:t.add(G/name,arcname=str((G/name).relative_to('/home/rebecca')))
  assets=Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets')
  for name in ['config.json','generation_config.json','model.safetensors.index.json','processor_config.json','tokenizer.json','tokenizer_config.json']:t.add(assets/name,arcname=str((assets/name).relative_to('/home/rebecca')))
 return dest
def stage(n,resolved):
 tar=bundle()
 with tarfile.open(tar) as archive:
  manifest={m.name:hashlib.sha256(archive.extractfile(m).read()).hexdigest() for m in archive.getmembers() if m.isfile() and not m.name.endswith('/plan.json')}
 verify_code="import sys,json,pathlib,hashlib;q=json.load(sys.stdin);base=pathlib.Path('/home/rebecca');bad=[name for name,digest in q['manifest'].items() if not (base/name).is_file() or hashlib.sha256((base/name).read_bytes()).hexdigest()!=digest];assert not bad,bad;print(json.dumps({'verified_files':len(q['manifest'])}))"
 def worker(w):
  with tar.open('rb') as f:
   p=subprocess.run(ssh(n,w)+['mkdir -p '+shlex.quote(str(P/'data'))+' && tar -C /home/rebecca -xf -'],stdin=f,capture_output=True,timeout=300);assert p.returncode==0,p.stderr[-1000:]
  # The W&B key travels in the unit environment (WANDB_API_KEY); hosts keep no credential file of ours.
  remote(n,w,"import sys,json,pathlib;q=json.load(sys.stdin);pathlib.Path(q['path']).write_text(json.dumps(q['plan']));print('{}')",dict(path=str(P/'plan.json'),plan=resolved))
  proof=remote(n,w,verify_code,dict(manifest=manifest),timeout=120);return dict(worker=w,staged=True,verification=proof)
 return parallel(worker,n)
def reserved_elsewhere(rid,quiet=False):
 """Fail closed: launch only on capacity the board and the central config show unreserved or held for this experiment."""
 import urllib.request
 try:
  with urllib.request.urlopen('http://127.0.0.1:8787/api/snapshot',timeout=25) as r:snap=json.load(r)
  row=next(x for x in snap['resources'] if x['resource_id']==rid)
 except Exception as exc:
  status('PENDING_CAPACITY',reason='Board reservation unavailable for '+rid+': '+str(exc)[:200]);return True
 owner=(row.get('reservation') or {}).get('experiment_id')
 assigned=[e['id'] for e in yaml.safe_load(default_registry_path(DB).read_text())['experiments'] if rid in e.get('assigned_resource_ids',[])]
 try:
  import staging_reservations
  held=staging_reservations.reservations()
 except Exception as exc:
  status('PENDING_CAPACITY',reason='Central reservations unavailable: '+str(exc)[:200]);return True
 central=[x for name,x in held.items() if name==row.get('tpu_name')]
 pool_runs=pool_experiments()   # a pool slot's nominal owner may be any pool run (user 2026-10-22)
 others=sorted({x for x in [owner]+assigned+central if x and x!=E and x not in pool_runs})
 if others:
  if not quiet:status('PENDING_CAPACITY',reason=rid+' is reserved for '+', '.join(others))
  return True
 return False
def active_periods(a=None):
 """Checkpoint periods that may have produced checkpoints: the plan's and the cadence each recent attempt was staged with
 (a running attempt keeps the period it was launched with until it is relaunched; 2026-10-22 cadence change)."""
 out={PERIOD}
 for x in ([a] if a else [])+STATE.get('history',[])[-3:]:
  p=((x or {}).get('resolved_plan') or {}).get('checkpoint_period')
  if p:out.add(int(p))
 return out
def restore_baseline():
 """Step the attempt restores from: the newest committed checkpoint at or below the high-water mark (0 = SFT start).
 Candidates are known committed checkpoints and multiples of every active period, newest first (Codex cadence review #3)."""
 top=int(STATE.get('last_optimizer_step') or 0);periods=active_periods()
 known={int(k) for k,c in STATE.get('checkpoints',{}).items() if c.get('committed_seen_at') and not c.get('deleted_at') and int(k)<=top}
 for k in sorted(known|{m for p in periods for m in range(p,top+1,p)},reverse=True):
  if checkpoint_committed(k,periods=periods):return k
 return 0
def resolve(n):
 plan=copy.deepcopy(PLAN);zone=n['name'].split('/')[3]
 if zone not in layouts.LAYOUTS[n['acceleratorType']]['zones']:raise ValueError('Zone outside the layout: '+zone)
 plan['env']['TPU_ZONE']=zone
 return layouts.apply(plan,n['acceleratorType'])
POOL_DIR=G/'pt98k-rlvr-20261020';POOL_FILE=POOL_DIR/'pool.json';RUN=PLAN['run']
# Regional compile cache (user 2026-10-22: "yes, pursue the cold-start cut"; compile_cache.py has the design).
CACHE_BUCKET='rebecca_east5';CACHE_PREFIX='gemma4-posttraining98k-rlvr/compile-cache/'
CACHE_CODE=['source.tar.gz','../tpu_inference-0.0.0.post2.tar.gz','../runtime_patch.py','../host_offload.py','../memory_diagnostic.py',
            'exec_plan.py','layouts.py','memory_kind_transfer.py','compile_cache.py','materialize.py']
CACHE_RUN_ARGS={'run_name','base_output_directory','wandb_run_name','hf_train_files','dataset_processor_path','reward_functions_path',
                'load_parameters_path','num_batches','learning_rate_schedule_steps'}   # per-run plan arguments (test_preflight IDS)
def compile_cache_key(acc):
 """Code + recipe + layout identity shared by runs A/B/C (each run publishes its own object under it)."""
 code={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in CACHE_CODE+sorted(x.name for x in P.glob('gemma_*.py'))}
 code['prepare_and_run.sh']=hashlib.sha256((P/'prepare_and_run.sh').read_text().replace(P.name,'<run>').encode()).hexdigest()
 # checkpoint_period is host-side (orbax save cadence; no compiled program depends on it): normalized so a cadence change
 # keeps the layout's warm cache (2026-10-22 per-run cadence).
 args=sorted(('checkpoint_period=5' if a.startswith('checkpoint_period=') else a) for a in PLAN['command'][4:] if '=' in a and a.split('=',1)[0] not in CACHE_RUN_ARGS)
 return hashlib.sha256(json.dumps(dict(schema=1,code=code,args=args,acc=acc,layout=layout_fingerprint(acc)),sort_keys=True).encode()).hexdigest()[:24]
def cache_bucket():
 from google.cloud import storage
 return storage.Client().bucket(CACHE_BUCKET)
def compile_cache_choice(acc,key=None):
 """One artifact for the whole attempt (every worker restores the same generation, or none): this run's own object,
 else a sibling's under the same key. Direct metadata reads of deterministic names, never a listing. None = cold."""
 key=key or compile_cache_key(acc)
 if key in (STATE.get('compile_cache_bad') or {}):return None
 try:
  b=cache_bucket()
  for r in [RUN]+[x for x in pool()['priority'] if x!=RUN]:
   blob=b.get_blob(CACHE_PREFIX+key+'/'+r+'.tar')
   if blob is not None and (blob.metadata or {}).get('sha256'):
    return dict(uri='gs://%s/%s'%(CACHE_BUCKET,blob.name),generation=int(blob.generation),size=int(blob.size),sha256=blob.metadata['sha256'],key=key,source=r)
 except Exception as exc:
  STATE['compile_cache_error']=dict(at=time.time(),error=str(exc)[:300])
 return None
def publish_compile_cache(a):
 """Off the tick (maybe_publish_cache): create this run's object once from the JAX process-0 host. JAX writes cache
 entries only from process 0, which need not be cloud worker 0 (r3 used worker 6): every worker starts from the same
 restored files, so process 0 is the one whose directory grew; publish from the unique largest, else skip (Fable
 cold-start review #2). The key is the one fixed at launch (#1)."""
 key=a.get('compile_cache_key') or compile_cache_key(a['node'].get('acceleratorType'));name=CACHE_PREFIX+key+'/'+RUN+'.tar'
 run_id=a['claim']['run_id'];script=str(P/'compile_cache.py')
 try:
  if cache_bucket().get_blob(name) is not None:return dict(at=time.time(),key=key,result='EXISTS')
  probe=("import subprocess,sys,json;q=json.load(sys.stdin);p=subprocess.run(['python3','-c','import sys;sys.path.insert(0,sys.argv[1]);import compile_cache as c;print(c.count(sys.argv[2]))',q['dir'],q['run_id']],"
         "capture_output=True,text=True,timeout=120);print(json.dumps(dict(n=int(p.stdout.strip() or -1))))")
  counts=parallel(lambda w:remote(a['node'],w,probe,dict(dir=str(P),run_id=run_id),timeout=180)['n'],a['node'])
  top=max(counts)
  if top<=0 or counts.count(top)!=1:return dict(at=time.time(),key=key,result='NO_NEW_ENTRIES',counts=counts)
  w=counts.index(top)
  code=("import subprocess,sys,json;q=json.load(sys.stdin);p=subprocess.run(['/home/rebecca/grpo-gsm8k-runtime/venv/bin/python',q['script'],'publish',q['run_id'],q['key'],q['run']],"
        "capture_output=True,text=True,timeout=840,env={'JAX_PLATFORMS':'cpu','PATH':'/usr/bin:/bin','HOME':'/home/rebecca'});"
        "print(p.stdout.strip().splitlines()[-1] if p.returncode==0 and p.stdout.strip() else json.dumps(dict(result='ERROR',rc=p.returncode,stderr=p.stderr[-400:])))")
  out=remote(a['node'],w,code,dict(script=script,run_id=run_id,key=key,run=RUN),timeout=900)
  return dict(out,at=time.time(),key=key,worker=w,counts=counts)
 except Exception as exc:
  return dict(at=time.time(),key=key,result='ERROR',error=str(exc)[:300])
PUBLISHER=concurrent.futures.ThreadPoolExecutor(max_workers=1);PUBLISHING={}   # run_id -> future (off the tick)
CACHE_PUBLISH_TRIES=3;CACHE_PUBLISH_SPACING=600
def maybe_publish_cache(a,step,restored):
 """Publish after the attempt's SECOND new optimizer step (step-1 executables are then minutes old, past the publisher's
 quiet window), in a background thread so observation never waits on the upload; ERROR/EMPTY results retry up to 3
 times, 10 min apart (Codex cold-start review #2, #3)."""
 rec=a.setdefault('compile_cache_publish',dict(tries=0));run_id=a['claim']['run_id']
 if rec.get('result') in ('PUBLISHED','EXISTS','NO_NEW_ENTRIES') or rec['tries']>=CACHE_PUBLISH_TRIES or step<restored+2:return
 f=PUBLISHING.get(run_id)
 if f is not None:
  if not f.done():return
  PUBLISHING.pop(run_id);rec.update(f.result(),tries=rec['tries']+1,finished_at=time.time());save();return
 if time.time()-float(rec.get('finished_at') or 0)<CACHE_PUBLISH_SPACING:return
 rec['started_at']=time.time();save()
 PUBLISHING[run_id]=PUBLISHER.submit(publish_compile_cache,copy.deepcopy(a))
RELAUNCH_REQUEST=P/'relaunch-request.json'
AFFINITY_SECONDS=900
def attempt_accumulation(a):
 """Gradient accumulation of the attempt's layout: microbatches per optimizer step (32 prompts / train micro batch)."""
 return 32//int(layouts.ALL_LAYOUTS[a['node']['acceleratorType']]['micro'])
def at_boundary(w,step,accum):
 """The worker's last update_actor call ended exactly at optimizer step `step`: no microbatch of step+1 has finished, so
 step+1's update (inside its last microbatch) is >= accum-1 microbatches away, independent of when the async save of
 `step` commits (progress is written after every update_actor call, i.e. per microbatch)."""
 p=w.get('progress') or {}
 # phase TRAINING: the RESTORED record (written at learner init) also sits on a boundary; never stop a fresh restore.
 return w.get('active') and p.get('phase')=='TRAINING' and int(p.get('optimizer_step',-1))==step and int(p.get('microbatch',-1))==step*accum
RELAUNCH_WINDOW=150     # s since step N's update (worker clock): the stop is dispatched only this soon after it
RELAUNCH_DEADLINE=240   # s after step N's update: no host executes the planned stop later
# Both are capped further by the attempt's fastest observed step (min_step_s): window <= 0.4x, deadline <= 0.6x of it, so
# the stop lands well before step N+1 could complete even on a short-rollout step (Fable final check #1).
def relaunch_limits(a):
 m=a.get('min_step_s')
 return (min(RELAUNCH_WINDOW,0.4*m),min(RELAUNCH_DEADLINE,0.6*m)) if m else (RELAUNCH_WINDOW,RELAUNCH_DEADLINE)
def verified_unfrozen(a):
 """Every host positively reports that no process of its worker unit is stopped (ps state T). Any failure or doubt is
 False: a planned stop may have frozen something, and frozen workers must never be left behind (Codex round 7)."""
 def one(w):
  u=unit_name(a,w)
  # CLEAR only on positive evidence: the cgroup's process list was read and is non-empty, at least one process state was
  # read from /proc/<pid>/stat (no pipeline, parameter expansion only), and none is stopped (T/t). A pid is skipped only
  # when /proc/<pid> is verifiably gone (it exited); any other read failure is UNKNOWN (Codex rounds 8-9).
  probe=('cg=$(systemctl show -p ControlGroup --value %s) || { echo UNKNOWN; exit 0; }; f=/sys/fs/cgroup$cg/cgroup.procs; '
         'pids=$(cat "$f" 2>/dev/null) || { echo UNKNOWN; exit 0; }; [ -n "$cg" ] && [ -n "$pids" ] || { echo UNKNOWN; exit 0; }; '
         'read=0; for p in $pids; do '
         'if ! line=$(cat /proc/$p/stat 2>/dev/null); then if [ -e /proc/$p ]; then echo UNKNOWN; exit 0; fi; continue; fi; '
         'st=${line##*") "}; st=${st%%" "*}; [ -n "$st" ] || { echo UNKNOWN; exit 0; }; '
         'read=1; case "$st" in T|t) echo FROZEN; exit 0;; esac; done; [ "$read" = 1 ] && echo CLEAR || echo UNKNOWN')%u
  try:
   p=subprocess.run(ssh(a['node'],w)+[probe],capture_output=True,text=True,timeout=60)
   return p.returncode==0 and p.stdout.strip().splitlines()[-1:]==['CLEAR']
  except Exception:return False
 return all(parallel(one,a['node']))
def boundary_now(a,n,accum):
 """Fresh observation at stop time: every worker at the N boundary AND its progress record (written right after N's
 update) younger than RELAUNCH_WINDOW. Step N+1 needs a full rollout plus accum microbatches (>= ~7 min here), so a stop
 dispatched now (stop_workers' SSH timeout 180 s) lands before N+1 can complete (Codex cadence review rounds 1-3)."""
 workers=observe(a);now=time.time();window=relaunch_limits(a)[0]
 ok=bool(workers) and all(at_boundary(w,n,accum) and now-float((w.get('progress') or {}).get('observed_at') or 0)<window for w in workers)
 return ok,workers
def planned_relaunch(a,workers):
 """Operator request (relaunch-request.json: after_step, reason, approval). Arm a planned stop when the newest committed
 checkpoint N (bucket metadata) is >= after_step and every worker sits at the N boundary; the stop itself is dispatched
 only after a fresh boundary_now() check (finish_planned_relaunch). Returns True when this tick handled a relaunch."""
 if not RELAUNCH_REQUEST.exists():return False
 try:req=json.loads(RELAUNCH_REQUEST.read_text());target=int(req['after_step'])
 except Exception as exc:
  STATE['relaunch_request_error']=str(exc)[:200];return False
 committed=[int(k) for k,c in STATE.get('checkpoints',{}).items() if c.get('committed_seen_at') and not c.get('deleted_at')]
 newest=max(committed) if committed else 0;accum=attempt_accumulation(a)
 # accum >= 2: the update is inside the LAST microbatch call, so the boundary check precedes it by >= one full call.
 if accum<2 or newest<target or not workers or not all(at_boundary(w,newest,accum) for w in workers):return False
 if not checkpoint_committed(newest,periods=active_periods(a)):return False
 a['planned_relaunch']=dict(at=time.time(),checkpoint=newest,accumulation=accum,request=req,stop_attempts=0);save()
 finish_planned_relaunch(a);return True
def finish_planned_relaunch(a):
 """Stop every unit (confirmed; retried on later ticks and after controller restarts, never routed to the failure path),
 close the claim, retire for a relaunch on the current code (not a failure), prefer the own slice (warm compile cache).
 EVERY dispatch (first, retry or after a restart) re-observes: while all workers are still active, the stop goes out only
 if boundary_now() holds; otherwise the planned stop is withdrawn and re-armed for the next commit. Once any worker is
 stopped, collectives cannot progress, so stopping continues."""
 pr=a['planned_relaunch']
 if pr.get('frozen_any'):   # a known freeze: finish the stop without depending on observation (Codex round 8 #2)
  ok_now,workers=False,[]
 else:
  try:ok_now,workers=boundary_now(a,pr['checkpoint'],pr['accumulation'])
  except Exception as exc:   # unknown freeze state and unobservable: act on nothing, retry next tick
   status('OBSERVATION_UNAVAILABLE',reason='Planned relaunch after checkpoint %d: workers unobservable before a stop: %s'%(pr['checkpoint'],str(exc)[:200]));return
 if workers and all(w.get('active') for w in workers) and not ok_now and not pr.get('frozen_any'):
  if pr.get('stop_attempts') and not verified_unfrozen(a):
   pr['frozen_any']=True;save()   # a dispatched stop may have frozen something: finish the stop instead of withdrawing
  else:
   a.pop('planned_relaunch',None);a.pop('stop_results',None);save()
   status('TRAINING',reason='Planned stop after checkpoint %d withdrawn (boundary passed or progress record older than %d s); waiting for the next commit'%(pr['checkpoint'],RELAUNCH_WINDOW));return
 pr['stop_attempts']=pr.get('stop_attempts',0)+1;save()   # recorded BEFORE dispatch: a restart knows a stop may have landed
 # While every worker is still running, the stop carries a remote deadline anchored to step N's update time (worker clock).
 deadline=None
 if workers and all(w.get('active') for w in workers) and not pr.get('frozen_any'):   # once any host froze, nothing can progress
  deadline=min(float((w.get('progress') or {}).get('observed_at') or 0) for w in workers)+relaunch_limits(a)[1]
 ok,results=stop_workers(a,deadline=deadline)
 if any(r.endswith(' frozen') for r in results):pr['frozen_any']=True   # never withdrawn afterwards (Codex round 6 #2)
 a['stop_results']=dict(at=time.time(),results=results,confirmed=ok,planned=True,deadline=deadline);save()
 if not ok:
  status('STOPPING_WORKERS',reason='Planned relaunch after checkpoint %d: not every worker unit is confirmed stopped; retrying'%pr['checkpoint'],results=results);return
 observe_absence(a,json.dumps(dict(phase='PLANNED_RELAUNCH',checkpoint=pr['checkpoint'],reason=pr['request'].get('reason'))))   # tolerates LOST (Fable round 2 #1)
 STATE.setdefault('planned_relaunches',[]).append(dict(at=time.time(),run_id=a['claim']['run_id'],checkpoint=pr['checkpoint'],stop_attempts=pr['stop_attempts'],
                                                       request=pr['request'],resource_id=a['resource_id']))
 STATE['prefer_rid']=dict(rid=a['resource_id'],until=time.time()+AFFINITY_SECONDS)
 if RELAUNCH_REQUEST.exists():RELAUNCH_REQUEST.replace(P/('relaunch-request.done-%d.json'%int(time.time())))
 retire(a,'PENDING_RECOVERY',optimizer_step=pr['checkpoint'],reason='Planned relaunch after committed checkpoint %d (%s); not a failure'%(pr['checkpoint'],pr['request'].get('reason','')))
def compile_cache_failed(archive):
 for p in Path(archive).glob('worker-*.log'):
  for line in p.read_text(errors='replace').splitlines():
   if line.startswith('GRPO_COMPILE_CACHE_FAILED'):return p.name+': '+line[:300]
 return None
POOL_FRESH=1800   # an intent binds others only while it is this recent and its run's controller unit is active
POOL_SKIP=600     # a slot whose launch failed (busy chips, reserved, claimed, staging error) is passed over this long
def pool():
 """User 2026-10-22: us-east5 TPUs form one pool for runs A, B and C (priority A > B > C); see pool.json."""
 return json.loads(POOL_FILE.read_text())
def pool_experiments():
 return {r['experiment'] for r in pool()['runs'].values()}
class pool_lock:
 """One placement decision at a time across the three controllers."""
 def __enter__(self):
  self.f=(POOL_DIR/'pool.lock').open('a');fcntl.flock(self.f,fcntl.LOCK_EX);return self
 def __exit__(self,*exc):
  fcntl.flock(self.f,fcntl.LOCK_UN);self.f.close()
def write_intent(**kw):
 d=POOL_DIR/'pool-state';d.mkdir(exist_ok=True)
 rec=dict(run=RUN,experiment=E,at=time.time(),waiting=False,placed=False,target=None,usable=[],skip=[]);rec.update(kw)
 t=d/(RUN+'.json.tmp');t.write_text(json.dumps(rec,indent=1));t.replace(d/(RUN+'.json'));return rec
def read_intents():
 out={}
 for p in (POOL_DIR/'pool-state').glob('*.json'):
  try:out[p.stem]=json.loads(p.read_text())
  except Exception:pass
 return out
def units_alive():
 """Pool runs whose controller unit may still act: only a unit systemd reports inactive or failed (stopped, disabled,
 preflight exit) is dead, so its intent binds nobody. Restarting units and unreadable states count as alive (fail safe)."""
 out=set()
 for r,x in pool()['runs'].items():
  try:state=subprocess.run(['systemctl','--user','show','-p','ActiveState','--value',x['unit']],capture_output=True,text=True,timeout=30).stdout.strip()
  except Exception:state=''
  if state not in ('inactive','failed'):out.add(r)
 return out
def pool_choice(run,priority,intents,ready,now,alive,fresh=POOL_FRESH):
 """The slot `run` may target now, or None (user 2026-10-22: priority A > B > C, maximize regional throughput).
 ready: [(rid, accelerator)] free slots in the shared preference order. A lower-priority run claims only when every
 live higher-priority run (recent intent, unit not stopped) is placed or not waiting: a higher run that is launching on
 its target, or that could use some free slot it is not skipping, holds the lower runs back (Codex pool review #1: a
 READY slot may turn out busy, so the higher run keeps every alternative until it is placed). A higher run that can use
 none of the free slots does not hold them back, so no slot is left idle for a run that cannot take it. Pure, for tests."""
 live={r:x for r,x in intents.items() if r!=run and r in alive and now-float(x.get('at',0))<fresh}
 taken={x.get('target') for x in live.values() if x.get('target')}
 avail=[(rid,acc) for rid,acc in ready if rid not in taken]
 for h in priority[:priority.index(run)]:
  x=live.get(h)
  if not x or not x.get('waiting'):continue
  if x.get('target'):return None
  usable,skip=set(x.get('usable') or []),set(x.get('skip') or [])
  if any(acc in usable and rid not in skip for rid,acc in avail):return None
 me=intents.get(run) or {}
 usable,skip=set(me.get('usable') or []),set(me.get('skip') or [])
 return next((rid for rid,acc in avail if acc in usable and rid not in skip),None)
def candidates(nodes):
 """(rid, node) for READY, healthy pool slots (pool.json; Jobman replacements followed through each resource's
 observation identity) whose TPU type has an enabled layout and that no pool run holds an active claim on, in the plan's
 layout preference order, then pool order."""
 members=pool()['members'];exps=pool_experiments()
 claimed={r['resource_id'] for r in STORE.rows() if r['state'] in ACTIVE and r['experiment_id'] in exps}
 order=PLAN['capacity_policy']['accelerators'];disabled=layouts_disabled()
 byname={n['name'].split('/')[-1]:n for n in nodes};out=[]
 for i,rid in enumerate(members):
  if rid in claimed:continue
  n=byname.get((DB.resource_observation_identity(rid) or {}).get('tpu_name'))
  if not n:continue
  acc=n.get('acceleratorType')
  if acc not in layouts.LAYOUTS or acc in disabled or n['name'].split('/')[3] not in layouts.LAYOUTS[acc]['zones']:continue
  if n.get('state')!='READY' or n.get('health') not in ('HEALTHY',None) or len(n.get('networkEndpoints',[]))!=layouts.LAYOUTS[acc]['workers']:continue
  out.append((order.index(acc),i,rid,n))
 return [(rid,n) for _,_,rid,n in sorted(out,key=lambda x:(x[0],x[1]))]
def launch(n,rid):
 if not retry_permitted(STATE,n):save();return
 save()
 if reserved_elsewhere(rid):return
 trust(n);evidence=idle(n)
 if not all(x['idle'] for x in evidence):status('PENDING_CAPACITY',reason='TPU chips busy on '+n['name'].split('/')[-1],idle=evidence);return
 for r in STORE.rows():
  # Every host is idle: a leftover claim of another experiment on this resource is stale bookkeeping; close it. A pool
  # run's claim is never fenced here: that run may be staging (chips idle) and its own controller closes its claims.
  if r['resource_id']==rid and r['state'] in ACTIVE and r['experiment_id'] not in pool_experiments():STORE.observe(r['claim_token'],'ABSENT',detail='Exact all-worker idle evidence before the PostTraining9.8k RLVR placement')
 if any(r['state'] in ACTIVE and (r['resource_id']==rid or r['experiment_id']==E) for r in STORE.rows()):status('PENDING_CAPACITY',reason='Waiting for an active claim to close');return
 status('STAGING_DEPLOYMENT',target=n['name'],resource_id=rid)
 resolved=resolve(n);cache_key=compile_cache_key(n['acceleratorType']);cache=compile_cache_choice(n['acceleratorType'],cache_key)
 if cache:resolved['env']['GRPO_COMPILE_CACHE']=json.dumps(cache,sort_keys=True)
 STATE['last_stage']=dict(at=time.time(),workers=stage(n,resolved));save()
 if not all(x['idle'] for x in idle(n)):status('PENDING_CAPACITY',reason='Target became busy while staging');return
 with request_lock(DB.root):
  registry=default_registry_path(DB);data=yaml.safe_load(registry.read_text())
  if any(other['id']!=E and other['id'] not in pool_experiments() and rid in other.get('assigned_resource_ids',[]) for other in data['experiments']):
   status('PENDING_CAPACITY',reason='Resource became assigned to another experiment before claim');return
  if any(r['state'] in ACTIVE and (r['resource_id']==rid or r['experiment_id']==E) for r in STORE.rows()):return
  life=lifecycle()
  if life!='ACTIVE':status('HELD',reason='Jobman lifecycle became %s before the claim; not placing (review 2026-10-21)'%life);return
  if rid not in pool()['members']:   # a pool slot keeps its nominal owner; the claim names the run that trains on it
   e=next(v for v in data['experiments'] if v['id']==E);e['assigned_resource_ids']=list(dict.fromkeys(e.get('assigned_resource_ids',[])+[rid]));BoardRegistry.model_validate(data);tmp=registry.with_suffix('.tmp');tmp.write_text(yaml.safe_dump(data,sort_keys=False));tmp.replace(registry)
  DB.register_experiment_shards(E,[SHARD])
  c=STORE.claim(E,SHARD,rid,expected_tpu_name=n['name'].split('/')[-1])
 STATE['attempt']=dict(node=n,resource_id=rid,claim=c,started_at=time.time(),resolved_plan=resolved,start_step=STATE['last_optimizer_step'],restore_step_estimate=restore_baseline(),compile_cache=cache,compile_cache_key=cache_key);
 STATE.setdefault('hardware_log',[]).append(dict(run_id=c['run_id'],accelerator=n['acceleratorType'],zone=n['name'].split('/')[3],node=n['name'].split('/')[-1],
                                                 resource_id=rid,launched_at=time.time(),restore_step_estimate=STATE['attempt']['restore_step_estimate'],
                                                 compile_cache=(cache or {}).get('source'),compile_cache_key=(cache or {}).get('key')));STATE['additional_attempt_authorized']=False;save()
 code="""import json,sys,pathlib,subprocess,glob,hashlib
q=json.load(sys.stdin);p=q['plan'];r=pathlib.Path(q['root']);w=q['worker'];d=glob.glob('/dev/vfio/[0-9]*');x=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);assert len(d)==4 and x.returncode==1 and not x.stdout and not x.stderr
assert hashlib.sha256((r/'gemma_production_entry_20260919.py').read_bytes()).hexdigest()==p['entry_sha256']
for suffix in ['.log','.status.json','.ready.json','.audit']:
 old=r/(p['job_id']+'.worker-'+str(w)+suffix)
 if old.exists():old.rename(old.with_name(old.name+'.before-'+q['run']))
env=dict(p['env'],TPU_NAME=q['name'],GRPO_WORKER=str(w),GRPO_RUN_ID=q['run'],WANDB_RESUME='allow',**({'WANDB_API_KEY':q['wandb_key']} if q.get('wandb_key') else {}));unit='gemma-pt98k-rlvr-'+q['run'][:12]+'-w'+str(w)
subprocess.run(['sudo','-n','systemctl','reset-failed',unit],capture_output=True,text=True)
cmd=['sudo','-n','systemd-run','--collect','--uid=rebecca','--unit='+unit,'--property=WorkingDirectory='+str(r),'--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576']+['--setenv='+k+'='+v for k,v in env.items()]
cmd+=['python3',str(r/'tracked_entry.py'),'--log',str(r/(p['job_id']+'.worker-'+str(w)+'.log')),'--status',str(r/(p['job_id']+'.worker-'+str(w)+'.status.json')),'--run-id',q['run'],'--job-id',p['job_id'],'--worker',str(w),'--total-steps',str(p['total_steps']),'--wandb-project',p['wandb']['project'],'--wandb-run-name',p['job_id'],'--','bash',str(r/'prepare_and_run.sh')]
x=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert x.returncode==0,x.stderr;print(json.dumps(dict(worker=w,unit=unit)))
"""
 wandb_key=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai')[2]
 receipts=parallel(lambda w:remote(n,w,code,dict(plan=resolved,root=str(P),worker=w,name=n['name'].split('/')[-1],run=c['run_id'],wandb_key=wandb_key)),n)
 STATE['attempt']['workers']=receipts;save();STORE.observe(c['claim_token'],'RUNNING',detail=json.dumps(dict(phase='STAGING_RUNTIME',tracking=tracking())));status('STAGING_RUNTIME',workers=receipts)
def tracking():
 return dict(schema_version=1,root=str(P),job_id=PLAN['job_id'],total_steps=FINAL_STEP,wandb_project=PLAN['wandb']['project'],wandb_run_name=PLAN['job_id'],
             wandb_url=PLAN['wandb']['url'],worker_log=str(P/(PLAN['job_id']+'.worker-<w>.log')),worker_status=str(P/(PLAN['job_id']+'.worker-<w>.status.json')))
def unit_name(a,w):return 'gemma-pt98k-rlvr-'+a['claim']['run_id'][:12]+'-w'+str(w)
def observe(a):
 code="""import pathlib,json,sys,subprocess
q=json.load(sys.stdin);r=pathlib.Path(q['root']);w=q['worker'];j=q['job'];paths={'status':r/(j+'.worker-'+str(w)+'.status.json'),'progress':r/(j+'.worker-'+str(w)+'.audit/production-progress.json'),'ready':r/(j+'.worker-'+str(w)+'.ready.json'),'restore':r/(j+'.worker-'+str(w)+'.audit/restore.json'),'guard_failure':r/(j+'.worker-'+str(w)+'.audit/guard-failure.json'),'hbm':r/(j+'.worker-'+str(w)+'.audit/hbm.json')};out={k:json.loads(p.read_text()) if p.exists() else None for k,p in paths.items()};p=r/(j+'.worker-'+str(w)+'.log');f=p.open('rb') if p.exists() else None;f.seek(max(0,p.stat().st_size-65536)) if f else None;out['tail']=f.read().decode('utf-8','replace')[-20000:] if f else '';f.close() if f else None;u=subprocess.run(['systemctl','show','-p','ActiveState','-p','SubState','-p','Result','-p','ExecMainStatus',q['unit']],capture_output=True,text=True,timeout=30);out['unit']=dict(l.split('=',1) for l in u.stdout.splitlines() if '=' in l) if u.returncode==0 else {'error':u.stderr[-300:]};s=out['unit'].get('ActiveState');out['exited']=s in ('inactive','failed') or (s is None and (out['status'] or {}).get('exit_code') is not None)
st=out['status'] or {};pid=st.get('child_pid');out['child_dead']=False
if s=='active' and st.get('state')=='RUNNING' and pid:
 # The training process died but the wrapper still waits for EOF its subprocesses (vLLM engine) keep open (2026-10-22, B)
 try:out['child_dead']=pathlib.Path('/proc/%d/stat'%pid).read_text().rsplit(') ',1)[-1][:1] in ('Z','X')
 except FileNotFoundError:out['child_dead']=True
out['exited']=out['exited'] or out['child_dead'];out['active']=not out['exited'];print(json.dumps(out))
"""
 return parallel(lambda w:remote(a['node'],w,code,dict(root=str(P),worker=w,job=PLAN['job_id'],unit=unit_name(a,w))),a['node'])
def capture_provenance(a):
 """Copy worker 0's runtime provenance off the TPU once per attempt."""
 if a.get('provenance_saved'):return
 audit=str(P)+'/'+PLAN['job_id']+'.worker-0.audit/'
 def fetch(name):
  try:
   p=subprocess.run(ssh(a['node'],0)+['cat '+shlex.quote(audit+name)],capture_output=True,text=True,timeout=60)
   return p.stdout if p.returncode==0 and p.stdout.strip() else None
  except Exception:return None
 manifest=fetch('runtime-provenance.json')
 if manifest is None:return
 got={'runtime-provenance.json':manifest}
 for name in ('resolved-trainer.json','resolved-sampler.json','resolved-kernel-contract.json','resolved-vllm-adapter.json','resolved-precision.json'):
  text=fetch(name)
  if text is not None:got[name]=text
 d=P/'provenance'/a['claim']['run_id'][:12];d.mkdir(parents=True,exist_ok=True)
 for name,text in got.items():(d/name).write_text(text)
 try:digest=json.loads(manifest).get('manifest_hash')
 except Exception:digest=None
 a['provenance_saved']=dict(at=time.time(),dir=str(d),manifest_hash=digest,files=sorted(got));save()
def archive_worker_logs(a):
 """Copy full worker logs off the TPU before the node can disappear."""
 d=P/'failures'/a['claim']['run_id'][:12];d.mkdir(parents=True,exist_ok=True)
 def one(w):
  out=d/('worker-%d.log'%w)
  if out.exists() and out.stat().st_size and not out.read_text(errors='replace').startswith('ARCHIVE FAILED'):
   return out.stat().st_size   # already collected on an earlier try: never overwrite it with a failed copy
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
 import re
 out={}
 for log in sorted(Path(archive).glob('worker-*.log')):
  lines=[l.strip()[:300] for l in log.read_text(errors='replace').splitlines() if re.search(r'Error|Traceback|RESOURCE_EXHAUSTED|Killed|exit code|FAILED|Exception|DATA_ORDER_GUARD|GRPO_KV_CAPACITY short|GRPO_RESTORE',l)]
  if lines:out[log.stem]=lines[-limit:]
 return out
def checkpoint_committed(step,final=False,periods=None):
 """Full-state checkpoint `step` committed in the run's bucket (direct metadata read, at checkpoint steps only)."""
 # Off-period steps are checked only when already known (checkpoints saved under an earlier cadence, 2026-10-22).
 if step<=0 or (all(step%p for p in (periods or {PERIOD})) and not final and str(step) not in STATE.get('checkpoints',{})):return False
 c0=STATE.get('checkpoints',{}).get(str(step),{})
 if c0.get('weights_only_at') or c0.get('weights_only_started_at'):return False   # optimizer state stripped: not a resume point
 try:
  from google.cloud import storage
  bucket,prefix=PLAN['checkpoint_root'][5:].split('/',1)
  m=json.loads(storage.Client().bucket(bucket).blob(prefix+'/'+str(step)+'/_CHECKPOINT_METADATA').download_as_bytes(timeout=30))
  return bool(m.get('commit_timestamp_nsecs')) and {'model_params','optimizer_state'}<=set(m.get('item_handlers',{}))
 except Exception:return False
def note_checkpoints(step,a=None):
 """Record committed checkpoints as they appear (one metadata read per new checkpoint step), apply retention, flag growth."""
 known=STATE.setdefault('checkpoints',{})
 periods=active_periods(a)
 for k in sorted({k for p in periods for k in range(max(p,(step//p-2)*p),step+1,p)}):   # the newest few only: one read per new checkpoint
  if 'committed_seen_at' not in known.get(str(k),{}) and checkpoint_committed(k,periods=periods):known.setdefault(str(k),dict(restore_verified=False))['committed_seen_at']=time.time()
 apply_retention(a)
 kept=[k for k,c in known.items() if c.get('committed_seen_at') and not c.get('deleted_at')]
 if len(kept)>RETENTION_KEPT_FLAG and not STATE.get('retention_flagged'):
  STATE['retention_flagged']=dict(at=time.time(),checkpoints=len(kept),gib_estimate=len(kept)*PLAN['durability']['checkpoint_size_estimate_gib'],
   reason='More than %d full-state checkpoints kept (the approved rule keeps about 9 per run); check storage against the $10/day cap'%RETENTION_KEPT_FLAG)
RETENTION_KEPT_FLAG=12
RETENTION_SCOPE='gs://rebecca_east5/gemma4-posttraining98k-rlvr/'
RETENTION_POLICY='LATEST2_EVERY50_VERIFIED_PINNED'
DELETES_PER_TICK=3
def retention_plan(a=None):
 """(delete, keep) under the user's rule (2026-10-20 'Latest 3 + every 50th', latest 2 since 2026-10-25 'RLVR keep latest 2';
 deletes allowed 2026-10-21 'i allow deletes under gs://rebecca_east5/gemma4-posttraining98k-rlvr/'): keep the latest 2 committed, every 50th step, the final step,
 the two newest restore-verified (2026-10-22), pinned checkpoints and the live attempt's restore point; delete only older
 checkpoints."""
 r=PLAN['durability']['retention']
 known=STATE.get('checkpoints',{})
 committed=sorted(int(k) for k,c in known.items() if c.get('committed_seen_at') and not c.get('deleted_at'))
 if len(committed)<2:return [],set(committed)
 keep=set(committed[-int(r['keep_latest']):])|{k for k in committed if k%int(r['keep_every'])==0}|{int(x) for x in r.get('pinned',[])}|{FINAL_STEP}
 # The two newest restore-verified checkpoints (user 2026-10-22, "Yes, latest two verified", the AGENTS.md default); older
 # verified ones are deleted like any other (logged). The live attempt's resume point is always kept.
 keep|=set(sorted(k for k in committed if known.get(str(k),{}).get('restore_verified'))[-2:])
 if a:keep|={int((a.get('restore_actual') or {}).get('optimizer_step') or 0),int(a.get('restore_step_estimate') or 0)}
 return [k for k in committed if k<committed[-1] and k not in keep],keep
def apply_retention(a):
 if PLAN['durability']['retention'].get('policy')!=RETENTION_POLICY:return
 delete,keep=retention_plan(a)
 if delete:
  newest=max(int(k) for k,c in STATE['checkpoints'].items() if c.get('committed_seen_at') and not c.get('deleted_at'))
  for k in delete[:DELETES_PER_TICK]:delete_checkpoint(k,newest,keep)
 apply_milestone_strips(a)
def apply_milestone_strips(a):
 """Also called with no attempt (a pending run: user 2026-10-23 asked for step 50 now, not at the next training tick)."""
 if PLAN['durability']['retention'].get('policy')!=RETENTION_POLICY:return
 strip=strip_plan(a)
 if not strip:return
 newest=max(int(k) for k,c in STATE['checkpoints'].items() if c.get('committed_seen_at') and not c.get('deleted_at'))
 for k in strip[:DELETES_PER_TICK]:strip_optimizer_state(k,newest)
def strip_plan(a=None):
 """Every-50th milestones kept as weights only (user 2026-10-23: "save the every-50th checkpoints as weights only" and
 "delete the optimizer state from the step-50 checkpoint and keep its weights"). A milestone keeps its full state while
 it is one of the latest committed, the final step, pinned, one of the two newest restore-verified or the live attempt's
 restore point; after that its optimizer_state/ is deleted and model_params/ plus metadata stay."""
 r=PLAN['durability']['retention']
 if not r.get('milestone_weights_only'):return []
 known=STATE.get('checkpoints',{})
 committed=sorted(int(k) for k,c in known.items() if c.get('committed_seen_at') and not c.get('deleted_at'))
 if len(committed)<2:return []
 full=set(committed[-int(r['keep_latest']):])|{int(x) for x in r.get('pinned',[])}|{FINAL_STEP}
 full|=set(sorted(k for k in committed if known.get(str(k),{}).get('restore_verified'))[-2:])
 if a:full|={int((a.get('restore_actual') or {}).get('optimizer_step') or 0),int(a.get('restore_step_estimate') or 0)}
 return [k for k in committed if k%int(r['keep_every'])==0 and k<committed[-1] and k not in full and not known[str(k)].get('weights_only_at')]
def strip_optimizer_state(k,newest):
 """Delete optimizer_state/ of one milestone of this run (one prefix listing), keep model_params/ and metadata. Marked
 weights-only in STATE first, so a partial strip is never chosen as a restore point. Logged like a deletion."""
 root=PLAN['checkpoint_root'].rstrip('/')
 if not root.startswith(RETENTION_SCOPE) or not root.endswith('/'+PLAN['job_id']+'/checkpoints/actor'):raise RuntimeError('retention outside its scope: '+root)
 if not isinstance(k,int) or k<=0 or k>=newest or k not in strip_plan(STATE.get('attempt')):raise RuntimeError('refusing to strip checkpoint %r'%k)
 if not checkpoint_committed(newest,final=newest==FINAL_STEP):return
 c=STATE['checkpoints'][str(k)];c.setdefault('weights_only_started_at',time.time());save()
 from google.cloud import storage
 client=storage.Client();bucket,prefix=root[5:].split('/',1);b=client.bucket(bucket)
 folder=prefix+'/'+str(k)+'/optimizer_state/'
 blobs=[x for x in client.list_blobs(b,prefix=folder)]
 size=sum(x.size or 0 for x in blobs)
 for i in range(0,len(blobs),100):
  with client.batch(raise_exception=False):
   for x in blobs[i:i+100]:x.delete()
 left=[x.name for x in client.list_blobs(b,prefix=folder,max_results=1)]
 rec=dict(at=time.time(),step=k,kind='optimizer_state',uri='gs://'+bucket+'/'+folder,objects=len(blobs),bytes=size,newest_committed=newest,
          remaining_objects=len(left),rule='every-50th milestone kept as weights only (user 2026-10-23)')
 with (P/'checkpoint-deletions.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
 if not left:c['weights_only_at']=rec['at']
 save();print('CHECKPOINT_OPTIMIZER_STRIPPED '+json.dumps(rec),flush=True)
def delete_checkpoint(k,newest,keep):
 """Delete one superseded checkpoint folder of this run: metadata first (a partial delete never looks committed), then the
 folder's objects found by one prefix listing (Orbax object names are not deterministic), then a one-object check. Logged."""
 root=PLAN['checkpoint_root'].rstrip('/')
 if not root.startswith(RETENTION_SCOPE) or not root.endswith('/'+PLAN['job_id']+'/checkpoints/actor'):raise RuntimeError('retention outside its scope: '+root)
 if not isinstance(k,int) or k<=0 or k>=newest or k in keep:raise RuntimeError('refusing to delete checkpoint %r'%k)
 if not checkpoint_committed(newest,final=newest==FINAL_STEP):return   # re-read: the newer checkpoint must still be committed
 from google.cloud import storage
 client=storage.Client();bucket,prefix=root[5:].split('/',1);b=client.bucket(bucket)
 folder=prefix+'/'+str(k)+'/';meta=b.blob(folder+'_CHECKPOINT_METADATA')
 try:meta.delete()
 except Exception as exc:
  if 'Not Found' not in str(exc) and '404' not in str(exc):raise
 blobs=[x for x in client.list_blobs(b,prefix=folder)]
 size=sum(x.size or 0 for x in blobs)
 for i in range(0,len(blobs),100):
  with client.batch(raise_exception=False):
   for x in blobs[i:i+100]:x.delete()
 left=[x.name for x in client.list_blobs(b,prefix=folder,max_results=1)]
 rec=dict(at=time.time(),step=k,uri='gs://'+bucket+'/'+folder,objects=len(blobs)+1,bytes=size,newest_committed=newest,kept=sorted(keep),
          remaining_objects=len(left),rule=PLAN['durability']['retention']['rule'])
 with (P/'checkpoint-deletions.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
 if not left:STATE['checkpoints'][str(k)]['deleted_at']=rec['at']
 save();print('CHECKPOINT_DELETED '+json.dumps(rec),flush=True)
def verify_restore(a,step):
 """AGENTS.md: a checkpoint is restore-verified once an attempt that restored it measures a later optimizer step. The step
 is the one the worker reports it restored (restore.json), never the controller's estimate (review 2026-10-21)."""
 k=int((a.get('restore_actual') or {}).get('optimizer_step') or 0)
 if k>0 and step>k:
  c=STATE.setdefault('checkpoints',{}).setdefault(str(k),{})
  if not c.get('restore_verified'):c.update(restore_verified=True,verified_at=time.time(),verified_by=a['claim']['run_id'],verified_step=step)
def observe_absence(attempt,detail):
 row=next((r for r in STORE.rows() if r['run_id']==attempt['claim']['run_id']),None)
 if row is not None and row['state']=='LOST':return row
 return STORE.observe(attempt['claim']['claim_token'],'ABSENT',detail=detail)
def maintenance_since(node,since):
 import re,datetime
 m=re.search(r'maintenance event at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)',(node or {}).get('healthDescription') or '')
 at=datetime.datetime.fromisoformat(m.group(1)).replace(tzinfo=datetime.timezone.utc).timestamp() if m else None
 return at if at is not None and at>=since else None
MAINTENANCE_WINDOW=2*3600
def maintenance_recent(a):
 seen=a.get('infrastructure_outage_seen')
 return seen is True or (isinstance(seen,(int,float)) and time.time()-seen<MAINTENANCE_WINDOW)
def verify_wandb():
 """Check the W&B run exists through the API (wandb-guard venv; the key comes from ~/.netrc)."""
 if STATE.get('wandb_verified'):return
 w=PLAN['wandb'];code="import wandb,json,sys;r=wandb.Api(timeout=30).run(sys.argv[1]);print(json.dumps(dict(url=r.url,state=r.state,name=r.name,step=r.lastHistoryStep)))"
 p=subprocess.run(['/home/rebecca/.venvs/wandb-guard/bin/python','-c',code,'%s/%s/%s'%(w['entity'],w['project'],w['run_id'])],capture_output=True,text=True,timeout=90)
 if p.returncode==0:STATE['wandb_verified']=dict(json.loads(p.stdout.strip().splitlines()[-1]),at=time.time());save()
def lifecycle():
 """The authoritative Jobman lifecycle: a pause or completion set elsewhere is never overridden (review 2026-10-21)."""
 row=DB.experiment_states().get(E)
 return row['lifecycle'] if row is not None else None
def queue_gate():
 """Run B: wait for run A's completion, then take the v5p-64 from A (board assignment + central reservation, with backups).
 Both registries change under the board lock, and only from their expected owner (review 2026-10-21)."""
 q=PLAN.get('queue')
 if not q or STATE.get('queue_released'):return True
 done=Path(q['after_dir'])/'completion.json'
 if not done.exists():
  status('QUEUED',reason='Waiting for %s to complete (run A first on the same v5p-64)'%q['after_experiment']);return False
 stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
 with request_lock(DB.root):
  registry=default_registry_path(DB);text=registry.read_text();data=yaml.safe_load(text)
  holders=[e['id'] for e in data['experiments'] if RID in e.get('assigned_resource_ids',[])]
  ctext=CENTRAL.read_text();c=json.loads(ctext)
  entry=next((r for r in c['capacity_reservations'] if r['resource_id']==RID),None)
  if set(holders)-{q['after_experiment'],E} or (entry and entry['experiment_id'] not in (q['after_experiment'],E)):
   status('QUEUED',reason='v5p-64 held by %s (board) / %s (central), not by %s; not taking it'%(holders,entry and entry['experiment_id'],q['after_experiment']));return False
  (P/('control-board.before-queue-handoff-%s.yaml'%stamp)).write_text(text);(P/('central-config.before-queue-handoff-%s.json'%stamp)).write_text(ctext)
  for e in data['experiments']:
   if e['id']==q['after_experiment'] and RID in e.get('assigned_resource_ids',[]):e['assigned_resource_ids'].remove(RID)
  me=next(v for v in data['experiments'] if v['id']==E);me['assigned_resource_ids']=[RID]+[r for r in me.get('assigned_resource_ids',[]) if r!=RID]
  BoardRegistry.model_validate(data);tmp=registry.with_suffix('.tmp');tmp.write_text(yaml.safe_dump(data,sort_keys=False));tmp.replace(registry)
  if entry and entry['experiment_id']==q['after_experiment']:
   entry.update(experiment_id=E,unit=PLAN['controller_unit'],note='Queued hand-off %s: %s completed; the us-east5-a v5p-64 runs %s next (user 2026-10-20: run A first, then B). Before: '%(stamp,q['after_experiment'],E)+entry.get('note',''))
   ct=CENTRAL.with_name(CENTRAL.name+'.%d.tmp'%__import__('os').getpid());ct.write_text(json.dumps(c,indent=1)+'\n');ct.replace(CENTRAL)
 STATE['queue_released']=dict(at=time.time(),after=q['after_experiment'],completion=json.loads(done.read_text()));save()
 return True
def retire(a,phase,**kw):
 STATE.setdefault('history',[]).append(a);STATE.pop('attempt',None);status(phase,**kw)
def stop_workers(a,deadline=None):
 """Stop every worker unit and confirm it is no longer running (inactive/failed, or gone after --collect).
 With a deadline (epoch seconds; planned relaunch only), each host runs ONE root shell that reads the unit's cgroup, checks
 its own clock against the deadline and, still before it, sends SIGSTOP by kill(2) straight to every process of the
 unit (no systemd IPC between the check and the signals), prints FROZEN, then stops the unit. Past the deadline nothing
 runs. A result reports the unit state plus ' frozen' when that host froze (Codex cadence review rounds 4-6)."""
 def one(w):
  u=unit_name(a,w)
  if deadline:
   script=('cg=$(systemctl show -p ControlGroup --value %s); f=/sys/fs/cgroup$cg/cgroup.procs; [ -n "$cg" ] && [ -r "$f" ] || exit 4; '
           '[ "$(date +%%s)" -lt %d ] || exit 3; for p in $(cat "$f"); do kill -STOP "$p"; done; echo FROZEN; '
           'systemctl stop %s >/dev/null 2>&1; exit 0')%(u,int(deadline),u)
   act="sudo -n sh -c '%s'"%script
  else:
   act='sudo -n systemctl stop %s >/dev/null 2>&1'%u
  try:
   p=subprocess.run(ssh(a['node'],w)+[act+'; systemctl show -p ActiveState --value %s'%u],capture_output=True,text=True,timeout=180)
   lines=p.stdout.strip().splitlines()
   state=lines[-1] if p.returncode==0 and lines else 'unknown rc=%d %s'%(p.returncode,p.stderr.strip()[-160:])
   return state+(' frozen' if 'FROZEN' in lines else '')
  except subprocess.TimeoutExpired as exc:   # keep what already arrived: a FROZEN line counts (Codex round 7)
   out=exc.stdout.decode(errors='replace') if isinstance(exc.stdout,bytes) else (exc.stdout or '')
   return 'error: timeout'+(' frozen' if 'FROZEN' in out.splitlines() else '')
  except Exception as exc:return 'error: '+str(exc)[:160]   # SSH or host-alias failure: not confirmed
 results=parallel(one,a['node'])
 return all(s.split()[0] in ('inactive','failed') for s in results if s),results
BLOCKER_MARKERS=('DATA_ORDER_GUARD','RESTORE_GUARD')
ARCHIVE_TRIES=3
def blocker_in_logs(archive):
 """Whole archived logs, not the 6-line diagnosis window (Fable re-review S1)."""
 for log in sorted(Path(archive).glob('worker-*.log')):
  for line in log.read_text(errors='replace').splitlines():
   if any(m in line for m in BLOCKER_MARKERS):return line.strip()[:400]
 return None
def collect_logs(a):
 """Archive worker logs; retry on later ticks while any worker's copy failed (Codex re-review #5), then go on with what
 there is. Returns the archive directory once collection is complete or the retries are spent, else None."""
 if a.get('log_archive_done'):return a['log_archive']
 archive=archive_worker_logs(a);a['log_archive']=archive;a['log_archive_tries']=a.get('log_archive_tries',0)+1
 failed=[p.name for p in sorted(Path(archive).glob('worker-*.log')) if p.read_text(errors='replace').startswith('ARCHIVE FAILED')]
 a['log_archive_failed']=failed
 a['log_archive_done']=not failed or a['log_archive_tries']>=ARCHIVE_TRIES;save()
 return archive if a['log_archive_done'] else None
def set_blocked(a,reason,**kw):
 """Record the blocking decision before any cleanup, so no later path (infrastructure loss, controller restart) can turn
 the attempt into an ordinary recovery (Codex re-review #3, #4). tick() never places a blocked run."""
 if not STATE.get('blocked'):
  STATE['blocked']=dict(at=time.time(),run_id=a['claim']['run_id'],cleanup_pending=True,reason=reason+
                        '. To resume after fixing: stop the unit, remove "blocked" from controller-state.json, start the unit.',**kw)
  save()
def block_attempt(a):
 """Stop every unit (confirmed, retried on later ticks), then retire the attempt as BLOCKED."""
 ok,results=stop_workers(a);a['stop_results']=dict(at=time.time(),results=results,confirmed=ok);save()
 if not ok:status('STOPPING_WORKERS',reason='Blocked (%s); not every worker unit is confirmed stopped yet'%STATE['blocked']['reason'][:200],results=results);return
 archive=collect_logs(a)
 if archive is None:
  status('COLLECTING_LOGS',reason='Blocked; worker logs %s not copied yet (try %d of %d)'%(a.get('log_archive_failed'),a['log_archive_tries'],ARCHIVE_TRIES));return
 STATE['blocked']['log_archive']=archive
 STATE['blocked']['cleanup_pending']=False
 observe_absence(a,json.dumps(dict(phase='BLOCKED',reason=STATE['blocked']['reason'][:500])))
 retire(a,'BLOCKED',reason=STATE['blocked']['reason'],log_archive=archive)
def finish_exited_attempt(a,step):
 """Workers confirmed exited and the run is not complete: stop every unit (confirmed, retried on later ticks until every
 unit is down or the instance is gone; review 2026-10-21), collect logs, then record the outcome and release the attempt.
 A deterministic guard failure (attempt-tagged sidecar or anywhere in the logs) blocks, before the maintenance check."""
 ok,results=stop_workers(a);a['stop_results']=dict(at=time.time(),results=results,confirmed=ok);save()
 if not ok:
  status('STOPPING_WORKERS',reason='Not every worker unit is confirmed stopped; retrying before any recovery',results=results);return
 archive=collect_logs(a)
 if archive is None:
  status('COLLECTING_LOGS',reason='Worker logs %s not copied yet (try %d of %d)'%(a.get('log_archive_failed'),a['log_archive_tries'],ARCHIVE_TRIES));return
 marker=(a.get('guard_failure') or {}).get('message') or blocker_in_logs(archive)
 if marker:
  set_blocked(a,'Data-order or restore guard failed (%s). Relaunching would repeat it'%marker[:300],marker=marker,log_archive=archive)
  STATE['blocked']['cleanup_pending']=False
  observe_absence(a,json.dumps(dict(phase='BLOCKED',reason=marker[:500])))
  retire(a,'BLOCKED',reason=STATE['blocked']['reason'],log_archive=archive);return
 if maintenance_recent(a):
  observe_absence(a,json.dumps(dict(phase='PENDING_RECOVERY',cause='Cloud maintenance interrupted workers')))
  STATE.setdefault('capacity_interruptions',[]).append(dict(run_id=a['claim']['run_id'],state='MAINTENANCE',at=time.time(),log_archive=archive))
  retire(a,'PENDING_RECOVERY',optimizer_step=STATE['last_optimizer_step'],reason='Cloud maintenance interrupted workers; resume the latest committed checkpoint after READY+IDLE');return
 # A recorded failure never by itself stops the run (AGENTS.md): count it per TPU instance, archive, recover.
 STATE['failures_without_progress']+=1
 failed=compile_cache_failed(archive) if a.get('compile_cache') else None
 if failed:   # an integrity failure, or a second I/O failure of the same key, makes later attempts start cold (Fable #3)
  key=a['compile_cache']['key'];io=STATE.setdefault('compile_cache_io_failures',{})
  if '"kind": "io"' in failed:io[key]=io.get(key,0)+1
  if '"kind": "io"' not in failed or io[key]>=2:
   STATE.setdefault('compile_cache_bad',{})[key]=dict(at=time.time(),run_id=a['claim']['run_id'],detail=failed)
 diagnosis=failure_diagnosis(archive)
 acc=a['node'].get('acceleratorType');guard=None
 if acc in PLAN['capacity_policy'].get('unvalidated_layouts',[]) and not a.get('progressed'):
  # Infrastructure is not the layout: an unhealthy node at exit (e.g. UNHEALTHY_TPU) never disables it (Fable layout review #1).
  bug=code_failure(archive)
  cache_bad=compile_cache_failed(archive)
  guard=('validated (this or a sibling run)' if layout_validated(acc) else 'compile cache restore failed: %s (not the layout)'%cache_bad if cache_bad
         else 'not production (host setup failure)' if not reached_production(archive,a)
         else 'restore-guard code failure in %s (not the layout)'%bug if bug
         else 'node health %s at exit'%(a.get('unhealthy_at_exit') or a.get('health_at_exit'))
         if a.get('unhealthy_at_exit') or a.get('health_at_exit') not in ('HEALTHY',None) else 'disable')
 if guard=='disable':
  # Guarded layout (user 2026-10-22): a worker failure (not maintenance or capacity loss) before this attempt's first new
  # optimizer step disables it; with no other enabled layout the run is BLOCKED (tick), never retried unchanged.
  STATE.setdefault('disabled_layouts',{})[acc]=dict(at=time.time(),run_id=a['claim']['run_id'],log_archive=archive,diagnosis=diagnosis,fingerprint=layout_fingerprint(acc),
                                                    reason='unvalidated %s layout failed before its first optimizer step'%acc)
 STORE.observe(a['claim']['claim_token'],'ABSENT',detail=json.dumps(dict(phase='FAILED',diagnosis=diagnosis,log_archive=archive)))
 STATE.setdefault('failure_log',[]).append(dict(run_id=a['claim']['run_id'],at=time.time(),step=step,failures_without_progress=STATE['failures_without_progress'],log_archive=archive,diagnosis=diagnosis,layout_guard=guard))
 retire(a,'PENDING_RECOVERY',optimizer_step=STATE['last_optimizer_step'],reason='Worker exited (failure %d without progress on this TPU instance); peers stopped and confirmed, logs archived; retrying from the latest committed checkpoint'%STATE['failures_without_progress'],log_archive=archive,diagnosis=diagnosis)
CODE_FAILURE_FRAMES=(' in sync_restored_policy',' in restored_policy')   # our restore-guard wrapper, not the layout
def code_failure(archive):
 """The fatal stack ran through our own restore-guard code (entry restored_policy / pt98k_runtime.sync_restored_policy):
 a code defect, not evidence about the layout (2026-10-22 B a4683ff816be: the fingerprint's host-offloaded reduction)."""
 for p in Path(archive).glob('worker-*.log'):
  text=p.read_text(errors='replace')
  if ('Fatal Python error' in text or 'Traceback' in text) and any(f in text for f in CODE_FAILURE_FRAMES):return p.name
 return None
def reached_production(archive,a=None):
 """A layout failure needs the training program to have started (GRPO_PHASE=STARTING_PRODUCTION in a log, or the
 worker's restore record, written at learner init); a host setup failure says nothing about the layout (Codex layout
 review #2). The restore record keeps the guard working when log copies failed (Fable layout review #2)."""
 return bool((a or {}).get('restore_actual')) or any('GRPO_PHASE=STARTING_PRODUCTION' in p.read_text(errors='replace') for p in Path(archive).glob('worker-*.log'))
def layout_fingerprint(acc):
 """The exact layout configuration a validation covers (Codex run-C review #2): mapping and token limits."""
 return hashlib.sha256(json.dumps(dict(layout=layouts.ALL_LAYOUTS[acc],tokens=[layouts.TOTAL_TOKENS,layouts.PROMPT_TOKENS,layouts.KV_BUFFER]),
                                  sort_keys=True).encode()).hexdigest()[:16]
def sibling_states():
 out=[]
 for d in PLAN.get('siblings',[]):
  try:out.append((Path(d).name,json.loads((Path(d)/'controller-state.json').read_text())))
  except Exception:pass
 return out
def layout_validated(acc):
 """Validated by this run or a sibling run with the identical layout configuration (Fable layout review #3)."""
 fp=layout_fingerprint(acc)
 return any(((st.get('validated_layouts') or {}).get(acc) or {}).get('fingerprint')==fp for st in [STATE]+[x for _,x in sibling_states()])
def layouts_disabled():
 """Layouts this run must not place on: its own disables, plus a sibling's disable of the identical configuration
 (fingerprint) while no run has validated it (shared pool 2026-10-22: one pre-step failure costs one attempt, not three)."""
 # A validation of the identical configuration anywhere lifts this run's own pre-step disable (Fable pool review #3); a
 # disable covers the configuration that failed, so a changed layout (new fingerprint) is unvalidated and guarded again.
 out={acc:rec for acc,rec in (STATE.get('disabled_layouts') or {}).items()
      if not (acc in layouts.ALL_LAYOUTS and rec.get('fingerprint') and (rec['fingerprint']!=layout_fingerprint(acc) or layout_validated(acc)))}
 for name,st in sibling_states():
  for acc,rec in (st.get('disabled_layouts') or {}).items():
   if acc not in out and acc in layouts.ALL_LAYOUTS and rec.get('fingerprint')==layout_fingerprint(acc) and not layout_validated(acc):
    out[acc]=dict(rec,source=name)
 return out
def terminal_restore(a):
 """The attempt restored the final checkpoint (nothing left to train) and that checkpoint is committed (Codex re-review #2)."""
 return int((a.get('restore_actual') or {}).get('optimizer_step') or 0)>=FINAL_STEP and checkpoint_committed(FINAL_STEP,final=True)
def complete(a):
 status('TRAINING_FINISHED_VERIFYING_CHECKPOINT',optimizer_step=FINAL_STEP)
 if not checkpoint_committed(FINAL_STEP,final=True):raise RuntimeError('final checkpoint %d not committed yet'%FINAL_STEP)
 from google.cloud import storage
 bucket,prefix=PLAN['checkpoint_root'][5:].split('/',1);blob=storage.Client().bucket(bucket).blob(prefix+'/'+str(FINAL_STEP)+'/_CHECKPOINT_METADATA');raw=blob.download_as_bytes()
 receipt=dict(uri=PLAN['checkpoint_root']+'/'+str(FINAL_STEP),metadata_sha256=hashlib.sha256(raw).hexdigest(),generation=blob.generation,optimizer_step=FINAL_STEP,restore_verified=False,at=time.time())
 atomic(P/'completion.json',receipt)
 STORE.observe(a['claim']['claim_token'],'SUCCEEDED',detail=json.dumps(dict(phase='TRAINING_COMPLETE',**receipt)),output_uri=receipt['uri'],output_checksum=receipt['metadata_sha256'])
 DB.set_experiment_lifecycle(E,'COMPLETED',note='All %d RL steps done; final full-state checkpoint committed: %s'%(FINAL_STEP,receipt['uri']))
 retire(a,'TRAINING_COMPLETE',checkpoint=receipt)
def observe_attempt(a,nodes,life):
 """One observation of the live attempt; returns seconds to sleep."""
 matching=next((n for n in nodes if n['name']==a['node']['name'] and str(n['id'])==str(a['node']['id'])),None)
 if not matching:
  check=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',a['node']['name'].split('/')[-1],'--project=vision-mix','--zone='+a['node']['name'].split('/')[3],'--format=json'],capture_output=True,text=True,timeout=40)
  if check.returncode and 'NOT_FOUND' in check.stderr:
   row=observe_absence(a,'Exact Cloud TPU NOT_FOUND; the run resumes from its latest committed checkpoint')
   if row['state']=='LOST':retire(a,'PENDING_RECOVERY',reason='TPU instance gone (NOT_FOUND; not counted as a failure)',lost_after_step=STATE['last_optimizer_step'])
   else:status('PENDING_RECOVERY',reason='Closing the claim of the vanished TPU instance')
   return 45
  new=None
  if check.returncode==0:
   try:new=json.loads(check.stdout).get('id')
   except Exception:new=None
   new=str(new) if new not in (None,'') else None   # an absent id is no evidence of a replacement
  if new and new!=str(a['node']['id']):
   # Same name, different immutable ID: the recorded instance was replaced and its workers are gone (review 2026-10-21).
   row=observe_absence(a,'Recorded TPU instance %s was replaced under the same name by %s; the attempt is gone'%(a['node']['id'],new))
   if row['state']=='LOST':retire(a,'PENDING_RECOVERY',reason='TPU instance replaced under the same name (not counted as a failure)',replaced_by=new)
   else:status('PENDING_RECOVERY',reason='Closing the claim of the replaced TPU instance')
   return 45
  status('OBSERVATION_UNAVAILABLE',reason='Cloud node not in the listing and describe gave no replacement evidence');return 45
 if matching.get('state')=='PREEMPTED':
  row=observe_absence(a,json.dumps({'capacity_recovery':{'vm_state':'PREEMPTED','observed_at':time.time()}}))
  if row['state']=='LOST':retire(a,'PENDING_RECOVERY',reason='Preemption (not counted as a failure)')
  return 45
 if matching.get('health')=='UNHEALTHY_MAINTENANCE':
  a['infrastructure_outage_seen']=time.time()
  status('WAITING_TPU_MAINTENANCE',reason='Cloud reports UNHEALTHY_MAINTENANCE; no idleness inferred, no duplicate launched');return 45
 at=maintenance_since(matching,a.get('started_at',0))
 if at and not maintenance_recent(a):a['infrastructure_outage_seen']=at
 if STATE.get('blocked'):
  block_attempt(a);return 45   # a recorded block is cleaned up before anything else
 if a.get('planned_relaunch'):
  finish_planned_relaunch(a);return 45   # a planned stop resumes its own cleanup (never the failure path)
 if a.get('stop_results') and not a['stop_results'].get('confirmed'):
  # A previous tick could not confirm every stop: finish that first, never relaunch around it.
  finish_exited_attempt(a,STATE.get('last_optimizer_step',0));return 45
 if a.get('log_archive_tries') and not a.get('log_archive_done'):
  finish_exited_attempt(a,STATE.get('last_optimizer_step',0));return 45
 try:workers=observe(a)
 except Exception as exc:
  # AGENTS.md: a failed SSH or probe establishes nothing; never treat it as a worker exit.
  a.pop('exit_seen',None);since=a.setdefault('observation_unavailable_since',time.time());save()
  status('OBSERVATION_UNAVAILABLE',reason='Worker probe failed for %d min (a blocker to report, not an exit): %s'%((time.time()-since)//60,str(exc)[:300]));return 45
 a.pop('observation_unavailable_since',None)
 atomic(P/'workers-latest.json',dict(at=time.time(),workers=workers))
 try:capture_provenance(a)
 except Exception as exc:a['provenance_error']=str(exc)[:300]
 failure=next((w['guard_failure'] for w in workers if (w.get('guard_failure') or {}).get('run_id')==a['claim']['run_id']),None)
 if failure and not a.get('guard_failure'):
  a['guard_failure']=failure
  set_blocked(a,'Data-order or restore guard failed (%s). Relaunching would repeat it'%failure.get('message','')[:300],marker=failure.get('message'))
  block_attempt(a);return 45
 rec=workers[0].get('restore') or {}
 if rec.get('run_id')==a['claim']['run_id'] and not a.get('restore_actual'):a['restore_actual']=rec;save()
 if a.get('restore_actual') and not a.get('restore_check'):
  # Validated on every observation until the decision itself is saved (Codex re-review #3). A restore below the latest
  # committed checkpoint (e.g. a listing problem) would lose progress and collide with saved checkpoints (Fable S2).
  expected=int(a.get('restore_step_estimate') or 0);actual=int(a['restore_actual'].get('optimizer_step') or 0)
  if actual<expected:
   a['restore_check']=dict(at=time.time(),result='BLOCK',expected=expected,actual=actual)
   set_blocked(a,'RESTORE_GUARD: worker restored optimizer step %d but checkpoint %d is committed (%d steps would be lost)'%(actual,expected,expected-actual),restore=a['restore_actual'])
   block_attempt(a);return 45
  a['restore_check']=dict(at=time.time(),result='ACCEPTED',expected=expected,actual=actual);save()
 steps=[int((w.get('progress') or {}).get('optimizer_step',0)) for w in workers];step=min(steps)
 obs=[float((w.get('progress') or {}).get('observed_at') or 0) for w in workers]
 if steps and min(steps)==max(steps) and all(obs) and all((x.get('progress') or {}).get('phase')=='TRAINING' for x in workers):
  last=a.get('last_step_obs')   # fastest observed step of this attempt (worker clock): planned-relaunch limits
  if last and step==last[0]+1 and max(obs)>last[1]:
   a['min_step_s']=min(a.get('min_step_s') or 1e9,max(obs)-last[1])
  if not last or step!=last[0]:a['last_step_obs']=[step,max(obs)]
 if not a.get('production_released') and all(w['active'] and (w.get('ready') or {}).get('run_id')==a['claim']['run_id'] for w in workers):
  code="import pathlib,json,sys;q=json.load(sys.stdin);p=pathlib.Path(q['path']);t=p.with_suffix('.tmp');t.write_text(json.dumps({'run_id':q['run_id']}));t.replace(p);print('{}')"
  parallel(lambda w:remote(a['node'],w,code,dict(path=str(P/('start-'+a['claim']['run_id']+'.json')),run_id=a['claim']['run_id'])),a['node'])
  a['production_released']=True;save()
 if step>STATE['last_optimizer_step']:
  STATE['last_optimizer_step']=step;STATE['failures_without_progress']=0;STATE['last_progress_at']=time.time()
 restored=int((a.get('restore_actual') or {}).get('optimizer_step') or 0)
 if a.get('restore_actual') and step>restored:
  acc=a['node'].get('acceleratorType');a['progressed']=True
  hbm=max((w.get('hbm') or {}).get('peak_gib') or 0 for w in workers)
  for h in STATE.get('hardware_log',[]):
   if h['run_id']==a['claim']['run_id']:h.update(first_new_step=restored+1,last_step=step,hbm_peak_gib=max(hbm,h.get('hbm_peak_gib') or 0) or None)
  if (acc in PLAN['capacity_policy'].get('unvalidated_layouts',[])
      and ((STATE.get('validated_layouts') or {}).get(acc) or {}).get('fingerprint')!=layout_fingerprint(acc)):   # new or changed layout (Fable run-C S2)
   STATE.setdefault('validated_layouts',{})[acc]=dict(at=time.time(),run_id=a['claim']['run_id'],optimizer_step=step,restored_step=restored,fingerprint=layout_fingerprint(acc),
                                                     hbm_peak_gib=hbm,hbm_limit_gib=max((w.get('hbm') or {}).get('limit_gib') or 0 for w in workers))
   save()
 if a.get('progressed'):maybe_publish_cache(a,step,restored)
 if step>0:
  verify_restore(a,step);note_checkpoints(step,a)
  if planned_relaunch(a,workers):return 45
  try:verify_wandb()
  except Exception as exc:STATE['wandb_error']=str(exc)[:300]
 gone=sorted(i for i,w in enumerate(workers) if w['exited'])
 if gone and (not a.get('exit_seen') or a['exit_seen']['workers']!=gone):
  a['exit_seen']=dict(at=time.time(),workers=gone,units=[workers[i].get('unit') for i in gone]);a['health_at_exit']=matching.get('health')
  if matching.get('health') not in ('HEALTHY',None):a['unhealthy_at_exit']=matching.get('health')
  save();status('CONFIRMING_EXIT',reason='Workers %s report inactive/failed; confirming on the next observation (>= 30 s)'%gone);return 45
 if gone and matching.get('health') not in ('HEALTHY',None):
  a['unhealthy_at_exit']=matching.get('health');save()   # sticky: a later HEALTHY reading must not erase it (Codex run-C review #1)
 if not gone:a.pop('exit_seen',None)
 if gone and time.time()-a['exit_seen']['at']<30:return 30
 if gone:
  everyone_succeeded=len(gone)==len(workers) and all((w.get('status') or {}).get('exit_code')==0 for w in workers)
  terminal=all(int((w.get('restore') or {}).get('optimizer_step') or 0)>=FINAL_STEP and (w.get('restore') or {}).get('run_id')==a['claim']['run_id'] for w in workers)
  if everyone_succeeded and not a.get('guard_failure') and (step>=FINAL_STEP or (terminal and terminal_restore(a))):
   complete(a);return 45
  if (len(gone)<len(workers) and all((workers[i].get('status') or {}).get('exit_code')==0 for i in gone)
      and time.time()-a['exit_seen']['at']<1800):
   # Clean exits while peers still run happen only at the end, where hosts finish seconds apart: wait for the rest
   # instead of stopping them mid-finish (30 min cap, then the ordinary failure path).
   status('FINISHING',reason='Workers %s exited cleanly; waiting for the others'%gone);return 45
  finish_exited_attempt(a,step);return 45
 STORE.observe(a['claim']['claim_token'],'RUNNING',detail=json.dumps(dict(phase='TRAINING' if step else 'INITIALIZING',optimizer_step=max(step,STATE['last_optimizer_step']),current_worker_step=step,observed_at=time.time(),tracking=tracking())))
 status('TRAINING' if step else 'INITIALIZING',optimizer_step=max(step,STATE['last_optimizer_step']),current_worker_step=step,lifecycle=life,
        restore=a.get('restore_actual'),retention=STATE.get('retention_flagged'),wandb=STATE.get('wandb_verified'),
        hardware=dict(accelerator=a['node'].get('acceleratorType'),node=a['node']['name'].split('/')[-1]))
 return 45
def tick():
 """One controller iteration; returns seconds to sleep."""
 GUARD.tick()
 if STATE.get('phase')=='TRAINING_COMPLETE':   # completed work is never restarted
  with pool_lock():write_intent()
  return 300
 a=STATE.get('attempt');life=lifecycle()
 if not a:
  apply_retention(None)   # pending, held and blocked runs too (user 2026-10-25 cost cut); the newest committed (the next restore) is always kept
  if STATE.get('blocked'):
   with pool_lock():write_intent()
   status('BLOCKED',reason=STATE['blocked']['reason']);return 300
  disabled=layouts_disabled()
  if all(x in disabled for x in PLAN['capacity_policy']['accelerators']):
   status('BLOCKED',reason='Every layout of this run is disabled: '+'; '.join('%s: %s (%s%s)'%(k,v['reason'],v['run_id'][:12],', disabled by '+v['source'] if v.get('source') else '') for k,v in disabled.items())+
          '. Fix it, then remove the entry from disabled_layouts in the named controller-state.json with that unit stopped.')
   with pool_lock():write_intent()
   return 300
  if life!='ACTIVE':
   with pool_lock():write_intent()
   status('HELD',reason='Jobman lifecycle is %s: no placement or recovery until it is ACTIVE again (review 2026-10-21)'%life);return 60
  if not queue_gate():return 60
 else:retry_select(STATE,a['node']);save()
 nodes=cloud()
 if a:
  with pool_lock():write_intent(placed=True,target=a['resource_id'],run_id=a['claim']['run_id'])
  return observe_attempt(a,nodes,life)
 released={h['claim']['run_id'] for h in STATE.get('history',[])}
 for r in STORE.rows(E):
  # With no attempt recorded, every active claim of this run is released or orphaned: a controller stopped between
  # STORE.claim and saving the attempt never started workers (they start after that save). Close it so neither this run
  # nor a sibling is locked out of the slot (Codex pool review #2, Fable #4).
  if r['state'] in ACTIVE:
   why=('Released attempt (failure, preemption or replacement); closing the claim' if r['run_id'] in released else
        'Orphan claim: no attempt was recorded for it (controller stopped between the claim and saving the attempt; no workers were started)')
   try:STORE.observe(r['claim_token'],'ABSENT',detail=why)
   except ValueError:pass
 ready=candidates(nodes);byrid={rid:n for rid,n in ready};now=time.time()
 pref=STATE.get('prefer_rid') or {}
 if pref.get('until',0)>now and pref.get('rid') in byrid:   # after a planned relaunch: own slice first (warm compile cache)
  ready=[x for x in ready if x[0]==pref['rid']]+[x for x in ready if x[0]!=pref['rid']]
 off=layouts_disabled();usable=[x for x in PLAN['capacity_policy']['accelerators'] if x not in off]
 STATE['pool_skip']={k:v for k,v in (STATE.get('pool_skip') or {}).items() if v>now};skip=sorted(STATE['pool_skip'])
 with pool_lock():   # race-free priority A > B > C (user 2026-10-22): decide and publish the target under one lock
  write_intent(waiting=True,usable=usable,skip=skip)
  choice=pool_choice(RUN,pool()['priority'],read_intents(),[(rid,n['acceleratorType']) for rid,n in ready],now,units_alive())
  write_intent(waiting=True,usable=usable,skip=skip,target=choice)
 status('PENDING_CAPACITY',compatible_ready=len(ready),ready=[n['name'].split('/')[-1] for _,n in ready][:6],layouts_off=sorted(off),
        target=byrid[choice]['name'].split('/')[-1] if choice else None,provisioning='Existing requests stay managed by Jobman; this controller never provisions')
 if choice:
  try:launch(byrid[choice],choice)
  finally:
   if not STATE.get('attempt'):   # pass this slot over for a while so the run tries other free slots (no starvation)
    STATE.setdefault('pool_skip',{})[choice]=time.time()+POOL_SKIP;save()
    with pool_lock():write_intent(waiting=True,usable=usable,skip=sorted(STATE['pool_skip']))
  if STATE.get('attempt'):
   with pool_lock():write_intent(placed=True,target=choice,run_id=STATE['attempt']['claim']['run_id'])
 return 45
sys.path.insert(0,'/home/rebecca/controller');import controller_guard
GUARD=controller_guard.Guard(P,PLAN['controller_unit'],required=['plan.json','publish_checkpoint.py','budget_metrics.py','gemma_grpo_budget.py','recipe-files.json','layouts.py','compile_cache.py','gemma_bounded_init.py',
 'gemma_production_entry_20260919.py','gemma_shard_input_fix.py','pt98k_reward.py','pt98k_process_data.py','pt98k_runtime.py','answers.py','data/train.parquet','data/step-blocks.json',
 'prepare_and_run.sh','tracked_entry.py','source.tar.gz','../tpu_inference-0.0.0.post2.tar.gz','../runtime_patch.py','../host_offload.py','../memory_diagnostic.py'],
 watch=[P/'controller.py',P/'layouts.py',P/'plan.json',P/'gemma_production_entry_20260919.py',P/'pt98k_reward.py',P/'pt98k_process_data.py',P/'pt98k_runtime.py',G/'pt98k-rlvr-20261020'/'pool.json','/home/rebecca/controller/central-recovery-20260920/instance_retry.py'])
def main():
 global STATE
 lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 GUARD.preflight()
 STATE=json.loads((P/'controller-state.json').read_text()) if (P/'controller-state.json').exists() else dict(failures_without_progress=0,additional_attempt_authorized=True,last_optimizer_step=0)
 STATE['controller']=dict(code_sha=GUARD.sha,pid=__import__('os').getpid(),started_at=GUARD.started);save()
 while True:
  try:pause=tick()
  except Exception as exc:
   status('CONTROLLER_ERROR',error=str(exc)[:1800]);atomic(P/'controller-error.json',dict(at=time.time(),traceback=traceback.format_exc()));pause=45
  time.sleep(pause)
if __name__=='__main__':main()
