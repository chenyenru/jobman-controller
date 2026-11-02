import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
"""Base-model behavior sampling (8 samples/question, T=1, per-token logprob/entropy/stop-prob) on the GSM8K test questions
outside the 200-question subset of gemma4-behavior-sampling-east5-20261009, on the rebecca europe-west4-a v6e-8.

User 2026-10-16: "on europe-west4-a, try to finish the rest of the full gsm8k eval for the base model" -> chose "Base T=1 sampling,
all GSM8K". Same worker/behavior_sampling code, prompts, seeds, sampling key, budgets and scoring as the us-east5 run; the europe-west4
base copy (eager format), the Europe runtime bundle and the Europe bucket keep checkpoints, runtime and results inside europe-west4.
"""
import json,subprocess,time,hashlib,shlex,uuid,fcntl,traceback,concurrent.futures,collections
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_probe import _known_host_aliases
from jobman.board import default_registry_path
import yaml
P=Path(__file__).parent;S=Path('/home/rebecca/gemma4-cot6144-eval-20260919')
E='gemma4-base-sampling-gsm8k-euw4-20261016'
DB=Database();STORE=ExternalRuns(DB)
RT='/home/rebecca/gemma4-cot6144-eval-runtime';state={}
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
# Versioned protocol manifest (make_manifest.py, create-once); manifest/current names the version in force.
def manifest_path():return P/'manifest'/('protocol-'+(P/'manifest'/'current').read_text().strip()+'.json')
def manifest_hash():return canonical(json.loads(manifest_path().read_text()))
# Priority (user): SFT80, SFT->RL153, base, SFT160. RL-prompt variant keys only for the RL checkpoints (labeled).
# User 2026-10-15: add SFT160->RL s73 (manifest/checkpoint-addendum-sftrl73.json), all four keys, RL prompt first. RL-Zero s233
# (rl0_233) added after the user-approved one-off copy from rebecca_central1 to rebecca_east5 (checkpoint-addendum-rl0_233.json).
# User 2026-10-15: final SFT step 233 (sft233) staged from the public HF revision into rebecca_east5 (checkpoint-addendum-sft233.json).
# User 2026-10-16: Human-SFT s233 (human233) staged the same way (checkpoint-addendum-human233.json); supersedes the 2026-10-09 exclusion.
CKPTS=['base']
CKPT_KEYS={'base':['gsm8k']}
QUESTIONS=1119;UNIT=1;SAMPLES=8   # unit 1 question (2026-10-09: v5p-16 shards = decode batch / 8 questions, e.g. 3 at batch 24)
# Placement policy: us-east5 rebecca TPUs only (all checkpoints live in rebecca_east5). Layouts from the step-153 eval:
# ep=4 x tp=2 per 8 devices, FSDP over the rest; decode batch = per_device_batch_size x devices, a multiple of fsdp*ep.
# v6e-32 is excluded: batch 16 OOMed at init_decode_state (2026-10-05) and ep8/tp4 fails (2 KV heads < tp 4); batch 8 is not a
# multiple of fsdp*ep=16. No validated v6e-32 layout exists for this 8,192-token context.
# User 2026-10-10: use an idle v6e-32 as two independent 4-host halves (workers 0-3 and 4-7), each running the v6e-16 layout
# (ep4 tp2 fsdp2, decode batch 8: ~3.3 GB weights + ~22 GB KV per chip). One whole-slice process group needs batch >= 16
# (~44 GB KV per chip, OOM 2026-10-05), and a single 4-chip host needs ~35 GB per chip. Each half is its own session and claim;
# libtpu is restricted to the half by TPU_PROCESS_BOUNDS/TPU_PROCESS_ADDRESSES (split_env).
# 2026-10-10 22:20 UTC: v6e-32 split REMOVED. Both attempts failed TPU init on hosts 0-3 (SLICE_FAILURE_CHIP_DRIVER_ERROR;
# then TPU_RET_CHECK index_on_host 0 vs 1) while hosts 4-7 initialized, and each slice had a Google maintenance event 3-6 min
# later (the first was PREEMPTED, the second UNHEALTHY_MAINTENANCE). Not retried: it may damage Qwen3.5's fallback capacity.
# User 2026-10-15: run the v6e-64 as 16 independent single-host workers (2x2 chips each). A one-host probe and a 16-host concurrent
# probe initialized with split_env's single-host settings. Layout ep2 x tp2, decode batch 4 (8 samples refill the 4 slots; the
# sampling key is per (seed, question, position), so samples do not depend on batch or topology). Rollout: one canary part with
# the greedy patch check forced; the other 15 launch only after the canary collects a shard (validated_accelerators).
PLACEMENTS={'v6e-8':('europe-west4-a',1,8)}   # europe-west4-a only (user 2026-10-16); the v6e-8 layout validated by the us-east5 run
SPLIT={}
PDBS={'v6e-16':0.5,'v6e-32':0.5}
# User 2026-10-10: on a slot assigned to these training experiments, launch only while the training run has a live placement,
# and give the slot back (stop the eval there; completed shards are kept) when the training run is waiting for capacity.
YIELD_TO={}
import sys as _sys;_sys.path.insert(0,'/home/rebecca');import base_sampling_coord as COORD   # question coordination with the us-east5 helper
# User 2026-10-09: 'increase the per-device batch size if memory allows' (v5p-16). Ladder tried from the top; a RESOURCE_EXHAUSTED or
# HBM_HEADROOM_EXCEEDED (peak > 85% of HBM after the first decode steps, checked by the worker) steps down one level and is recorded.
PDBS_LADDER={'v5p-16':[4,3,2,1]}
HEADROOM=0.85
EP_TP={'v6e-64':(2,2)}
OOM_GUARDED={'v6e-16'}   # unvalidated layout (batch 8, same KV cache per chip as v6e-8): a RESOURCE_EXHAUSTED disables it
# Unvalidated split topology: any failure before its first collected shard disables it (not retried unchanged).
UNVALIDATED_SPLIT={'v6e-32','v6e-64'}
# AGENTS.md keeps one active placement per topology for a logical run. User 2026-10-15 exception for this run: up to two
# concurrent v6e-8 placements (validated layout; workers lease single questions, so two never hold the same unit).
# User 2026-10-18: "for europe-west4-a, yes, use the second europe-west4-a v6e-8" -> two concurrent v6e-8 placements (workers lease
# single questions, so two never hold the same unit; same validated v6e-8 layout).
# User 2026-10-21: "delete the suspended v6e-8 in europe-west4-a and replace them with my requests. use them to run base model
# sampling" -> 7 new spot v6e-8 slots (europe-west4-a-v6e8-seven-20261021:0-6) + the existing 2 = 9 concurrent v6e-8 placements
# (same validated layout; single-question leases keep placements disjoint).
MAX_PLACEMENTS={'v6e-8':9}
ACTIVE_STATES={'LAUNCHING','RUNNING','UNKNOWN'}
def zone(n):return n['name'].split('/')[3]
def tpu_name(n):return n['name'].split('/')[-1]
POOL=concurrent.futures.ThreadPoolExecutor(max_workers=8);STAGING={};STAGED=set()
def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save():atomic(P/'state.json',state)
CAPACITY_ERROR_TTL=6*3600
def prune_capacity_errors(nodes=None):
 now=time.time();live={n['name'] for n in nodes} if nodes else None;keep={}
 for k,v in (state.get('capacity_errors') or {}).items():
  age=now-(v.get('at') or 0)
  if 'rebecca' not in k.split('/')[-1].lower():continue
  if age>CAPACITY_ERROR_TTL:continue
  if live is not None and k not in live and age>600:continue
  keep[k]=v
 state['capacity_errors']=keep
def ssh(n,worker=0):
 try:a=_known_host_aliases(n,len(n.get('networkEndpoints',[0])),Path('/home/rebecca/.ssh/google_compute_known_hosts'))[worker]
 except ValueError as exc:
  if 'missing' not in str(exc):raise
  subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu_name(n),'--project=vision-mix','--zone='+zone(n),'--worker='+str(worker),'--ssh-key-file=/home/rebecca/.ssh/google_compute_engine','--quiet','--command=true'],capture_output=True,text=True,check=True,timeout=90)
  a=_known_host_aliases(n,len(n.get('networkEndpoints',[0])),Path('/home/rebecca/.ssh/google_compute_known_hosts'))[worker]
 e=n['networkEndpoints'][worker];ip=e.get('accessConfig',{}).get('externalIp') or e['ipAddress']
 return ['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+a,'-o','ConnectTimeout=15','rebecca@'+ip]
def remote(n,cmd,data=None,timeout=45,worker=0):
 p=subprocess.run(ssh(n,worker)+[cmd],input=None if data is None else json.dumps(data),capture_output=True,text=True,timeout=timeout)
 if p.returncode:raise RuntimeError(p.stderr[-900:]+p.stdout[-900:])
 return p.stdout
def rpc_one(w,op,worker=None,**kw):
 worker=w['workers'][0] if worker is None else worker   # a split half's first host, not host 0 of the slice
 return json.loads(remote(w['node'],RT+'/venv/bin/python '+str(P/'remote_agent.py'),dict(op=op,session=w['session'],**kw),timeout=240 if op=='archive' else 45,worker=worker))
def merge_polls(items):
 live=[x for x in items if x.get('ok')]
 if not live:raise RuntimeError('All worker observations unavailable; do not classify SSH failure as evaluator exit: '+'; '.join(x.get('error','') for x in items))
 vals=[x['value'] for x in live];out=dict(vals[0]);out['active']=any(v.get('active') for v in vals);out['tail']='\n'.join((v.get('tail') or '')[-1200:] for v in vals if v.get('tail'))
 for name in ['result-ref.json','wandb.json','patch-verification.json']:
  out[name]=next((v.get(name) for v in vals if v.get(name)),out.get(name))
 progresses=[v.get('progress.json') for v in vals if v.get('progress.json')]
 if progresses:out['progress.json']=max(progresses,key=lambda x:x.get('updated_at',0))
 assigns=[v.get('assignment.json') for v in vals if v.get('assignment.json')]
 out['assignment.json']=assigns[0] if assigns else None
 out['workers']=items
 return out
def rpc(w,op,**kw):
 if w.get('mode')=='multihost' and op in ['assign','ack','drain']:
  return dict(workers=[rpc_one(w,op,worker=i,**kw) for i in w['workers']])
 if w.get('mode')=='multihost' and op=='poll':
  items=[]
  for i in w['workers']:
   try:items.append(dict(worker=i,ok=True,value=rpc_one(w,op,worker=i,**kw)))
   except Exception as e:items.append(dict(worker=i,ok=False,error=str(e)[:600]))
  return merge_polls(items)
 return rpc_one(w,op,**kw)
def cloud():
 out=[]
 for z in sorted({v[0] for v in PLACEMENTS.values()}):
  p=subprocess.run(['gcloud','compute','tpus','tpu-vm','list','--project=vision-mix','--zone='+z,'--format=json'],capture_output=True,text=True,timeout=60)
  if p.returncode:raise RuntimeError(p.stderr[-600:])
  out+=[n for n in json.loads(p.stdout) if 'rebecca' in tpu_name(n).lower()]
 return out
def resource_ids():
 with DB.transaction() as con:ids=[r['id'] for r in con.execute('SELECT id FROM resources')]
 out={}
 for rid in ids:
  i=dict(DB.resource_observation_identity(rid) or {})
  acc=i.get('accelerator')
  if acc in PLACEMENTS and i.get('zone')==PLACEMENTS[acc][0] and i.get('project')=='vision-mix' and i.get('tpu_name'):out[i['tpu_name']]=rid
 return out
def board_holders(rid):
 """ACTIVE board experiments (other than this one) assigned this resource; their capacity is not taken."""
 reg=yaml.safe_load(default_registry_path(DB).read_text());lc=DB.experiment_states()
 return [e['id'] for e in reg['experiments'] if e['id']!=E and rid in e.get('assigned_resource_ids',[]) and (e['id'] not in lc or lc[e['id']]['lifecycle']=='ACTIVE')]
def training_live(exp):
 """The training supervisor reports a fresh, running placement (any other or stale status counts as needing capacity)."""
 try:st=json.loads(YIELD_TO[exp].read_text())
 except (OSError,ValueError):return False
 return time.time()-(st.get('at') or 0)<600 and bool(st.get('run_id')) and st.get('phase') not in (None,'WAITING_FOR_CAPACITY','SUPERVISOR_ERROR','COMPLETED')
def training_target(exp):
 """The TPU the training supervisor is placed on or staging/restarting on."""
 try:return json.loads(YIELD_TO[exp].read_text()).get('tpu_name')
 except (OSError,ValueError):return None
def yield_slot(rid):
 """None: not a shared slot. True: shared with a training run that is live elsewhere (usable). False: the training run needs it.

 2026-10-11: a live training run whose own placement is this slot (e.g. restaging at a planned redeploy) needs it too;
 previously the eval took the slot in that window and then never yielded while the run waited for idle chips."""
 holders=board_holders(rid)
 if not holders or not set(holders)<=set(YIELD_TO):return None
 name=(DB.resource_observation_identity(rid) or {}).get('tpu_name')
 return all(training_live(h) and training_target(h)!=name for h in holders)
def peers(w):
 """Other unretired halves of the same split slice (they share w's claim)."""
 return [o for o in state['workers'].values() if o is not w and not o.get('retired') and o['claim']['claim_token']==w['claim']['claim_token']]
def source(ck):return json.loads((P/'sources'/f'{ck}.json').read_text())
def key(ck,dataset,start):return f'{ck}/{dataset}/{start:03d}'
def tasks():
 for ck in CKPTS:
  for ds in CKPT_KEYS[ck]:
   for start in range(0,QUESTIONS,UNIT):yield dict(ck=ck,dataset=ds,start=start,key=key(ck,ds,start))
def results_dir(t):return P/'results'/t['ck']/t['dataset']
def result_ref_path(t):return results_dir(t)/f"q{t['start']:03d}.ref.json"
def result_done(t):return result_ref_path(t).exists()
def pending():
 held={k for w in state['workers'].values() if w.get('assignment') for k in w['assignment'].get('keys',[w['assignment']['key']])}
 taken=COORD.taken_elsewhere(E)   # the us-east5 helper's completed and leased questions (user 2026-10-20)
 return [t for t in tasks() if not result_done(t) and t['key'] not in held and t['key'] not in taken]
def validate_result_ref(job,ref):
 assert ref['lease']==job['lease'] and ref['dataset']==job['dataset'] and ref['start']==job['start'] and ref['checkpoint_label']==job['ck'] and ref['size']==job['size']
 assert ref['uri']=='gs://'+ref['bucket']+'/'+ref['object'] and ref['bucket']=='rebecca_europe_west4' and ref['bucket_region']=='europe-west4'
 mh=manifest_hash();assert ref['manifest_hash']==mh
 assert ref['object'].startswith(f"afterpretraining/evaluations/{E}/{mh[:16]}/shards/{job['ck']}/{job['dataset']}/q{job['start']:03d}/") and ref['object'].endswith('.npz')
 assert int(ref['generation'])>0 and int(ref['bytes'])>0 and len(ref['sha256'])==64
 subset=json.loads((P/'manifest'/'subset.json').read_text());base=job['dataset'].replace('_rl','')
 assert ref['indexes']==subset[base]['indices'][job['start']:job['start']+job['size']]
 assert int(ref['rows_count'])==len(ref['indexes'])*SAMPLES==len(ref['rows_summary']) and ref['samples_per_question']==SAMPLES
 assert ref['max_new_tokens']==6144 and ref['stop_token_ids']==[1,106] and ref['temperature']==1.0 and len(ref['protocol_hash'])==64
 for k in ['correct','truncated','extraction_failures']:assert 0<=int(ref[k])<=int(ref['rows_count'])
 return ref
def mark_covered(job,ref):
 for k in job.get('keys',[job['key']])[1:]:
  ck,ds,start=k.split('/');t=dict(ck=ck,dataset=ds,start=int(start),key=k)
  atomic(result_ref_path(t),dict(covered_by=job['key'],lease=job['lease'],indexes=[],rows_count=0,correct=0,truncated=0,extraction_failures=0,tokens=0,manifest_hash=ref['manifest_hash'],protocol_hash=ref['protocol_hash'],start=t['start']))
def collect(w,x):
 job=w.get('assignment');ref=x.get('result-ref.json')
 if (x.get('patch-verification.json') or {}).get('manifest_hash')==manifest_hash():   # keep each topology's own greedy patch check
  state.setdefault('patch_verification_by_accelerator',{}).setdefault(w['accelerator'],x['patch-verification.json'])
 if (x.get('patch-verification.json') or {}).get('manifest_hash')==manifest_hash() and not state.get('patch_verification'):
  state['patch_verification']=x['patch-verification.json'];atomic(P/'patch-verification.json',x['patch-verification.json'])
 if ref and job and ref.get('lease')==job['lease'] and ref.get('rows_count') is not None:
  ref=validate_result_ref(job,ref);atomic(result_ref_path(job),ref);mark_covered(job,ref)
  state.setdefault('validated_accelerators',{}).setdefault(w['accelerator'],dict(at=time.time(),session=w['session'],key=job['key']))
  bid=str(w['node']['id']);state.setdefault('instance_retries',{}).setdefault(bid,{})['failures_without_progress']=0
  w['completed']=w.get('completed',0)+len(ref['indexes']);w['samples']=w.get('samples',0)+int(ref['rows_count']);w['last_progress_at']=ref['completed_at'];w['wandb_url']=ref.get('wandb_url',w.get('wandb_url'));w['ack_pending']=job['lease'];w['assignment']=None
  state['last_progress']=dict(at=ref['completed_at'],key=job['key'],uri=ref['uri'],tokens=ref['tokens'],sampling_sanity=ref['sampling_sanity'],session=w['session']);save()
 if w.get('ack_pending'):
  rpc(w,'ack',lease=w['ack_pending']);w.pop('ack_pending');save()

def stage_hosts(n):
 """Restore the pinned evaluator runtime from the europe-west4 bundle on the host (Europe bucket -> Europe TPU; nothing crosses
 regions), then push the narrow remote agent and the W&B login. Same runtime as the us-east5 run (MaxText cc79eb8 + cache fix;
 the worker re-verifies the pinned file hashes)."""
 import netrc
 assert zone(n)=='europe-west4-a'
 auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
 netrc_code="import pathlib,netrc,json,sys,os;q=json.load(sys.stdin);p=pathlib.Path('/home/rebecca/.netrc');a=netrc.netrc(str(p)).authenticators('api.wandb.ai') if p.exists() else None;assert not a or a[2]==q['password'];\nif not p.exists():\n fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\\n login '+q['login']+'\\n password '+q['password']+'\\n')"
 receipt=json.loads((P/'runtime-bundle.json').read_text());assert receipt['bucket_region'].upper()=='EUROPE-WEST4'
 for worker in range(len(n.get('networkEndpoints',[]))):
  have=remote(n,'test -x '+RT+'/venv/bin/python -a -d '+str(S/'tokenizer')+' -a -f '+str(S/'tracked_entry.py')+' -a -d '+str(S/'scoring-deps')+' && echo yes || echo no',worker=worker).strip()=='yes'
  if not have:remote(n,'python3 -c '+shlex.quote((P/'restore_runtime.py').read_text()),receipt,timeout=1800,worker=worker)
  code="import pathlib,json,sys; q=json.load(sys.stdin);p=pathlib.Path("+repr(str(P))+ ");p.mkdir(exist_ok=True);(p/'remote_agent.py').write_text(q['code'])"
  remote(n,'python3 -c '+shlex.quote(code),dict(code=(P/'remote_agent.py').read_text()),worker=worker)
  remote(n,'python3 -c '+shlex.quote(netrc_code),dict(login=auth[0],password=auth[2]),worker=worker)
  remote(n,"JAX_PLATFORMS=cpu "+RT+"/venv/bin/python -c "+shlex.quote("import pathlib,sys,json;sys.path.insert(0,'"+RT+"/maxtext/src');from maxtext.inference.offline_engine import OfflineEngine;pathlib.Path('"+str(P/'runtime-staged.json')+"').write_text(json.dumps(dict(ok=True)))"),timeout=300,worker=worker)

def layout(acc):
 z,hosts,local=PLACEMENTS[acc];parts=SPLIT.get(acc,1);hosts//=parts;devices=hosts*local   # per independent process group
 ep,tp=EP_TP.get(acc,(4,2));fsdp=devices//(ep*tp)
 if acc in PDBS_LADDER:pdbs=PDBS_LADDER[acc][min(state.setdefault('pdbs_level',{}).get(acc,0),len(PDBS_LADDER[acc])-1)]
 else:pdbs=PDBS.get(acc,1.0)
 batch=int(pdbs*devices)
 # A decode batch below SAMPLES (v6e-64 parts: 4) is fine: the runner refills freed slots from the question's 8 items.
 assert fsdp*ep*tp==devices and batch==pdbs*devices and batch%(fsdp*ep)==0 and (batch%SAMPLES==0 or SAMPLES%batch==0),(acc,pdbs,ep,tp)
 # v5p-16 ladder: shard = one decode batch (batch/8 questions). Others: 2 x decode batch rows so freed slots are refilled.
 questions=batch//SAMPLES if acc in PDBS_LADDER else max(UNIT,2*batch//SAMPLES)
 return dict(hosts=hosts,local=local,devices=devices,ep=ep,tp=tp,fsdp=fsdp,pdbs=pdbs,batch=batch,job_questions=questions,parts=parts)

def split_env(n,workers,local):
 """libtpu settings that make `workers` (consecutive hosts of one v6e slice) an independent process group of their own."""
 if len(workers)==1:   # one host = its 2x2 chip block as an independent single-process slice (probed on the v6e-64, 2026-10-15)
  assert local==4,local
  return [dict(TPU_PROCESS_BOUNDS='1,1,1',TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1',TPU_PROCESS_PORT='8476',TPU_VISIBLE_CHIPS='0,1,2,3',
               TPU_PROCESS_ADDRESSES='127.0.0.1:8476',CLOUD_TPU_TASK_ID='0')]
 ips=[n['networkEndpoints'][i]['ipAddress'] for i in workers]
 assert local==4 and len(ips)==4,(local,ips)   # 2x2 chips per v6e host; four hosts form a 4x4 half of the 4x8 v6e-32
 return [dict(TPU_PROCESS_BOUNDS='2,2,1',TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1',TPU_PROCESS_PORT='8476',TPU_VISIBLE_CHIPS='0,1,2,3',
              TPU_PROCESS_ADDRESSES=','.join(ip+':8476' for ip in ips),CLOUD_TPU_TASK_ID=str(k)) for k in range(len(ips))]

def push_agent(n,worker):
 code="import pathlib,json,sys; q=json.load(sys.stdin);p=pathlib.Path("+repr(str(P))+ ");p.mkdir(exist_ok=True);(p/'remote_agent.py').write_text(q['code'])"
 remote(n,'python3 -c '+shlex.quote(code),dict(code=(P/'remote_agent.py').read_text()),worker=worker)

def headroom_for(acc):
 """The 85% HBM guard only chooses among larger batches. At the minimum batch of a topology (the last ladder step, or any
 accelerator without a ladder: one question x 8 samples) it is a recorded warning (the worker still writes the peak fraction
 into memory.json and every shard ref); a real RESOURCE_EXHAUSTED still fails the attempt. 2026-10-09 20:33 UTC: the v6e-8
 at decode batch 8 peaked at 0.869 and exited although no lower step exists."""
 if acc in PDBS_LADDER and state.setdefault('pdbs_level',{}).get(acc,0)<len(PDBS_LADDER[acc])-1:return HEADROOM
 return 1e9   # worker compares fraction > hbm_headroom, so this never triggers; the worker code (manifest-hashed) is unchanged

def launch(n,rid,ck,parts=None):
 acc=n['acceleratorType'].split('/')[-1];L=layout(acc);z=PLACEMENTS[acc][0]
 assert zone(n)==z and len(n.get('networkEndpoints',[]))==L['hosts']*L['parts']
 identity=STORE.resolve_resources([rid]).get(rid)
 if not identity or identity['tpu_name']!=tpu_name(n):return
 src=source(ck);assert src['region']=='europe-west4' and src['bucket']=='rebecca_europe_west4' and zone(n).rsplit('-',1)[0]==src['region'],'Checkpoint must be read in its own region'
 MANIFEST=manifest_path();mh=manifest_hash();manifest=json.loads(MANIFEST.read_text())
 assert manifest['code']['worker_sha256']==sha(P/'worker.py') and manifest['code']['behavior_sampling_sha256']==sha(P/'behavior_sampling.py')
 files={'evaluate.py':(P/'worker.py').read_text(),'behavior_sampling.py':(P/'behavior_sampling.py').read_text(),'protocol-manifest.json':MANIFEST.read_text(),'subset.json':(P/'manifest'/'subset.json').read_text(),'checkpoint-source.json':json.dumps(src)}
 # Parts of a split slice share one claim: reuse the live parts' claim when adding parts to a running slice.
 c=next((o['claim'] for o in state['workers'].values() if not o.get('retired') and o.get('partition') and str(o['node']['id'])==str(n['id'])),None)
 for part in (range(L['parts']) if parts is None else parts):
  # Split slices: each part is its own session and process group (hosts part*hosts .. part*hosts+hosts-1).
  workers=list(range(part*L['hosts'],(part+1)*L['hosts']));envs=split_env(n,workers,L['local']) if L['parts']>1 else [None]*len(workers)
  if L['parts']>1:
   for worker in workers:push_agent(n,worker)   # the split launch needs the agent that applies tpu_env
  session=uuid.uuid4().hex[:16];w=dict(node=n,session=session,ck=ck,resource_id=rid,assignment=None,accelerator=acc,workers=workers)
  if L['parts']>1:w['partition']=dict(index=part,of=L['parts'],workers=workers)
  if L['hosts']>1:w['mode']='multihost'
  # Jobman allows one whole-TPU claim per resource (and no partition claims beside this experiment's other placements), so
  # the halves of a split slice share one claim: it is released (ABSENT/SUCCEEDED) only when no half is left (peers()).
  if c is None:shard='worker-'+session;DB.register_experiment_shards(E,[shard]);c=STORE.claim(E,shard,rid,expected_identity=identity)
  w['claim']=c
  root=P/'workers'/session
  task=dict(session=session,checkpoint_label=ck,checkpoint=src['load_parameters_path'],checkpoint_tree_prefix=src.get('checkpoint_tree_prefix'),restore_overrides=src.get('restore_overrides',[]),datasets=list(CKPT_KEYS[ck]),
            total=QUESTIONS*len(CKPT_KEYS[ck]),manifest_hash=mh,wandb_id=f"behavior-{ck}-{acc}-{session}",zone=zone(n),region='europe-west4',process_count=L['hosts'],device_count=L['devices'],local_device_count=L['local'],accelerator=acc,
            ici_fsdp_parallelism=L['fsdp'],ici_expert_parallelism=L['ep'],ici_tensor_parallelism=L['tp'],per_device_batch_size=L['pdbs'],decode_batch=L['batch'],unit_questions=UNIT,job_questions=L['job_questions'],
            verify_patch=not (state.get('patch_verification') or {}).get('identical_greedy_tokens') or (acc in UNVALIDATED_SPLIT and acc not in (state.get('validated_accelerators') or {})),hbm_headroom=headroom_for(acc),hbm_headroom_policy=('enforce' if headroom_for(acc)<=1 else 'warn-only at the minimum batch for this topology'))
  if L['parts']>1:task['partition']=w['partition']
  w['task']=task;w['started_at']=time.time();state['workers'][session]=w;save()
  receipts=[]
  for k,worker in enumerate(workers):
   extra=dict(tpu_env=envs[k]) if envs[k] else {}
   r=rpc_one(w,'launch',worker=worker,files=files,task=task,tpu=tpu_name(n),run_id=c['run_id'],experiment=E,worker_index=k,devices_expected=L['local'],**extra)
   assert not envs[k] or r.get('tpu_env')==envs[k],('remote agent did not apply the split TPU environment',r)
   receipts.append(r)
  w.update(dict(root=str(root),host_receipts=receipts,unit='gemma-minishard-'+session));save();STORE.observe(c['claim_token'],'RUNNING',detail=json.dumps(dict(phase='LOADING_CHECKPOINT',root=str(root),accelerator=acc,hosts=L['hosts'],workers=workers,progress_path=str(root/'progress.json'),log_path=str(root/'eval.log'),status_path=str(root/'worker.status.json'))))

def aggregate():
 totals={}
 for ck in CKPTS:
  for ds in CKPT_KEYS[ck]:
   seen=set();refs=[];agg=dict(correct=0,truncated=0,extraction_failures=0,tokens=0,samples=0);perq={}
   for t in tasks():
    if t['ck']!=ck or t['dataset']!=ds:continue
    rf=result_ref_path(t)
    if rf.exists():
     ref=json.loads(rf.read_text())
     if ref.get('covered_by'):continue
     assert not seen.intersection(ref['indexes']);seen.update(ref['indexes']);refs.append(ref)
     for k in ['correct','truncated','extraction_failures','tokens']:agg[k]+=int(ref[k])
     agg['samples']+=int(ref['rows_count'])
     for r in ref['rows_summary']:perq.setdefault(r['index'],[]).append(r['correct'])
   totals[f'{ck}/{ds}']=dict(completed_questions=len(seen),total_questions=QUESTIONS,**agg,mean_sample_accuracy=(agg['correct']/agg['samples'] if agg['samples'] else None),pass_at_8=(sum(any(v) for v in perq.values())/len(perq) if perq else None))
   if len(seen)==QUESTIONS:
    dest=P/'results'/ck/ds
    if not (dest/'summary.json').exists():
     out=dest/'result-refs.json';tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(sorted(refs,key=lambda r:r['start']),indent=2)+'\n');tmp.replace(out)
     hashes=sorted({r['protocol_hash'] for r in refs})
     atomic(dest/'summary.json',dict(totals[f'{ck}/{ds}'],checkpoint_label=ck,dataset_key=ds,samples_per_question=SAMPLES,temperature=1.0,shots=0,max_new_tokens=6144,manifest_hash=manifest_hash(),protocol_hashes=hashes,result_refs_manifest=str(out),result_refs_sha256=sha(out),completed_at=time.time()))
 atomic(P/'summary.json',dict(updated_at=time.time(),manifest_hash=manifest_hash(),results=totals))
 done=COORD.all_covered(QUESTIONS)
 if done:COORD.write_combined(QUESTIONS,P/'results'/'combined')   # review 2026-10-20: one combined manifest + summary over both sites
 return done   # this run's and the us-east5 helper's completed questions cover all 1,119

TRUSTED=set()
def trust(n):
 if str(n['id']) in TRUSTED:return
 subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu_name(n),'--project=vision-mix','--zone='+zone(n),'--worker=all','--ssh-key-file=/home/rebecca/.ssh/google_compute_engine','--quiet','--command=true'],capture_output=True,text=True,check=True,timeout=180)
 TRUSTED.add(str(n['id']))
def idle_proof(n,local,hosts=None):
 trust(n)
 probe="import glob,subprocess,json;d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);print(json.dumps(dict(idle=len(d)==%d and p.returncode==1 and not p.stdout and not p.stderr,devices=len(d))))"%local
 return [json.loads(remote(n,'python3 -c '+shlex.quote(probe),worker=worker)) for worker in (range(len(n.get('networkEndpoints',[]))) if hosts is None else hosts)]

def choose_ck(avail):
 """Highest-priority checkpoint with pending unheld work."""
 for ck in CKPTS:
  if any(t['ck']==ck for t in avail):return ck
 return None

def main():
 global state
 lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=json.loads((P/'state.json').read_text()) if (P/'state.json').exists() else dict(workers={},capacity_errors={})
 prune_capacity_errors()
 state['controller']=dict(code_sha=sha(Path(__file__)),worker_sha=sha(P/'worker.py'),behavior_sampling_sha=sha(P/'behavior_sampling.py'),manifest_hash=manifest_hash(),started_at=time.time(),pid=__import__('os').getpid());save()
 lastcloud=0;nodes=[];rids={}
 while True:
  try:
   if time.time()-lastcloud>120:nodes=cloud();rids=resource_ids();lastcloud=time.time();prune_capacity_errors(nodes or None);state['cloud_observed_at']=lastcloud;state['cloud_nodes']={tpu_name(n):dict(state=n.get('state'),accelerator=n.get('acceleratorType'),id=str(n.get('id'))) for n in nodes if n.get('acceleratorType','').split('/')[-1] in PLACEMENTS}
   for sid,w in list(state['workers'].items()):
    if w.get('retired'):continue
    # A claim Jobman already fenced (LOST) can no longer be observed: retire the entry and release its lease to the queue
    # (collected shards are kept). 2026-10-09: the v6e-8 entry stayed un-retired with 'external claim was completed or
    # superseded' and kept its 026-027 lease and the v6e-8 topology slot.
    try:claim_row=next((r for r in STORE.rows(E) if r['run_id']==w['claim']['run_id']),None)
    except Exception:claim_row=None
    if claim_row is not None and claim_row['state']=='LOST':
     w['released_assignment']=w.get('assignment');w['assignment']=None;w['retired']=True;w['retired_reason']='claim LOST (fenced); lease released';w['retired_at']=time.time();save();continue
    try:
     # Gone = not listed, or listed as PREEMPTED/TERMINATED (a spot slice stays listed until its queue replaces it).
     if not any(str(n.get('id'))==str(w['node']['id']) and n.get('state') not in ('PREEMPTED','TERMINATED') for n in nodes):
      check=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',tpu_name(w['node']),'--project=vision-mix','--zone='+zone(w['node']),'--format=json'],capture_output=True,text=True,timeout=40)
      gone=(check.returncode and 'NOT_FOUND' in check.stderr) or (not check.returncode and (str(json.loads(check.stdout).get('id'))!=str(w['node']['id']) or json.loads(check.stdout).get('state') in ('PREEMPTED','TERMINATED')))
      if gone:
       if peers(w):w['retired']=True;w['assignment']=None;w['preempted']=True;w['preemption_reason']='Exact Cloud TPU instance gone (peer holds the claim)';save();continue
       existing=next(r for r in STORE.rows() if r['run_id']==w['claim']['run_id'])
       if existing['state']=='LOST':
        w['retired']=True;w['assignment']=None;save();continue
       row=STORE.observe(w['claim']['claim_token'],'ABSENT',detail='Exact Cloud TPU instance gone after worker preemption; committed shards preserved')
       if row['state']=='LOST':
        w['retired']=True;w['assignment']=None;w['preempted']=True;w['preemption_reason']='Exact Cloud TPU instance gone'
       save();continue
     if not w.get('yielding') and yield_slot(w['resource_id']) is False:
      # User 2026-10-10: the training run that holds this slot needs it; stop here (completed shards are kept; the
      # in-flight question returns to the queue) and release the claim. Not an evaluator failure.
      for i in w['workers']:
       try:remote(w['node'],'sudo -n systemctl stop gemma-minishard-'+w['session'],timeout=60,worker=i)
       except Exception:pass
      w['yielding']=True;w['yielded_at']=time.time();w['released_assignment']=w.get('assignment');w['assignment']=None;save()
     x=rpc(w,'poll')
     if not w.get('yielding'):collect(w,x)
     w['observed_at']=time.time();w['progress']=x.get('progress.json')
     if (x.get('wandb.json') or {}).get('url'):w['wandb_url']=x['wandb.json']['url']   # verified run URL written by the coordinator process
     if w.get('mode')=='multihost' and x['active'] and any(i.get('ok') and not i['value'].get('active') for i in x.get('workers',[])):
      for i in w['workers']:
       try:remote(w['node'],'sudo -n systemctl stop gemma-minishard-'+w['session'],timeout=60,worker=i)
       except Exception:pass
      w['partial_failure_stopped_at']=time.time();x['active']=False
     elif not x['active'] and not w.get('draining') and not w.get('yielding'):
      # 2026-10-15: one 'inactive' answer from systemctl was a false negative; the running v6e-64 part was retired and its process
      # kept the host's chips. Re-poll once; if still inactive, stop the unit on its hosts so no orphan holds the chips.
      time.sleep(5);x2=rpc(w,'poll')
      if x2['active']:x=x2;w['inactive_false_alarm_at']=time.time()
      else:
       x=x2
       for i in w['workers']:
        try:remote(w['node'],'sudo -n systemctl stop gemma-minishard-'+w['session'],timeout=60,worker=i)
        except Exception:pass
     if not x['active']:
      if w.get('draining') and (x.get('progress.json') or {}).get('phase')=='DRAINED':
       receipt=rpc_one(w,'archive',manifest_hash=manifest_hash())
       if peers(w):w['durable']=receipt;w['retired']=True;w['retired_reason']='half drained; claim kept by its peer';w['assignment']=None;save();continue
       STORE.observe(w['claim']['claim_token'],'SUCCEEDED',detail=json.dumps(dict(phase='MINISHARDS_ARCHIVED',completed=w.get('completed',0),**receipt)),output_uri=receipt['uri'],output_checksum=receipt['sha256']);w['durable']=receipt;w['retired']=True;w['assignment']=None;save();continue
      if not w.get('draining') and not w.get('yielding') and not w.get('failure_counted'):
       # A recorded failure never stops the eval (AGENTS.md): count it per TPU instance, keep the diagnosis and relaunch.
       tail=x.get('tail') or ''
       if w.get('accelerator') in OOM_GUARDED and 'RESOURCE_EXHAUSTED' in tail:
        state.setdefault('disabled_accelerators',{})[w['accelerator']]=dict(at=time.time(),session=sid,layout={k:w['task'].get(k) for k in ['ici_fsdp_parallelism','ici_expert_parallelism','ici_tensor_parallelism','per_device_batch_size']},reason='RESOURCE_EXHAUSTED; unvalidated layout not retried unchanged',tail=tail[-600:])
       if w.get('accelerator') in PDBS_LADDER and ('RESOURCE_EXHAUSTED' in tail or 'HBM_HEADROOM_EXCEEDED' in tail):
        lv=state.setdefault('pdbs_level',{});old=lv.get(w['accelerator'],0)
        if old+1<len(PDBS_LADDER[w['accelerator']]):
         lv[w['accelerator']]=old+1
         state.setdefault('layout_history',[]).append(dict(at=time.time(),accelerator=w['accelerator'],session=sid,old_pdbs=PDBS_LADDER[w['accelerator']][old],new_pdbs=PDBS_LADDER[w['accelerator']][old+1],reason=('RESOURCE_EXHAUSTED' if 'RESOURCE_EXHAUSTED' in tail else 'HBM_HEADROOM_EXCEEDED'),tail=tail[-800:]))
       if w.get('accelerator') in UNVALIDATED_SPLIT and w['accelerator'] not in (state.get('validated_accelerators') or {}):
        state.setdefault('disabled_accelerators',{})[w['accelerator']]=dict(at=time.time(),session=sid,partition=w.get('partition'),reason='split topology failed before its first shard; not retried unchanged',tail=tail[-1500:])
       # On an unvalidated split topology the check failure disables only that topology (above), not every launch.
       if 'PATCH VERIFICATION FAILED' in tail and not (w.get('accelerator') in UNVALIDATED_SPLIT and w['accelerator'] not in (state.get('validated_accelerators') or {})):
        state['blocked']=dict(at=time.time(),reason='behavior_sampling patch verification failed; launches stopped until the patch is fixed',session=sid,tail=tail[-1500:])
       budget=state.setdefault('instance_retries',{}).setdefault(str(w['node']['id']),{'failures_without_progress':0});budget['failures_without_progress']+=1;w['failure_counted']=True;w['failure_tail']=tail[-4000:];atomic(P/'failures'/f'{sid}.json',x)
      if peers(w):
       w['retired']=True;w['retired_reason']='half stopped ('+('yielded' if w.get('yielding') else 'failed')+'); claim kept by its peer';w['assignment']=None;save();continue
      row=STORE.observe(w['claim']['claim_token'],'ABSENT',detail=json.dumps(dict(phase='DRAINED' if w.get('draining') else 'YIELDED_TO_TRAINING' if w.get('yielding') else 'FAILED',tail=x.get('tail','')[-1800:])))
      if row['state']=='LOST':w['retired']=True;w['assignment']=None
      save();continue
     if w.get('yielding'):save();continue
     if w.get('assignment') and not x.get('assignment.json'):
      rpc(w,'assign',assignment=w['assignment'])
     if not w.get('assignment') and not w.get('ack_pending') and not w.get('draining'):
      job=None;_alloc=COORD.allocation_lock();_alloc.__enter__()   # review 2026-10-20: select + persist the lease atomically across both sites
      try:
       todo=[t for t in pending() if t['ck']==w['ck']];job=None;want=int(w['task']['job_questions'])
       if todo:
        free={t['key']:t for t in todo}
        for t in todo:
         units=[t];nxt=t['start']+UNIT
         while (nxt-t['start'])<want and nxt<QUESTIONS and key(t['ck'],t['dataset'],nxt) in free:
          units.append(free[key(t['ck'],t['dataset'],nxt)]);nxt+=UNIT
         job=dict(t,size=nxt-t['start'],keys=[u['key'] for u in units],checkpoint_label=t['ck'],lease=uuid.uuid4().hex);break
       if job:w['assignment']=job;state['updated_at']=time.time();save()
      finally:_alloc.__exit__(None,None,None)
      if job:
       rpc(w,'assign',assignment=job)
      else:
       rpc(w,'drain');w['draining']=True;w['drain_reason']='checkpoint complete'
     STORE.observe(w['claim']['claim_token'],'RUNNING',detail=json.dumps(dict(phase=(w.get('progress') or {}).get('phase','STARTING'),root=w.get('root'),log_path=str(P/'workers'/sid/'eval.log'),status_path=str(P/'workers'/sid/'worker.status.json'),progress_path=str(P/'workers'/sid/'progress.json'),progress=w.get('progress'),completed=w.get('completed',0),last_progress_at=w.get('last_progress_at'),wandb_url=w.get('wandb_url'),assignment=w.get('assignment'))))
    except Exception as e:w['observation_error']=str(e)[:1000];w['observation_error_at']=time.time()
    save()
   available=pending();busy={w['node']['name'] for w in state['workers'].values() if not w.get('retired')}
   busy_acc=collections.Counter(w['accelerator'] for w in state['workers'].values() if not w.get('retired'))
   lifecycle=DB.experiment_states().get(E)
   launch_enabled=(lifecycle is None or lifecycle['lifecycle']=='ACTIVE') and not state.get('blocked')
   if available and launch_enabled:
    for n in sorted(nodes,key=lambda n:-len(n.get('networkEndpoints',[]))):
     acc=n.get('acceleratorType','').split('/')[-1]
     if acc not in PLACEMENTS or zone(n)!=PLACEMENTS[acc][0] or acc in (state.get('disabled_accelerators') or {}):continue
     z,hosts,local=PLACEMENTS[acc]
     if n.get('state')!='READY' or n.get('health') not in ('HEALTHY',None) or len(n.get('networkEndpoints',[]))!=hosts:continue
     parts=SPLIT.get(acc,1);want=None;mine=[o for o in state['workers'].values() if not o.get('retired') and o.get('partition') and str(o['node']['id'])==str(n['id'])]
     if parts>1:
      # Split slice: launch the parts that are not running. Unvalidated topology: only the canary (part 0) until it collects a shard.
      live={o['partition']['index'] for o in mine};want=[k for k in range(parts) if k not in live]
      if acc in UNVALIDATED_SPLIT and acc not in (state.get('validated_accelerators') or {}):want=[0] if not live else []
      if not want:continue
     elif n['name'] in busy:continue
     if not mine and busy_acc[acc]>=MAX_PLACEMENTS.get(acc,1):continue   # one active placement per topology (AGENTS.md) unless MAX_PLACEMENTS allows more
     budget=state.setdefault('instance_retries',{}).setdefault(str(n['id']),{'failures_without_progress':0})
     if not retry_permitted(budget,n):continue
     rid=rids.get(tpu_name(n))
     if not rid:state['capacity_errors'][n['name']]=dict(at=time.time(),error='no Jobman resource id for this TPU name');continue
     try:
      if board_holders(rid) and not yield_slot(rid):continue   # other experiments' slots; shared training slots only while that run is live
      hosts_wanted=None if want is None else [h for k in want for h in range(k*(hosts//parts),(k+1)*(hosts//parts))]   # a split slice proves only the hosts it launches on
      proofs=idle_proof(n,local,hosts_wanted);state.setdefault('idle_proofs',{})[n['name']]=dict(at=time.time(),id=str(n['id']),hosts=hosts_wanted,proofs=proofs)
      if not all(x.get('idle') for x in proofs):continue
      # Reconcile stale bookkeeping with exact all-host idle evidence (AGENTS.md: do not block on stale claims).
      shared=bool(board_holders(rid))
      for r in STORE.rows():
       # Never fence a claim on a shared training slot: the training run may be staging with idle chips.
       if not shared and r['resource_id']==rid and r['state'] in ACTIVE_STATES and r['experiment_id']!=E:
        STORE.observe(r['claim_token'],'ABSENT',detail='Exact all-host idle evidence before '+E+' placement on '+tpu_name(n))
      own={o['claim']['claim_token'] for o in mine}   # the live parts' shared claim is this experiment's own
      if any(r['resource_id']==rid and r['state'] in ACTIVE_STATES and r['claim_token'] not in own for r in STORE.rows()):continue
      ident=str(n['id'])+'-'+acc
      if ident not in STAGED:
       if ident not in STAGING:STAGING[ident]=POOL.submit(stage_hosts,n);state.setdefault('staging',{})[n['name']]=dict(at=time.time(),id=str(n['id']));save()
       if not STAGING[ident].done():continue
       try:STAGING.pop(ident).result()
       except Exception:
        budget['failures_without_progress']+=1;save()
        raise
       STAGED.add(ident)
      ck=choose_ck(available)
      if ck:launch(n,rid,ck,want);busy.add(n['name']);busy_acc[acc]+=1
     except Exception as e:state['capacity_errors'][n['name']]=dict(at=time.time(),error=str(e)[:1200])
   done=aggregate();state['updated_at']=time.time();save()
   if done and all(w.get('retired') for w in state['workers'].values()):DB.set_experiment_lifecycle(E,'COMPLETED',note='All requested behavior-sampling shards collected; '+str(P/'summary.json'));return
  except Exception as e:atomic(P/'controller-error.json',dict(at=time.time(),error=str(e),traceback=traceback.format_exc()))
  time.sleep(15)
if __name__=='__main__':main()
