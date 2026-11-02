
import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
"""GSM8K test + MATH-500 eval of the SFT80-RLVR (beta 0) GRPO checkpoint, step 153.

User 2026-10-04: stop the SFT-80 v5p-32 duplicate and run GSM8K held-out and MATH500 evaluations of the finished run, on the
idle us-east5 v5p TPUs now and on us-east5 v6e-8 TPUs as they become READY.

Dataset keys: gsm8k and math500 use the standard protocol (comparable to SFT step 80 in gemma4-eval-minishards-20260919);
gsm8k_rl and math500_rl are the labeled RL-training-prompt variant (comparable to the fp32 GRPO step-233 RL-prompt evals).
Cloned from gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003 (same evaluator, minishard leases and collection), with a
generic launcher for single-host (v6e-8) and multi-host (v5p-16/32/64) placements in us-east5.
"""
import json,subprocess,sys,time,hashlib,shlex,uuid,fcntl,traceback,concurrent.futures
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_probe import _known_host_aliases
from jobman.board import load_registry,default_registry_path
import yaml
P=Path(__file__).parent;S=Path('/home/rebecca/gemma4-cot6144-eval-20260919')
E='gemma4-sft80-rlvr-step153-eval-20261004'
TRAIN=Path('/home/rebecca/grpo-gsm8k-20260912/sft80-rlvr-beta0-v5p64-20261004')
# 2026-10-05 00:45 UTC: RL-prompt keys first -- Spot TPUs live ~15-20 min and standard-prompt shards (6144-token loops) rarely finish;
# ~300-token RL-prompt shards complete within a TPU's life. Order only; every key's protocol is unchanged.
DATASETS=['gsm8k_rl','math500_rl','gsm8k','math500'];COUNT={'gsm8k':1319,'math500':500,'gsm8k_rl':1319,'math500_rl':500}
DB=Database();STORE=ExternalRuns(DB)
RT='/home/rebecca/gemma4-cot6144-eval-runtime';state={}
# Placement policy (user 2026-10-04): us-east5 only (checkpoint region); v5p in us-east5-a, v6e-8 in us-east5-b; rebecca TPUs only.
PLACEMENTS={'v5p-64':('us-east5-a',8,4),'v5p-32':('us-east5-a',4,4),'v5p-16':('us-east5-a',2,4),'v6e-8':('us-east5-b',1,8),
            'v6e-16':('us-east5-b',4,4),'v6e-32':('us-east5-b',8,4)}   # v6e-16/32 added by the user 2026-10-04 23:00 UTC
# Decode batch = per_device_batch_size x devices, and the KV cache is sharded on tensor only, so on v6e (32 GB/chip) a larger
# slice must not raise the batch: v6e-32 with batch 32 OOMed at init_decode_state (2026-09-23), and the batch must be a multiple
# of fsdp*ep (batch 8 failed on a 32-device mesh, fp32 eval 2026-10-03). v6e-16: batch 8 (same cache/chip as v6e-8).
# v6e-32: batch 16 is the only candidate and is unvalidated; a RESOURCE_EXHAUSTED failure disables v6e-32 for this eval.
PDBS={'v6e-16':0.5,'v6e-32':0.25}
# 2026-10-05 00:12 UTC: v6e-32 at ep4/tp2/fsdp4 with batch 16 OOMed at init_decode_state (2.3M free). User chose ep=8, tp=4, fsdp=1:
# the KV cache (sharded on tensor only) is split over 4 chips and batch 8 is a multiple of fsdp*ep=8. Unvalidated (2 KV heads < tp 4).
EP_TP={'v6e-32':(8,4)}
OOM_GUARDED={'v6e-32'}
GUARD_ANY_FAILURE={'v6e-32'}   # an unvalidated layout: any failure disables it instead of retrying the same deterministic error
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
 """Keep only this user's live capacity errors (stale entries expire after the TTL or when the TPU is gone)."""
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
def rpc_one(w,op,worker=0,**kw):return json.loads(remote(w['node'],RT+'/venv/bin/python '+str(P/'remote_agent.py'),dict(op=op,session=w['session'],**kw),timeout=240 if op=='archive' else 45,worker=worker))
def merge_polls(items):
 live=[x for x in items if x.get('ok')]
 if not live:raise RuntimeError('All worker observations unavailable; do not classify SSH failure as evaluator exit: '+'; '.join(x.get('error','') for x in items))
 vals=[x['value'] for x in live];out=dict(vals[0]);out['active']=any(v.get('active') for v in vals);out['tail']='\n'.join((v.get('tail') or '')[-1200:] for v in vals if v.get('tail'))
 for name in ['result-ref.json','result.json','wandb.json']:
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
 """Jobman resource id for each current TPU name in the allowed zones/accelerators."""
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
def training_complete():
 """The step-153 checkpoint is committed (training controller's direct metadata read) and training is no longer placed."""
 try:
  c=json.loads((TRAIN/'completion.json').read_text());s=json.loads((TRAIN/'controller-state.json').read_text())
 except FileNotFoundError:return False
 # 2026-10-05: a reboot restarted the (completed) training unit, which overwrote its phase with CONTROLLER_ERROR and closed this
 # gate for hours. Also accept the Jobman lifecycle COMPLETED, with completion.json matching the pinned checkpoint metadata.
 src=json.loads((P/'sources'/'153.json').read_text())
 if not (c.get('uri','').rstrip('/').endswith('/actor/153') and c.get('metadata_sha256')==src['metadata_sha256']):return False
 lc=DB.experiment_states().get(src['experiment_id'])
 return s.get('phase')=='TRAINING_COMPLETE' or (lc is not None and lc['lifecycle']=='COMPLETED')
STEP_TRAIN={73:Path('/home/rebecca/grpo-gsm8k-20260912/sft160-rlvr-beta0-v5p32-20261003')}
def step_committed(step):
 """Step 153 keeps its original gate; other steps need their training completion.json to match the pinned source."""
 if step==153:return training_complete()
 if step==233:   # RL-Zero: trained to completion in us-central1 (2026-10-03); the us-east5 copy is crc32c-verified
  return 'crc32c identical' in json.loads((P/'sources'/'233.json').read_text()).get('copy',{}).get('verified','')
 try:c=json.loads((STEP_TRAIN[step]/'completion.json').read_text())
 except (KeyError,FileNotFoundError):return False
 src=json.loads((P/'sources'/f'{step}.json').read_text())
 return c.get('uri','').rstrip('/').endswith(f'/actor/{step}') and c.get('metadata_sha256')==src['metadata_sha256'] and c.get('optimizer_step')==step
def validate_result_ref(job,ref):
 assert ref['lease']==job['lease'] and ref['dataset']==job['dataset'] and ref['start']==job['start']
 assert ref['uri'].startswith('gs://')
 bucket_name,object_name=ref['uri'][5:].split('/',1)
 assert bucket_name==ref['bucket'] and object_name==ref['object']
 region=ref['bucket_region'];assert region=='us-east5' and bucket_name=='rebecca_east5'
 assert object_name.startswith(f"afterpretraining/evaluations/{E}/shards/step-{job['step']}/{job['dataset']}/batch-{job['start']:04d}/")
 assert int(ref['generation'])>0 and int(ref['bytes'])>0
 assert isinstance(ref['sha256'],str) and len(ref['sha256'])==64 and all(c in '0123456789abcdef' for c in ref['sha256'])
 count=COUNT[job['dataset']]
 expected=list(range(job['start'],job_end(job)))
 assert ref['indexes']==expected and int(ref['rows_count'])==len(expected)
 assert ref['checkpoint_step']==job['step'] and ref['max_new_tokens']==6144 and ref['stop_token_ids']==[1,106]
 assert isinstance(ref['protocol_hash'],str) and len(ref['protocol_hash'])==64
 for k in ['correct','truncated','extraction_failures']:
  assert 0<=int(ref[k])<=len(expected)
 return ref

def validate_result(job,result):
 assert result['lease']==job['lease'] and result['dataset']==job['dataset'] and result['start']==job['start']
 count=COUNT[job['dataset']]
 assert [r['index'] for r in result['rows']]==list(range(job['start'],job_end(job)))
 protocol=result['protocol'];assert all(r['protocol_hash']==protocol['protocol_hash'] for r in result['rows'])
 h=protocol['protocol_hash'];v=dict(protocol);v.pop('protocol_hash');assert hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()==h
 assert protocol['checkpoint_step']==job['step'] and protocol['shots']==0 and protocol['max_new_tokens']==6144 and protocol['stop_token_ids']==[1,106]
 assert protocol['dataset_key']==job['dataset']
 assert protocol['attention_sha256']=='878112cdc61dccc34ce335c2970922ae3927936e1d72d23950c63815b8b95477'
 assert protocol['attention_op_sha256']=='20f7af8bf740febfbc854588aaff7acb6588d97aba6fbe97d652b76f95b1be00'
# User 2026-10-06: three-way comparison on the RL-training prompt only (step 73 RL-prompt keys).
# User 2026-10-16: "all analyses should have all checkpoints": step 73 also runs the std keys, and RL-Zero step 233 (sources/233.json,
# the verified us-east5 copy) runs the std keys (its RL-prompt eval exists from the us-central1 run). v5p slots assigned to the
# tier-2 scoring experiment stay with it until it completes (board_holders); idle unassigned slots may be used earlier.
STEPS=[153,73,233]
STEP_DATASETS={153:DATASETS,73:['gsm8k_rl','math500_rl','gsm8k','math500'],233:['gsm8k','math500']}
def tier(dataset):return 0 if dataset.endswith('_rl') else 1
def step_region(step):return json.loads((P/'sources'/f'{step}.json').read_text())['region']
def key(step,dataset,start):return f'{step}/{dataset}/{start:04d}'
# 16-question minishards: fills the 8-32 decode slots of v6e-8..v5p-64, while a looping 6144-token sample (seen with the
# standard prompt on GRPO checkpoints) delays only its own shard.
SHARD_RULES=[[0, 16]]
# User 2026-10-04 22:00 UTC: the v5p-64 (32 decode slots) takes two adjacent 16-question units per job; others take one.
JOB_SIZE={'v5p-64':32}
def job_size(acc):return JOB_SIZE.get(acc,SHARD_RULES[0][1])
def job_end(job):return min(job['start']+int(job.get('size') or shard_size(job['start'])),COUNT[job['dataset']])
def shard_size(start):return [size for first,size in SHARD_RULES if first<=start][-1]
def shard_starts(total):
 out=[];s=0
 while s<total:out.append(s);s+=shard_size(s)
 return out
def tasks():
 # Priority: every RL-prompt key of every step before any standard-prompt key; within a tier, DATASETS then STEPS order.
 for dataset in sorted(DATASETS,key=lambda d:(tier(d),DATASETS.index(d))):
  for step in STEPS:
   if dataset not in STEP_DATASETS[step]:continue
   for start in shard_starts(COUNT[dataset]):yield dict(step=step,dataset=dataset,start=start,key=key(step,dataset,start))
def results_path(t):return P/'results'/str(t['step'])/t['dataset']/f"batch-{t['start']:04d}.json"
def result_ref_path(t):return results_path(t).with_suffix('.ref.json')
def result_done(t):return results_path(t).exists() or result_ref_path(t).exists()
def pending():
 held={k for w in state['workers'].values() if w.get('assignment') for k in w['assignment'].get('keys',[w['assignment']['key']])}
 return [t for t in tasks() if not result_done(t) and t['key'] not in held]
def mark_covered(job,protocol_hash):
 """A multi-unit job's result is stored under its first unit; later units get an empty stub so nothing is counted twice."""
 for k in job.get('keys',[job['key']])[1:]:
  step,ds,start=k.split('/')
  t=dict(step=int(step),dataset=ds,start=int(start),key=k)
  atomic(result_ref_path(t),dict(covered_by=job['key'],lease=job['lease'],indexes=[],rows_count=0,correct=0,truncated=0,extraction_failures=0,protocol_hash=protocol_hash,start=t['start']))
def collect(w,x):
 job=w.get('assignment');ref=x.get('result-ref.json');result=None
 if ref and job and ref.get('lease')==job['lease'] and ref.get('rows_count') is not None:
  ref=validate_result_ref(job,ref);out=results_path(job);atomic(result_ref_path(job),ref);mark_covered(job,ref['protocol_hash'])
  state.setdefault('result_refs',{})[job['key']]=ref
  state['failures'][str(job['step'])]=0;state['recovery_failures']=0;state.setdefault('instance_retries',{}).setdefault(str(w['node']['id']),{})['failures_without_progress']=0;w['completed']=w.get('completed',0)+int(ref['rows_count']);w['last_progress_at']=ref['completed_at'];w['wandb_url']=ref.get('wandb_url',w.get('wandb_url'));w['ack_pending']=job['lease'];w['assignment']=None;save()
 elif ref and job and ref.get('lease')==job['lease']:
  atomic(P/'legacy-result-refs'/f"{job['key'].replace('/','_')}-{job['lease']}.json",ref)
  rpc(w,'drain');w['draining']=True;w['drain_reason']='legacy-ref-without-summary';w['ack_pending']=job['lease'];w['assignment']=None;save()
 elif x.get('result.json') and job and x['result.json']['lease']==job['lease']:
  result=x.get('result.json')
 if result and job and result['lease']==job['lease']:
  validate_result(job,result);out=results_path(job)
  protocol_path=out.parent/'protocol.json'
  atomic(out.parent/'protocols'/(result['protocol']['protocol_hash']+'.json'),result['protocol'])
  if not protocol_path.exists():atomic(protocol_path,result['protocol'])
  atomic(out,result);mark_covered(job,result['protocol']['protocol_hash'])
  state['failures'][str(job['step'])]=0;state['recovery_failures']=0;state.setdefault('instance_retries',{}).setdefault(str(w['node']['id']),{})['failures_without_progress']=0;w['completed']=w.get('completed',0)+len(result['rows']);w['last_progress_at']=result['completed_at'];w['wandb_url']=result['wandb_url'];w['ack_pending']=job['lease'];w['assignment']=None;save()
 if w.get('ack_pending'):
  rpc(w,'ack',lease=w['ack_pending']);w.pop('ack_pending');save()

def stage_hosts(n):
 """Stage the pinned us-east5 runtime, the narrow remote agent and the W&B login on every host of the TPU."""
 from east_stage import stage as stage_east
 import netrc
 auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
 netrc_code="import pathlib,netrc,json,sys,os;q=json.load(sys.stdin);p=pathlib.Path('/home/rebecca/.netrc');a=netrc.netrc(str(p)).authenticators('api.wandb.ai') if p.exists() else None;assert not a or a[2]==q['password'];\nif not p.exists():\n fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\\n login '+q['login']+'\\n password '+q['password']+'\\n')"
 def one(worker):
  def r(node,cmd,data=None,timeout=45,worker=worker):return remote(node,cmd,data=data,timeout=timeout,worker=worker)
  def ss(node,worker=worker):return ssh(node,worker=worker)
  stage_east(n,r,ss)
  code="import pathlib,json,sys; q=json.load(sys.stdin);p=pathlib.Path("+repr(str(P))+ ");p.mkdir(exist_ok=True);(p/'remote_agent.py').write_text(q['code'])"
  remote(n,'python3 -c '+shlex.quote(code),dict(code=(P/'remote_agent.py').read_text()),worker=worker)
  remote(n,'python3 -c '+shlex.quote(netrc_code),dict(login=auth[0],password=auth[2]),worker=worker)
  remote(n,"JAX_PLATFORMS=cpu "+RT+"/venv/bin/python -c "+shlex.quote("import pathlib,sys,json;sys.path.insert(0,'"+RT+"/maxtext/src');from maxtext.inference.offline_engine import OfflineEngine;pathlib.Path('"+str(P/'runtime-staged.json')+"').write_text(json.dumps({'complete':True}))"),timeout=60,worker=worker)
 hosts=len(n.get('networkEndpoints',[]))
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:list(ex.map(one,range(hosts)))

def launch(n,rid,step):
 acc=n['acceleratorType'].split('/')[-1];z,hosts,local=PLACEMENTS[acc];devices=hosts*local
 assert zone(n)==z and len(n.get('networkEndpoints',[]))==hosts
 session=uuid.uuid4().hex[:16];w=dict(node=n,session=session,step=step,resource_id=rid,assignment=None,accelerator=acc,workers=list(range(hosts)))
 if hosts>1:w['mode']='multihost'
 identity=STORE.resolve_resources([rid]).get(rid)
 if not identity or identity['tpu_name']!=tpu_name(n):return
 shard='worker-'+session;DB.register_experiment_shards(E,[shard]);c=STORE.claim(E,shard,rid,expected_identity=identity);w['claim']=c
 root=P/'workers'/session;reference=S
 provenance=json.loads((P/'sources'/f'{step}.json').read_text())
 checkpoint=provenance.get('load_parameters_path') or provenance['checkpoint_dir']+str(step)+'/model_params'   # explicit path for copies (step 233)
 assert zone(n).rsplit('-',1)[0]==provenance['region'],'Checkpoint must be read in its own region'
 # ep=4 x tp=2 per 8 devices; FSDP spans the rest. Decode batch = per_device_batch_size x devices, divisible by fsdp*ep.
 ep,tp=EP_TP.get(acc,(4,2));fsdp=devices//(ep*tp);pdbs=PDBS.get(acc,1.0);batch=int(pdbs*devices);assert fsdp*ep*tp==devices and batch==pdbs*devices and batch%(fsdp*ep)==0,(acc,pdbs,ep,tp)
 task=dict(step=step,checkpoint=checkpoint,datasets=list(STEP_DATASETS[step]),total=sum(COUNT.values()),experiment=provenance['experiment_id'],checkpoint_tree_prefix=provenance['checkpoint_tree_prefix'],reference_evaluator_sha256=sha(reference/'evaluate.py'),wandb_id=f"gemma4-{provenance['branch'].split('-beta0')[0]}-step{step}-eval-{acc}-{session}",zone=zone(n),region=zone(n).rsplit('-',1)[0],process_count=hosts,device_count=devices,local_device_count=local,accelerator=acc,ici_fsdp_parallelism=fsdp,ici_expert_parallelism=ep,ici_tensor_parallelism=tp,per_device_batch_size=pdbs,shard_size=job_size(acc),shard_rules=SHARD_RULES,legacy_end=0)
 files={'evaluate.py':(P/'worker.py').read_text(),'checkpoint-source.json':json.dumps(provenance)}
 w['task']=task;w['started_at']=time.time();state['workers'][session]=w;save()
 receipts=[]
 for worker in range(hosts):
  receipts.append(rpc_one(w,'launch',worker=worker,files=files,task=task,receipts=state.get('receipts'),tpu=tpu_name(n),run_id=c['run_id'],experiment=E,worker_index=worker,devices_expected=local))
 w.update(dict(root=str(root),host_receipts=receipts,unit='gemma-minishard-'+session));save();STORE.observe(c['claim_token'],'RUNNING',detail=json.dumps(dict(phase='LOADING_CHECKPOINT',root=str(root),accelerator=acc,hosts=hosts,progress_path=str(root/'progress.json'),log_path=str(root/'eval.log'),status_path=str(root/'worker.status.json'))))

def aggregate():
 totals={}
 for step in STEPS:
  for ds in STEP_DATASETS[step]:
   ds_tasks=[t for t in tasks() if t['step']==step and t['dataset']==ds];seen=set();local_rows=[];refs=[];correct=truncated=extraction_failures=0
   for t in ds_tasks:
    f=results_path(t);rf=result_ref_path(t)
    if f.exists():
     rows=json.loads(f.read_text())['rows']
     assert not seen.intersection(r['index'] for r in rows)
     seen.update(r['index'] for r in rows);local_rows.extend(rows)
     correct+=sum(r['correct'] for r in rows);truncated+=sum(r['finish_reason']=='length' for r in rows);extraction_failures+=sum(r['extraction_failure'] for r in rows)
    elif rf.exists():
     ref=json.loads(rf.read_text());idx=ref['indexes'];assert not seen.intersection(idx)
     seen.update(idx);refs.append(ref)
     correct+=int(ref['correct']);truncated+=int(ref['truncated']);extraction_failures+=int(ref['extraction_failures'])
   total=COUNT[ds]
   totals[f'{step}/{ds}']=dict(completed=len(seen),total=total,correct=correct,truncated=truncated,extraction_failures=extraction_failures)
   if len(seen)==total:
    dest=P/'results'/str(step)/ds
    if not (dest/'summary.json').exists():
     summary=dict(totals[f'{step}/{ds}'],accuracy=correct/total,checkpoint_step=step,shots=0,max_new_tokens=6144,completed_at=time.time())
     if len(local_rows)==total:
      local_rows.sort(key=lambda r:r['index']);out=dest/'generations.jsonl';tmp=out.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in local_rows));tmp.replace(out)
      protocol=json.loads((dest/'protocol.json').read_text());summary.update(protocol_hash=protocol['protocol_hash'],generations_sha256=sha(out))
     else:
      refs_out=dest/'result-refs.json';tmp=refs_out.with_suffix('.tmp');tmp.write_text(json.dumps(sorted(refs,key=lambda r:r['start']),indent=2)+'\n');tmp.replace(refs_out)
      summary.update(protocol_hash=(refs[0]['protocol_hash'] if refs else None),result_refs_manifest=str(refs_out),result_refs_sha256=sha(refs_out))
     hashes=sorted({r['protocol_hash'] for r in local_rows+refs})
     summary.update(protocol_hash=hashes[0] if len(hashes)==1 else None,protocol_hashes=hashes,protocol_consistency_enforced=False)
     atomic(dest/'summary.json',summary)
 atomic(P/'summary.json',dict(updated_at=time.time(),results=totals))
 return all(x['completed']==x['total'] for x in totals.values())

TRUSTED=set()
def trust(n):
 """Record SSH host keys for every host of a new TPU once (a replacement VM has none; the per-host fallback misses some workers)."""
 if str(n['id']) in TRUSTED:return
 subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu_name(n),'--project=vision-mix','--zone='+zone(n),'--worker=all','--ssh-key-file=/home/rebecca/.ssh/google_compute_engine','--quiet','--command=true'],capture_output=True,text=True,check=True,timeout=180)
 TRUSTED.add(str(n['id']))
def idle_proof(n,local):
 trust(n)
 probe="import glob,subprocess,json;d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);print(json.dumps(dict(idle=len(d)==%d and p.returncode==1 and not p.stdout and not p.stderr,devices=len(d))))"%local
 return [json.loads(remote(n,'python3 -c '+shlex.quote(probe),worker=worker)) for worker in range(len(n.get('networkEndpoints',[])))]

def main():
 global state
 lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=json.loads((P/'state.json').read_text()) if (P/'state.json').exists() else dict(workers={},failures={},capacity_errors={})
 prune_capacity_errors()
 state['controller']=dict(code_sha=sha(Path(__file__)),worker_sha=sha(P/'worker.py'),started_at=time.time());save()
 lastcloud=0;nodes=[];rids={}
 while True:
  try:
   if time.time()-lastcloud>120:nodes=cloud();rids=resource_ids();lastcloud=time.time();prune_capacity_errors(nodes or None)
   for sid,w in list(state['workers'].items()):
    if w.get('retired'):continue
    try:
     if not any(str(n.get('id'))==str(w['node']['id']) for n in nodes):
      check=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',tpu_name(w['node']),'--project=vision-mix','--zone='+zone(w['node']),'--format=json'],capture_output=True,text=True,timeout=40)
      if check.returncode and 'NOT_FOUND' in check.stderr:
       existing=next(r for r in STORE.rows() if r['run_id']==w['claim']['run_id'])
       if existing['state']=='LOST':
        w['retired']=True;w['assignment']=None;save();continue
       row=STORE.observe(w['claim']['claim_token'],'ABSENT',detail='Exact Cloud TPU NOT_FOUND after worker preemption; committed shards preserved')
       if row['state']=='LOST':
        w['retired']=True;w['assignment']=None
        w['preempted']=True;w['preemption_reason']='Exact Cloud TPU NOT_FOUND'
       save();continue
     x=rpc(w,'poll');collect(w,x);w['observed_at']=time.time();w['progress']=x.get('progress.json')
     # A multi-host attempt is dead once any host's unit has exited: stop the peers left hanging in collectives.
     if w.get('mode')=='multihost' and x['active'] and any(i.get('ok') and not i['value'].get('active') for i in x.get('workers',[])):
      for i in w['workers']:
       try:remote(w['node'],'sudo -n systemctl stop gemma-minishard-'+w['session'],timeout=60,worker=i)
       except Exception:pass
      w['partial_failure_stopped_at']=time.time();x['active']=False
     if not x['active']:
      if w.get('draining') and (x.get('progress.json') or {}).get('phase')=='DRAINED':
       receipt=rpc_one(w,'archive');STORE.observe(w['claim']['claim_token'],'SUCCEEDED',detail=json.dumps(dict(phase='MINISHARDS_ARCHIVED',completed=w.get('completed',0),**receipt)),output_uri=receipt['uri'],output_checksum=receipt['sha256']);w['durable']=receipt;w['retired']=True;w['assignment']=None;save();continue
      if not w.get('draining') and not w.get('failure_counted'):
       # A recorded failure never stops the eval (AGENTS.md): count it per TPU instance, keep the diagnosis and relaunch.
       if (w.get('accelerator') in OOM_GUARDED and 'RESOURCE_EXHAUSTED' in (x.get('tail') or '')) or w.get('accelerator') in GUARD_ANY_FAILURE:
        state.setdefault('disabled_accelerators',{})[w['accelerator']]=dict(at=time.time(),session=sid,layout=dict(ep=w['task'].get('ici_expert_parallelism'),tp=w['task'].get('ici_tensor_parallelism'),fsdp=w['task'].get('ici_fsdp_parallelism'),per_device_batch_size=w['task'].get('per_device_batch_size')),reason=('RESOURCE_EXHAUSTED' if 'RESOURCE_EXHAUSTED' in (x.get('tail') or '') else 'worker exited')+'; layout not retried unchanged',tail=(x.get('tail') or '')[-600:])
       budget=state.setdefault('instance_retries',{}).setdefault(str(w['node']['id']),{'failures_without_progress':0});budget['failures_without_progress']+=1;state['failures'][str(w['step'])]=state['failures'].get(str(w['step']),0)+1;w['failure_counted']=True;w['failure_tail']=x.get('tail');atomic(P/'failures'/f'{sid}.json',x)
      # Positive service absence; retain lease until Jobman fences this attempt.
      row=STORE.observe(w['claim']['claim_token'],'ABSENT',detail=json.dumps(dict(phase='DRAINED' if w.get('draining') else 'FAILED',tail=x.get('tail','')[-1800:])))
      if row['state']=='LOST':w['retired']=True;w['assignment']=None
      save();continue
     if w.get('assignment') and not x.get('assignment.json'):
      rpc(w,'assign',assignment=w['assignment'])
     if not w.get('assignment') and not w.get('ack_pending') and not w.get('draining'):
      want=job_size(w.get('accelerator'))
      if int(w['task'].get('shard_size',SHARD_RULES[0][1]))!=want:
       # Launched before the job-size change: finish the current shard, drain, and relaunch with the new worker code.
       rpc(w,'drain');w['draining']=True;w['drain_reason']='job-size-change';save();continue
      allp=pending();todo=[t for t in allp if t['step']==w['step']];job=None
      if allp and todo and min(tier(t['dataset']) for t in allp)<min(tier(t['dataset']) for t in todo):
       # Another step still has RL-prompt work: release this TPU so it is relaunched for that step (user priority 2026-10-06).
       rpc(w,'drain');w['draining']=True;w['drain_reason']='rl-prompt-priority';save();continue
      if want>SHARD_RULES[0][1]:
       free={t['key']:t for t in todo}
       for t in todo:
        units=[t];nxt=t['start']+shard_size(t['start'])
        while sum(min(u['start']+shard_size(u['start']),COUNT[u['dataset']])-u['start'] for u in units)<want and nxt<COUNT[t['dataset']]:
         k=key(t['step'],t['dataset'],nxt)
         if k not in free:break
         units.append(free[k]);nxt+=shard_size(nxt)
        if len(units)>1:
         job=dict(t,size=min(nxt,COUNT[t['dataset']])-t['start'],keys=[u['key'] for u in units],lease=uuid.uuid4().hex);break
      if job is None and todo:job=dict(todo[0],lease=uuid.uuid4().hex)
      if job:
       w['assignment']=job;save();rpc(w,'assign',assignment=job)
      else:
       rpc(w,'drain');w['draining']=True
     STORE.observe(w['claim']['claim_token'],'RUNNING',detail=json.dumps(dict(phase=(w.get('progress') or {}).get('phase','STARTING'),root=w.get('root'),log_path=str(P/'workers'/sid/'eval.log'),status_path=str(P/'workers'/sid/'worker.status.json'),progress_path=str(P/'workers'/sid/'progress.json'),progress=w.get('progress'),completed=w.get('completed',0),last_progress_at=w.get('last_progress_at'),wandb_url=w.get('wandb_url'),assignment=w.get('assignment'))))
    except Exception as e:w['observation_error']=str(e)[:1000]
    save()
   available=pending();busy={w['node']['name'] for w in state['workers'].values() if not w.get('retired')}
   lifecycle=DB.experiment_states().get(E)
   launch_enabled=lifecycle is None or lifecycle['lifecycle']=='ACTIVE'
   committed={step:step_committed(step) for step in STEPS};available=[t for t in available if committed[t['step']]]
   ready=any(committed.values());state['training_gate']=dict(checked_at=time.time(),step153_checkpoint_committed=committed[153],committed={str(k):v for k,v in committed.items()})
   if available and launch_enabled and ready:
    # Larger slices first: they clear the most minishards per hour.
    for n in sorted(nodes,key=lambda n:-len(n.get('networkEndpoints',[]))):
     acc=n.get('acceleratorType','').split('/')[-1]
     if acc not in PLACEMENTS or zone(n)!=PLACEMENTS[acc][0] or acc in (state.get('disabled_accelerators') or {}):continue
     z,hosts,local=PLACEMENTS[acc]
     if n.get('state')!='READY' or n.get('health') not in ('HEALTHY',None) or n['name'] in busy or len(n.get('networkEndpoints',[]))!=hosts:continue
     budget=state.setdefault('instance_retries',{}).setdefault(str(n['id']),{'failures_without_progress':0})
     if not retry_permitted(budget,n):continue
     rid=rids.get(tpu_name(n))
     if not rid:continue
     try:
      if board_holders(rid):continue
      proofs=idle_proof(n,local)
      if not all(x.get('idle') for x in proofs):continue
      # Reconcile stale bookkeeping with exact all-host idle evidence (AGENTS.md: do not block on stale claims).
      for r in STORE.rows():
       if r['resource_id']==rid and r['state'] in ACTIVE_STATES and r['experiment_id']!=E:
        STORE.observe(r['claim_token'],'ABSENT',detail='Exact all-host idle evidence before '+E+' placement on '+tpu_name(n))
      if any(r['resource_id']==rid and r['state'] in ACTIVE_STATES for r in STORE.rows()):continue
      ident=str(n['id'])+'-'+acc
      if ident not in STAGED:
       if ident not in STAGING:STAGING[ident]=POOL.submit(stage_hosts,n);state.setdefault('staging',{})[n['name']]=time.time();save()
       if not STAGING[ident].done():continue
       try:STAGING.pop(ident).result()
       except Exception:
        budget['failures_without_progress']+=1;state['recovery_failures']=budget['failures_without_progress'];save()
        raise
       STAGED.add(ident)
      launch(n,rid,available[0]['step']);busy.add(n['name'])
     except Exception as e:state['capacity_errors'][n['name']]=dict(at=time.time(),error=str(e)[:1200])
   done=aggregate();state['updated_at']=time.time();save()
   if done and all(w.get('retired') for w in state['workers'].values()):DB.set_experiment_lifecycle(E,'COMPLETED',note='All requested evaluation minishards collected; '+str(P/'summary.json'));return
  except Exception as e:atomic(P/'controller-error.json',dict(at=time.time(),error=str(e),traceback=traceback.format_exc()))
  time.sleep(15)
if __name__=='__main__':main()
