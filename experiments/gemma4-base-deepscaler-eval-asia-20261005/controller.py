import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import permitted as retry_permitted
"""Gemma 4 26B-A4B base on the DeepScaleR benchmark suite, on rebecca's asia-northeast1-b v6e TPUs.

User 2026-10-05: "in asia-northeast1-b, run gemma4 a4b 26b evaluations on deepscaler"; then chose the DeepScaleR paper benchmarks
(AIME 2024, AMC 2023, MATH-500, Minerva, OlympiadBench), the HF base model, all idle asia slices, and 6,144 new tokens with
16 samples per problem (temperature 0.6, top_p 0.95).

Flow: stage the pinned runtime on every host; convert the HF base weights once into gs://rebecca_asia_northeast1 (region-local,
no cross-region copy); then lease 4-problem shards (64 sequences) to each slice, collect generations, grade them here with the
pinned DeepScaleR grader (score.py) and aggregate pass@1 averaged over 16 samples. Cloned from the step-153 eval controller.
"""
import json,subprocess,time,hashlib,shlex,uuid,fcntl,traceback,concurrent.futures
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_probe import _known_host_aliases
from jobman.board import default_registry_path
import yaml
import secondary_metric
P=Path(__file__).parent
E='gemma4-base-deepscaler-eval-asia-20261005'
DATASETS=['aime','amc','math','minerva','olympiad_bench']
COUNT={k:len(json.loads((P/'data'/(k+'.json')).read_text())) for k in DATASETS}
SAMPLES=16
DB=Database();STORE=ExternalRuns(DB)
RT='/home/rebecca/gemma4-cot6144-eval-runtime';state={}
ZONE='asia-northeast1-b';BUCKET='rebecca_asia_northeast1'
CKPT_PREFIX='afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-asia-v1'
CKPT=f'gs://{BUCKET}/{CKPT_PREFIX}/0/items'
# User 2026-10-05: "also run on my v6e-8 in europe-west". Region-local checkpoint and bucket per region; no cross-region copy.
# eager-west4-v1 was converted from the same HF revision with the same recipe (grpo-gsm8k-20260912/west4_gemma_convert.sh:
# MaxText cc79eb8b, eager safetensors, bf16, 16 simulated devices, OCDBT off).
REGIONS={'asia-northeast1':dict(bucket=BUCKET,checkpoint=CKPT,source='checkpoint-source.json'),
         'europe-west4':dict(bucket='rebecca_europe_west4',checkpoint='gs://rebecca_europe_west4/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1/0/items',source='checkpoint-source-europe-west4.json')}
PLACEMENTS={'v6e-32':(ZONE,8,4),'v6e-64':(ZONE,16,4),'v6e-8':('europe-west4-a',1,8)}
def region(n):return zone(n).rsplit('-',1)[0]
# Slice-wide meshes do not fit (2026-10-05): tp=4 is rejected (Gemma 4 global layers have 2 KV heads), and with tp<=2 a 32/64-chip
# mesh forces the decode batch to >=16 (multiple of fsdp*ep), whose tensor-only-sharded 8K KV cache OOMs (step-153 eval).
# So every 4-chip host runs as an independent single-process TPU (remote_agent standalone_host) with its own small batch.
HOST_LAYOUT=dict(ep=2,tp=2,pdbs=1.0)   # decode batch 4 per host: batch 8 OOMed at init_decode_state in the standalone smoke (README)
# v6e-8 is a single 8-chip host: the slice mesh itself is small. ep4/tp2/fsdp1, batch 8 is the validated v6e-8 layout of the
# step-153 eval at the same 2048+6144 context.
SINGLE_HOST_LAYOUT={'v6e-8':dict(ep=4,tp=2,pdbs=1.0)}
SHARD=4   # problems per shard = 64 sequences
ACTIVE_STATES={'LAUNCHING','RUNNING','UNKNOWN'}
SCORE_PY=str(P/'score-venv/bin/python')
def zone(n):return n['name'].split('/')[3]
def tpu_name(n):return n['name'].split('/')[-1]
POOL=concurrent.futures.ThreadPoolExecutor(max_workers=8);STAGING={};STAGED=set()
def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False));t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save():atomic(P/'state.json',state)
def ssh(n,worker=0):
 a=_known_host_aliases(n,len(n.get('networkEndpoints',[0])),Path('/home/rebecca/.ssh/google_compute_known_hosts'))[worker]
 e=n['networkEndpoints'][worker];ip=e.get('accessConfig',{}).get('externalIp') or e['ipAddress']
 return ['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts','-o','HostKeyAlias='+a,'-o','ConnectTimeout=15','rebecca@'+ip]
def remote(n,cmd,data=None,timeout=45,worker=0):
 p=subprocess.run(ssh(n,worker)+[cmd],input=None if data is None else json.dumps(data),capture_output=True,text=True,timeout=timeout)
 if p.returncode:raise RuntimeError(p.stderr[-900:]+p.stdout[-900:])
 return p.stdout
def agent(n,op,worker=0,timeout=45,**kw):return json.loads(remote(n,RT+'/venv/bin/python '+str(P/'remote_agent.py'),dict(op=op,**kw),timeout=timeout,worker=worker))
def hagent(w,h,op,**kw):return agent(w['node'],op,worker=int(h),session=w['hosts'][str(h)]['session'],timeout=60,**kw)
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
  if i.get('accelerator') in PLACEMENTS and i.get('zone')==PLACEMENTS[i['accelerator']][0] and i.get('project')=='vision-mix' and i.get('tpu_name'):out[i['tpu_name']]=rid
 return out
def board_holders(rid):
 """ACTIVE board experiments (other than this one) assigned this resource; their capacity is not taken."""
 reg=yaml.safe_load(default_registry_path(DB).read_text());lc=DB.experiment_states()
 return [e['id'] for e in reg['experiments'] if e['id']!=E and rid in e.get('assigned_resource_ids',[]) and (e['id'] not in lc or lc[e['id']]['lifecycle']=='ACTIVE')]

# ---- checkpoint (one-time region-local conversion) ----
COMMITTED=P/'checkpoint-committed.json'
def checkpoint_ready():
 """True only after convert.sh printed REGIONAL_CONVERSION_COMPLETE (written once to checkpoint-committed.json). Orbax writes
 _CHECKPOINT_METADATA when a save starts, so that object is not a commit signal (an early launch on 2026-10-05 proved it)."""
 return COMMITTED.exists()
def conversion_step(nodes):
 """Start the conversion on worker 0 of one staged slice; observe it until the checkpoint is committed."""
 c=state.setdefault('conversion',{})
 if c.get('node_id'):
  n=next((x for x in nodes if str(x['id'])==c['node_id']),None)
  if n is None:c.clear();c['lost_at']=time.time();return
  s=agent(n,'convert_status',timeout=60);c['observed_at']=time.time();c['tail']=s['tail'][-800:]
  if s['complete']:
   c['completed_at']=c.get('completed_at') or time.time()
   atomic(COMMITTED,dict(checkpoint=CKPT,tpu=c['tpu'],observed_at=time.time(),evidence=[l for l in s['tail'].splitlines() if 'REGIONAL_CONVERSION_COMPLETE' in l or 'Conversion complete' in l]))
  elif not s['active']:
   state.setdefault('conversion_failures',[]).append(dict(at=time.time(),tpu=c['tpu'],tail=s['tail'][-1500:]));c.clear()
  return
 for n in nodes:
  ident=str(n['id'])+'-'+n['acceleratorType'].split('/')[-1]
  if ident in STAGED and n['name'] not in busy_nodes() and zone(n)==ZONE:
   agent(n,'convert',zone=zone(n),timeout=60);c.update(node_id=str(n['id']),tpu=tpu_name(n),started_at=time.time());return

# ---- shards ----
def key(ds,start):return f'{ds}/{start:04d}'
def tasks():
 for ds in DATASETS:
  for start in range(0,COUNT[ds],SHARD):yield dict(dataset=ds,start=start,size=min(SHARD,COUNT[ds]-start),key=key(ds,start))
def results_path(t):return P/'results'/t['dataset']/f"batch-{t['start']:04d}.json"
def live_hosts():
 for w in state['workers'].values():
  if w.get('retired'):continue
  for h,s in w.get('hosts',{}).items():yield w,h,s
def pending():
 held={s['assignment']['key'] for _,_,s in live_hosts() if s.get('assignment')}
 return [t for t in tasks() if not results_path(t).exists() and t['key'] not in held]
def busy_nodes():return {w['node']['name'] for w in state['workers'].values() if not w.get('retired')}
def score(rows,dataset):
 answers={r['index']:r['answer'] for r in json.loads((P/'data'/(dataset+'.json')).read_text())}
 inp=''.join(json.dumps(dict(id=f"{r['index']}:{r['sample']}",text=r['generated_text'],answer=answers[r['index']]),ensure_ascii=False)+'\n' for r in rows)
 p=subprocess.run([SCORE_PY,str(P/'score.py')],input=inp,capture_output=True,text=True,timeout=1800)
 if p.returncode:raise RuntimeError('scorer failed: '+p.stderr[-1500:])
 graded={x['id']:x for x in map(json.loads,p.stdout.splitlines())};assert len(graded)==len(rows)
 for r in rows:
  g=graded[f"{r['index']}:{r['sample']}"];r.update(predicted=g['predicted'],correct=g['correct'],extraction_failure=g['extraction_failure'],grading_timeout=g['timeout'])
 secondary_metric.annotate(rows,answers)  # labeled secondary metric only; primary fields above are unchanged
 return rows
def validate(job,result,ref):
 assert result['lease']==job['lease'] and result['dataset']==job['dataset'] and result['start']==job['start']
 want=[(i,s) for i in range(job['start'],job['start']+job['size']) for s in range(SAMPLES)]
 assert [(r['index'],r['sample']) for r in result['rows']]==want
 protocol=result['protocol'];h=protocol['protocol_hash'];v=dict(protocol);v.pop('protocol_hash')
 assert hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()==h and all(r['protocol_hash']==h for r in result['rows'])
 assert protocol['max_new_tokens']==6144 and protocol['samples_per_problem']==16 and protocol['temperature']==0.6 and protocol['top_p']==0.95 and protocol['stop_token_ids']==[1,105,106] and protocol['checkpoint'] in [r['checkpoint'] for r in REGIONS.values()]
 rg=ref['bucket_region'];assert protocol['checkpoint']==REGIONS[rg]['checkpoint']
 assert ref['lease']==job['lease'] and ref['uri'].startswith(f"gs://{REGIONS[rg]['bucket']}/afterpretraining/evaluations/{E}/shards/") and int(ref['generation'])>0 and ref['protocol_hash']==h
def collect(w,h,s,x):
 job=s.get('assignment');result=x.get('result.json');ref=x.get('result-ref.json')
 if job and result and ref and result.get('lease')==job['lease']:
  validate(job,result,ref);rows=score(result['rows'],job['dataset'])
  out=results_path(job);protocol=result['protocol']
  atomic(P/'results'/job['dataset']/'protocols'/(protocol['protocol_hash']+'.json'),protocol)
  atomic(out,dict(job=job,ref=ref,rows=rows,protocol_hash=protocol['protocol_hash'],wandb_url=result['wandb_url'],elapsed_seconds=result['elapsed_seconds'],completed_at=result['completed_at'],accelerator=w['accelerator'],tpu=tpu_name(w['node']),host=int(h),session=s['session']))
  state.setdefault('instance_retries',{}).setdefault(str(w['node']['id']),{})['failures_without_progress']=0
  s['completed']=s.get('completed',0)+len(rows);s['last_progress_at']=w['last_progress_at']=result['completed_at'];s['wandb_url']=result['wandb_url'];s['ack_pending']=job['lease'];s['assignment']=None;save()
 if s.get('ack_pending'):hagent(w,h,'ack',lease=s['ack_pending']);s.pop('ack_pending');save()

def stage_hosts(n):
 """Stage runtime, data, the narrow remote agent and the W&B login on every host of the TPU."""
 from stage_asia import stage
 import netrc
 auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
 netrc_code="import pathlib,netrc,json,sys,os;q=json.load(sys.stdin);p=pathlib.Path('/home/rebecca/.netrc');a=netrc.netrc(str(p)).authenticators('api.wandb.ai') if p.exists() else None;assert not a or a[2]==q['password'];\nif not p.exists():\n fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\\n login '+q['login']+'\\n password '+q['password']+'\\n')"
 def one(worker):
  def r(node,cmd,data=None,timeout=45,worker=worker):return remote(node,cmd,data=data,timeout=timeout,worker=worker)
  def ss(node,worker=worker):return ssh(node,worker=worker)
  stage(n,r,ss)
  code="import pathlib,json,sys; q=json.load(sys.stdin);p=pathlib.Path("+repr(str(P))+");p.mkdir(exist_ok=True);(p/'remote_agent.py').write_text(q['code'])"
  remote(n,'python3 -c '+shlex.quote(code),dict(code=(P/'remote_agent.py').read_text()),worker=worker)
  remote(n,'python3 -c '+shlex.quote(netrc_code),dict(login=auth[0],password=auth[2]),worker=worker)
 hosts=len(n.get('networkEndpoints',[]))
 with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:list(ex.map(one,range(hosts)))

def layout_key(acc):return acc if acc in SINGLE_HOST_LAYOUT else 'host-layout'
def launch_host(w,h):
 """Start (or restart) the evaluator on host h: an independent 4-chip process on v6e-32/64 hosts, the whole slice on a v6e-8."""
 n=w['node'];acc=w['accelerator'];single=acc in SINGLE_HOST_LAYOUT;devices=PLACEMENTS[acc][2]
 L=SINGLE_HOST_LAYOUT[acc] if single else HOST_LAYOUT;ep,tp,pdbs=L['ep'],L['tp'],L['pdbs'];fsdp=devices//(ep*tp);batch=int(pdbs*devices)
 assert fsdp*ep*tp==devices and batch==pdbs*devices and batch%(fsdp*ep)==0,L
 R=REGIONS[region(n)]
 session=w['session']+'-h'+str(h)
 if str(h) in w['hosts']:session+='-r'+str(w['hosts'][str(h)].get('restarts',0)+1)
 task=dict(checkpoint=R['checkpoint'],bucket=R['bucket'],experiment=E,total=sum(COUNT.values())*SAMPLES,wandb_id=f'{E}-{tpu_name(n)[-8:]}-h{h}-{session[-12:]}',zone=zone(n),region=region(n),process_count=1,device_count=devices,local_device_count=devices,accelerator=acc if single else f"{acc} host (standalone 4 chips)",standalone_host=not single,slice=tpu_name(n),host=int(h),ici_fsdp_parallelism=fsdp,ici_expert_parallelism=ep,ici_tensor_parallelism=tp,per_device_batch_size=pdbs,shard_problems=SHARD)
 files={'evaluate.py':(P/'worker.py').read_text(),'checkpoint-source.json':(P/R['source']).read_text()}
 prev=w['hosts'].get(str(h),{})
 w['hosts'][str(h)]=dict(session=session,assignment=None,task=task,started_at=time.time(),restarts=prev.get('restarts',-1)+1,completed=prev.get('completed',0))
 save()
 w['hosts'][str(h)]['receipt']=agent(n,'launch',worker=int(h),session=session,files=files,task=task,tpu=tpu_name(n),run_id=w['claim']['run_id'],experiment=E,worker_index=int(h),devices_expected=devices,timeout=60)
 save()

def launch(n,rid):
 acc=n['acceleratorType'].split('/')[-1];z,hosts,local=PLACEMENTS[acc]
 assert zone(n)==z and len(n.get('networkEndpoints',[]))==hosts
 identity=STORE.resolve_resources([rid]).get(rid)
 if not identity or identity['tpu_name']!=tpu_name(n):return
 session=uuid.uuid4().hex[:12];w=dict(node=n,session=session,resource_id=rid,accelerator=acc,hosts={},started_at=time.time())
 shard='worker-'+session;DB.register_experiment_shards(E,[shard]);c=STORE.claim(E,shard,rid,expected_identity=identity);w['claim']=c
 w['root']=str(P/'workers');state['workers'][session]=w;save()
 errors={}
 for h in range(hosts):
  try:launch_host(w,h)
  except Exception as e:errors[h]=str(e)[:400]
 if errors:w['launch_errors']=errors
 save()
 STORE.observe(c['claim_token'],'RUNNING',detail=json.dumps(dict(phase='LOADING_CHECKPOINT',accelerator=acc,hosts=hosts,mode='independent 4-chip evaluator per host',root=w['root'],log_path=w['root']+'/<session>/eval.log',status_path=w['root']+'/<session>/worker.status.json',progress_path=w['root']+'/<session>/progress.json')))

def aggregate():
 totals={}
 for ds in DATASETS:
  rows=[];times=[]
  for t in tasks():
   if t['dataset']!=ds or not results_path(t).exists():continue
   r=json.loads(results_path(t).read_text());rows.extend(r['rows'])
  problems=len({r['index'] for r in rows});n=len(rows);c=sum(r['correct'] for r in rows)
  totals[ds]=dict(problems_completed=problems,problems_total=COUNT[ds],samples_completed=n,samples_total=COUNT[ds]*SAMPLES,correct_samples=c,pass_at_1=(c/n if n else None),truncated=sum(r['finish_reason']=='length' for r in rows),extraction_failures=sum(r['extraction_failure'] for r in rows),grading_timeouts=sum(r.get('grading_timeout',False) for r in rows),protocol_hashes=sorted({r['protocol_hash'] for r in rows}))
  totals[ds][secondary_metric.NAME]=secondary_metric.totals(rows)
  if problems==COUNT[ds] and not (P/'results'/ds/'summary.json').exists():
   rows.sort(key=lambda r:(r['index'],r['sample']));out=P/'results'/ds/'generations.jsonl';tmp=out.with_suffix('.tmp')
   tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));tmp.replace(out)
   atomic(P/'results'/ds/'summary.json',dict(totals[ds],generations_sha256=sha(out),completed_at=time.time()))
 atomic(P/'summary.json',dict(updated_at=time.time(),checkpoint=CKPT,model='google/gemma-4-26B-A4B@24548b62',metric='pass@1 averaged over 16 samples',secondary_metric=dict(key=secondary_metric.NAME,label=secondary_metric.LABEL,source=str(P/'secondary_metric.py')),results=totals))
 return all(x['problems_completed']==x['problems_total'] for x in totals.values())

TRUSTED=set()
def trust(n):
 """Record SSH host keys for every host of a new TPU once."""
 if str(n['id']) in TRUSTED:return
 subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu_name(n),'--project=vision-mix','--zone='+zone(n),'--worker=all','--ssh-key-file=/home/rebecca/.ssh/google_compute_engine','--quiet','--command=true'],capture_output=True,text=True,check=True,timeout=300)
 TRUSTED.add(str(n['id']))
def idle_proof(n,local):
 trust(n)
 probe="import glob,subprocess,json;d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);print(json.dumps(dict(idle=len(d)==%d and p.returncode==1 and not p.stdout and not p.stderr,devices=len(d))))"%local
 with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
  return list(ex.map(lambda i:json.loads(remote(n,'python3 -c '+shlex.quote(probe),worker=i)),range(len(n.get('networkEndpoints',[])))))

def observe_host(w,h,s):
 x=hagent(w,h,'poll');collect(w,h,s,x);s['observed_at']=time.time();s['progress']=x.get('progress.json')
 if x.get('wandb.json'):s['wandb_url']=x['wandb.json']['url']
 if not x['active']:
  if s.get('draining') and (x.get('progress.json') or {}).get('phase')=='DRAINED':s['drained']=True;save();return
  # A recorded failure never stops the eval (AGENTS.md): count it per TPU instance and relaunch this host. An OOM of the host layout
  # is deterministic, so the layout is disabled and reported instead of retried unchanged.
  tail=x.get('tail') or ''
  atomic(P/'failures'/f"{s['session']}.json",dict(tail=tail,progress=x.get('progress.json'),at=time.time(),tpu=tpu_name(w['node']),host=int(h)))
  b=state.setdefault('instance_retries',{}).setdefault(str(w['node']['id']),{'failures_without_progress':0});b['failures_without_progress']=b.get('failures_without_progress',0)+1
  s['assignment']=None;s['failed_at']=time.time()
  if 'RESOURCE_EXHAUSTED' in tail:state.setdefault('disabled_accelerators',{})[layout_key(w['accelerator'])]=dict(at=time.time(),session=s['session'],layout=SINGLE_HOST_LAYOUT.get(w['accelerator'],HOST_LAYOUT),reason='RESOURCE_EXHAUSTED; layout not retried unchanged',tail=tail[-800:]);save();return
  if retry_permitted(b,w['node']):launch_host(w,int(h))
  save();return
 if s.get('assignment') and not x.get('assignment.json'):hagent(w,h,'assign',assignment=s['assignment'])
 if not s.get('assignment') and not s.get('ack_pending') and not s.get('draining'):
  todo=pending()
  if todo:job=dict(todo[0],lease=uuid.uuid4().hex);s['assignment']=job;save();hagent(w,h,'assign',assignment=job)
  else:hagent(w,h,'drain');s['draining']=True
 save()

def fence(w):
 """Keep observing a retired placement's claim ABSENT until Jobman records it LOST (needs a second probe >=30 s later),
 so it never blocks a later placement on the same resource."""
 if not w.get('claim') or w.get('claim_closed'):return
 row=next((r for r in STORE.rows() if r['run_id']==w['claim']['run_id']),None)
 if row is None or row['state'] in ('LOST','SUCCEEDED'):w['claim_closed']=True;return
 try:STORE.observe(w['claim']['claim_token'],'ABSENT',detail='Placement retired; all its evaluator units exited or were stopped')
 except ValueError:w['claim_closed']=True

def observe_workers(nodes):
 for sid,w in list(state['workers'].items()):
  if w.get('retired'):
   try:fence(w)
   except Exception as e:w['fence_error']=str(e)[:300]
   continue
  try:
   if not any(str(n.get('id'))==str(w['node']['id']) for n in nodes):
    check=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',tpu_name(w['node']),'--project=vision-mix','--zone='+zone(w['node']),'--format=value(state)'],capture_output=True,text=True,timeout=40)
    if (check.returncode and 'NOT_FOUND' in check.stderr) or check.stdout.strip() in ('PREEMPTED','TERMINATED'):
     # Jobman recovery may already have closed the claim (LOST); the placement must still retire and free its leases.
     try:STORE.observe(w['claim']['claim_token'],'ABSENT',detail='TPU gone or preempted; collected shards preserved, open leases return to the queue')
     except ValueError:w['claim_closed']=True
     for s in w['hosts'].values():s['assignment']=None
     w['retired']=True;w['preempted']=True;save()
    continue
   for h,s in list(w['hosts'].items()):
    if s.get('drained'):continue
    try:observe_host(w,h,s)
    except Exception as e:s['observation_error']=dict(at=time.time(),error=str(e)[:600])
   if w['hosts'] and all(s.get('drained') for s in w['hosts'].values()):
    STORE.observe(w['claim']['claim_token'],'SUCCEEDED',detail=json.dumps(dict(phase='DRAINED',completed=sum(s.get('completed',0) for s in w['hosts'].values()))));w['retired']=True;save();continue
   hs=w['hosts'].values()
   STORE.observe(w['claim']['claim_token'],'RUNNING',detail=json.dumps(dict(phase=','.join(sorted({(s.get('progress') or {}).get('phase','STARTING') for s in hs})),mode='independent 4-chip evaluator per host',root=w['root'],log_path=w['root']+'/<session>/eval.log',status_path=w['root']+'/<session>/worker.status.json',progress_path=w['root']+'/<session>/progress.json',completed=sum(s.get('completed',0) for s in hs),last_progress_at=w.get('last_progress_at'),wandb_urls=sorted({s['wandb_url'] for s in hs if s.get('wandb_url')}),hosts={h:dict(session=s['session'],phase=(s.get('progress') or {}).get('phase'),assignment=(s.get('assignment') or {}).get('key')) for h,s in w['hosts'].items()})))
  except Exception as e:w['observation_error']=dict(at=time.time(),error=str(e)[:1000])
  save()

def place(nodes,rids):
 lifecycle=DB.experiment_states().get(E)
 if lifecycle is not None and lifecycle['lifecycle']!='ACTIVE':return
 if not pending():return
 busy=busy_nodes()
 for n in sorted(nodes,key=lambda n:-len(n.get('networkEndpoints',[]))):
  acc=n.get('acceleratorType','').split('/')[-1]
  if acc not in PLACEMENTS or layout_key(acc) in (state.get('disabled_accelerators') or {}):continue
  z,hosts,local=PLACEMENTS[acc]
  if n.get('state')!='READY' or n.get('health') not in ('HEALTHY',None) or n['name'] in busy or len(n.get('networkEndpoints',[]))!=hosts:continue
  if state.get('conversion',{}).get('node_id')==str(n['id']) and not checkpoint_ready():continue
  budget=state.setdefault('instance_retries',{}).setdefault(str(n['id']),{'failures_without_progress':0})
  if not retry_permitted(budget,n):continue
  rid=rids.get(tpu_name(n))
  if not rid:continue
  try:
   if board_holders(rid):continue
   ident=str(n['id'])+'-'+acc
   if ident not in STAGED:
    if ident not in STAGING:
     if not all(x.get('idle') for x in idle_proof(n,local)):continue
     STAGING[ident]=POOL.submit(stage_hosts,n);state.setdefault('staging',{})[n['name']]=dict(started_at=time.time());save()
    if not STAGING[ident].done():continue
    try:STAGING.pop(ident).result()
    except Exception:
     budget['failures_without_progress']=budget.get('failures_without_progress',0)+1;save();raise
    STAGED.add(ident);state['staging'][n['name']]['completed_at']=time.time();save()
   if zone(n)==ZONE and not checkpoint_ready():continue
   if not all(x.get('idle') for x in idle_proof(n,local)):continue
   # Reconcile stale bookkeeping with exact all-host idle evidence (AGENTS.md: do not block on stale claims).
   for r in STORE.rows():
    if r['resource_id']==rid and r['state'] in ACTIVE_STATES and r['experiment_id']!=E:
     STORE.observe(r['claim_token'],'ABSENT',detail='Exact all-host idle evidence before '+E+' placement on '+tpu_name(n))
   if any(r['resource_id']==rid and r['state'] in ACTIVE_STATES for r in STORE.rows()):continue
   launch(n,rid);busy.add(n['name'])
  except Exception as e:state.setdefault('capacity_errors',{})[n['name']]=dict(at=time.time(),error=str(e)[:1200])

def log_wandb():
 """Aggregate scores to the controller's W&B run (tools venv; workers log per-shard throughput)."""
 last=state.get('wandb_logged_at',0)
 if time.time()-last<600:return
 p=subprocess.run(['/home/rebecca/math-transfer-20260915/tools-venv/bin/python',str(P/'wandb_log.py')],capture_output=True,text=True,timeout=120)
 state['wandb_logged_at']=time.time()
 if p.returncode:state['wandb_error']=p.stderr[-800:]
 else:state['wandb_url']=p.stdout.strip().splitlines()[-1];state.pop('wandb_error',None)

def main():
 global state
 lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=json.loads((P/'state.json').read_text()) if (P/'state.json').exists() else dict(workers={})
 state['controller']=dict(code_sha=sha(__file__),worker_sha=sha(P/'worker.py'),started_at=time.time());save()
 lastcloud=0;nodes=[];rids={}
 while True:
  try:
   if time.time()-lastcloud>120:nodes=cloud();rids=resource_ids();lastcloud=time.time()
   observe_workers(nodes)
   if not checkpoint_ready():
    try:conversion_step(nodes)
    except Exception as e:state.setdefault('conversion',{})['error']=dict(at=time.time(),error=str(e)[:1000])
   place(nodes,rids)
   done=aggregate();log_wandb();state['updated_at']=time.time();save()
   if done and all(w.get('retired') for w in state['workers'].values()):
    state['wandb_logged_at']=0;log_wandb();save()
    DB.set_experiment_lifecycle(E,'COMPLETED',note='All DeepScaleR shards collected and graded; '+str(P/'summary.json'));return
  except Exception as e:atomic(P/'controller-error.json',dict(at=time.time(),error=str(e),traceback=traceback.format_exc()))
  time.sleep(15)
if __name__=='__main__':main()
