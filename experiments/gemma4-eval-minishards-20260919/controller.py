
import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
from instance_retry import select as retry_select, permitted as retry_permitted
"""Persistent idle-only minishard scheduler with fenced leases and atomic collection."""
import json,subprocess,sys,time,hashlib,shlex,uuid,fcntl,traceback,concurrent.futures
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_probe import _known_host_aliases
from jobman.board import load_registry,default_registry_path
P=Path(__file__).parent;S=Path('/home/rebecca/gemma4-cot6144-eval-20260919');B=Path('/home/rebecca/gemma4-base-chat6144-eval-20260919')
E='gemma4-eval-minishards-20260919';DB=Database();STORE=ExternalRuns(DB)
SOURCE='rebecca-europe-west4-a-v6e8-machine-2-r-ra9bd5c228341fd600ece'
RT='/home/rebecca/gemma4-cot6144-eval-runtime';state={}
EAST_RESOURCES={'olmo3-v6e8-retry4-east5b-20260826:2','us-east5-v6e-8-machine:0'}
def zone(n):return n['name'].split('/')[3]
def east_nodes(nodes):
 names=set()
 for identity in STORE.resolve_resources(EAST_RESOURCES).values():
  if identity.get('project')=='vision-mix' and identity.get('zone')=='us-east5-b' and identity.get('accelerator')=='v6e-8':
   names.add(identity['tpu_name'])
 return [n for n in nodes if zone(n)=='us-east5-b' and n.get('acceleratorType')=='v6e-8' and n['name'].split('/')[-1] in names]
POOL=concurrent.futures.ThreadPoolExecutor(max_workers=2);STAGING={};STAGED=set()
def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save():atomic(P/'state.json',state)
CAPACITY_ERROR_TTL=6*3600
def prune_capacity_errors(nodes=None):
 """Keep only this user's live capacity errors. A real problem re-records on
 every launch pass, so an entry older than the TTL is stale by construction;
 entries for TPUs no longer in a non-empty cloud listing are gone for good."""
 now=time.time();live={n['name'] for n in nodes} if nodes else None;keep={}
 for k,v in (state.get('capacity_errors') or {}).items():
  age=now-(v.get('at') or 0)
  if 'rebecca' not in k.split('/')[-1].lower():continue
  if age>CAPACITY_ERROR_TTL:continue
  if live is not None and k not in live and age>600:continue
  keep[k]=v
 state['capacity_errors']=keep
def training_capacity_blockers(rows,registry,lifecycles,now,staging=None):
 running={r['experiment_id'] for r in rows if r['state']=='RUNNING' and now-r['observed_at']<300 and (r.get('lease_expires_at') or 0)>now}
 running.update((staging or {}).values())
 return [e.id for e in registry.experiments if e.task_kind=='training' and (e.id not in lifecycles or lifecycles[e.id]['lifecycle']=='ACTIVE') and e.id not in running]
def ssh(n,worker=0):
 try:a=_known_host_aliases(n,len(n.get('networkEndpoints',[0])),Path('/home/rebecca/.ssh/google_compute_known_hosts'))[worker]
 except ValueError as exc:
  if 'missing' not in str(exc):raise
  subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',n['name'].split('/')[-1],'--project=vision-mix','--zone='+zone(n),'--worker='+str(worker),'--ssh-key-file=/home/rebecca/.ssh/google_compute_engine','--quiet','--command=true'],capture_output=True,text=True,check=True,timeout=90)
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
 vals=[x['value'] for x in live];out=dict(vals[0])
 # A multi-host slice is alive only if EVERY host's unit is; one exited host leaves the rest hung in
 # collectives (2026-09-23: three v6e-32 evals sat 'active' for 40 min after their coordinators crashed).
 # An unreachable host is uncertainty, not evidence: only an observed exited host declares the slice dead.
 out['active']=all(v.get('active') for v in vals);out['tail']='\n'.join((v.get('tail') or '')[-1200:] for v in vals if v.get('tail'))
 for name in ['result-ref.json','result.json','wandb.json']:
  out[name]=next((v.get(name) for v in vals if v.get(name)),out.get(name))
 progresses=[v.get('progress.json') for v in vals if v.get('progress.json')]
 if progresses:out['progress.json']=max(progresses,key=lambda x:x.get('updated_at',0))
 assigns=[v.get('assignment.json') for v in vals if v.get('assignment.json')]
 out['assignment.json']=assigns[0] if assigns else None
 out['workers']=items
 return out
def rpc(w,op,**kw):
 if w.get('mode')=='v6e32' and op in ['assign','ack','drain']:
  return dict(workers=[rpc_one(w,op,worker=i,**kw) for i in w.get('workers',range(8))])
 if w.get('mode')=='v6e32' and op=='poll':
  items=[]
  for i in w.get('workers',range(8)):
   try:items.append(dict(worker=i,ok=True,value=rpc_one(w,op,worker=i,**kw)))
   except Exception as e:items.append(dict(worker=i,ok=False,error=str(e)[:600]))
  return merge_polls(items)
 return rpc_one(w,op,**kw)
def cloud():
 from discover_v6e8 import discover,register
 nodes=[n for n in discover() if zone(n) in ['europe-west4-a','us-central1-b','us-east5-b']];register(nodes)
 # Preserve training priority while discovering spare slices in all eligible zones.
 for z in ['europe-west4-a','us-central1-b','us-east5-b']:
  p=subprocess.run(['gcloud','compute','tpus','tpu-vm','list','--project=vision-mix','--zone='+z,'--filter=acceleratorType=v6e-32','--format=json'],capture_output=True,text=True,timeout=45)
  if p.returncode==0:nodes.extend(n for n in json.loads(p.stdout) if 'rebecca' in n['name'].split('/')[-1].lower())
 atomic(P/'fleet.json',nodes);return nodes
def validate_result_ref(job,ref):
 assert ref['lease']==job['lease'] and ref['dataset']==job['dataset'] and ref['start']==job['start']
 assert ref['uri'].startswith('gs://')
 bucket_name,object_name=ref['uri'][5:].split('/',1)
 assert bucket_name==ref['bucket'] and object_name==ref['object']
 region=ref['bucket_region'];assert region in ['europe-west4','us-east5','us-central1']
 assert bucket_name=={'europe-west4':'rebecca_europe_west4','us-east5':'rebecca_east5','us-central1':'rebecca_central1'}[region]
 assert object_name.startswith(f"afterpretraining/evaluations/gemma4-minishards-20260919/shards/step-{job['step']}/{job['dataset']}/batch-{job['start']:04d}/")
 assert int(ref['generation'])>0 and int(ref['bytes'])>0
 assert isinstance(ref['sha256'],str) and len(ref['sha256'])==64 and all(c in '0123456789abcdef' for c in ref['sha256'])
 count=1319 if job['dataset']=='gsm8k' else 500
 expected=list(range(job['start'],min(job['start']+8,count)))
 assert ref['indexes']==expected and int(ref['rows_count'])==len(expected)
 assert ref['checkpoint_step']==job['step'] and ref['max_new_tokens']==6144 and ref['stop_token_ids']==[1,106]
 assert isinstance(ref['protocol_hash'],str) and len(ref['protocol_hash'])==64
 for k in ['correct','truncated','extraction_failures']:
  assert 0<=int(ref[k])<=len(expected)
 return ref

def validate_result(job,result):
 assert result['lease']==job['lease'] and result['dataset']==job['dataset'] and result['start']==job['start']
 count=1319 if job['dataset']=='gsm8k' else 500
 assert [r['index'] for r in result['rows']]==list(range(job['start'],min(job['start']+8,count)))
 protocol=result['protocol'];assert all(r['protocol_hash']==protocol['protocol_hash'] for r in result['rows'])
 h=protocol['protocol_hash'];v=dict(protocol);v.pop('protocol_hash');assert hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()==h
 assert protocol['checkpoint_step']==job['step'] and protocol['shots']==0 and protocol['max_new_tokens']==6144 and protocol['stop_token_ids']==[1,106]
 assert protocol['attention_sha256']=='878112cdc61dccc34ce335c2970922ae3927936e1d72d23950c63815b8b95477'
 assert protocol['attention_op_sha256']=='20f7af8bf740febfbc854588aaff7acb6588d97aba6fbe97d652b76f95b1be00'
def key(step,dataset,start):return f'{step}/{dataset}/{start:04d}'
def tasks():
 for step in [0,160,233,80,'human233']:
  for dataset in ['gsm8k','math500']:
   for start in range(0,1319 if dataset=='gsm8k' else 500,8):yield dict(step=step,dataset=dataset,start=start,key=key(step,dataset,start))
def human_receipt():
 p=P/'human233-receipt.json';return json.loads(p.read_text()) if p.exists() else None
def results_path(t):return P/'results'/str(t['step'])/t['dataset']/f"batch-{t['start']:04d}.json"
def result_ref_path(t):return results_path(t).with_suffix('.ref.json')
def result_done(t):return results_path(t).exists() or result_ref_path(t).exists()
def pending():
 held={w['assignment']['key'] for w in state['workers'].values() if w.get('assignment')}
 return [t for t in tasks() if not result_done(t) and t['key'] not in held and (t['step']!=0 or state.get('receipts'))]
def observe_absent(w,detail):
 """Observe absence unless Jobman already fenced the claim: observing a LOST claim raises
 'completed or superseded' every loop and the worker never retires (2026-09-23: leaked a v6e-32)."""
 existing=next((r for r in STORE.rows() if r['run_id']==w['claim']['run_id']),None)
 if existing and existing['state'] in ('LOST','SUCCEEDED'):return existing
 return STORE.observe(w['claim']['claim_token'],'ABSENT',detail=detail)
def collect(w,x):
 job=w.get('assignment');ref=x.get('result-ref.json');result=None
 if ref and job and ref.get('lease')==job['lease'] and ref.get('rows_count') is not None:
  ref=validate_result_ref(job,ref);out=results_path(job);atomic(result_ref_path(job),ref)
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
  atomic(out,result)
  state['failures'][str(job['step'])]=0;state['recovery_failures']=0;state.setdefault('instance_retries',{}).setdefault(str(w['node']['id']),{})['failures_without_progress']=0;w['completed']=w.get('completed',0)+len(result['rows']);w['last_progress_at']=result['completed_at'];w['wandb_url']=result['wandb_url'];w['ack_pending']=job['lease'];w['assignment']=None;save()
 if w.get('ack_pending'):
  rpc(w,'ack',lease=w['ack_pending']);w.pop('ack_pending');save()

def ensure_netrc(n,worker=0):
 """W&B credential on the exact host that will run the coordinator; on multi-host slices JAX may put
 process 0 on any host, so every host gets it (2026-09-23: v6e-32 coordinators crashed without it)."""
 import netrc
 auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
 code="import pathlib,netrc,json,sys,os;q=json.load(sys.stdin);p=pathlib.Path('/home/rebecca/.netrc');a=netrc.netrc(str(p)).authenticators('api.wandb.ai') if p.exists() else None;assert not a or a[2]==q['password'];\nif not p.exists():\n fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\\n login '+q['login']+'\\n password '+q['password']+'\\n')"
 remote(n,'python3 -c '+shlex.quote(code),dict(login=auth[0],password=auth[2]),worker=worker)

def stage(n,source):
 name=n['name'].split('/')[-1];version=sha(P/'worker.py')
 if zone(n).rsplit('-',1)[0] in ['us-east5','us-central1']:
  from east_stage import stage as stage_east
  stage_east(n,remote,ssh)
 probe=json.loads(remote(n,"python3 -c "+shlex.quote("import pathlib,json;print(json.dumps({'runtime':pathlib.Path('"+RT+"/venv/bin/python').exists(),'data':pathlib.Path('"+str(S)+"/scoring-deps').exists()}))")))
 marker=Path('/home/rebecca/gemma4-eval-minishards-20260919/runtime-staged.json')
 marker_ok=remote(n,'test -f '+str(marker)+' && echo yes || echo no').strip()=='yes'
 if not probe['runtime'] or (name!=SOURCE and not marker_ok):
  assert zone(n)=='europe-west4-a','Europe runtime cache cannot be copied to another region'
  if (P/'runtime-bundle.json').exists():
   receipt=json.loads((P/'runtime-bundle.json').read_text())
   remote(n,'python3 -c '+shlex.quote((P/'restore_runtime.py').read_text()),receipt,timeout=1200);probe['data']=True
  else:
   assert source is not None,'Waiting for pinned runtime cache'
   paths=['gemma4-cot6144-eval-runtime/maxtext','gemma4-cot6144-eval-runtime/venv','gemma4-cot6144-eval-20260919/worker-staging/python-3.12.14']
   # Endpoints both verified Europe; stream private runtime, not checkpoints.
   a=subprocess.Popen(ssh(source)+['tar -C /home/rebecca -czf - '+shlex.join(paths)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
   b=subprocess.Popen(ssh(n)+['tar -C /home/rebecca -xzf -'],stdin=a.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE);a.stdout.close();_,be=b.communicate(timeout=900);_,ae=a.communicate(timeout=60);assert a.returncode==b.returncode==0,(ae[-500:],be[-500:])
 if not probe['data']:
  remote(n,'mkdir -p '+str(S));paths=['tokenizer','gsm8k.json','math500.json','gsm8k-source.json','math500-source.json','chat_template.jinja','scoring_worker.py','scoring-versions.json','scoring-deps','tracked_entry.py']
  a=subprocess.Popen(ssh(source)+['tar -C '+str(S)+' -cf - '+shlex.join(paths)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  b=subprocess.Popen(ssh(n)+['tar -C '+str(S)+' -xf -'],stdin=a.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE);a.stdout.close();_,be=b.communicate(timeout=120);_,ae=a.communicate(timeout=60);assert a.returncode==b.returncode==0,(ae[-500:],be[-500:])
 code="import pathlib,json,sys; q=json.load(sys.stdin);p=pathlib.Path("+repr(str(P))+ ");p.mkdir(exist_ok=True);(p/'remote_agent.py').write_text(q['code'])"
 remote(n,'python3 -c '+shlex.quote(code),dict(code=(P/'remote_agent.py').read_text()))
 # The authenticated W&B destination is already provisioned on our prepared workers.
 ensure_netrc(n)
 remote(n,"JAX_PLATFORMS=cpu "+RT+"/venv/bin/python -c "+shlex.quote("import pathlib,sys,json;sys.path.insert(0,'"+RT+"/maxtext/src');from maxtext.inference.offline_engine import OfflineEngine;pathlib.Path('"+str(P/'runtime-staged.json')+"').write_text(json.dumps({'complete':True}))"),timeout=60)
def stage_v6e32(n):
 from east_stage import stage as stage_east
 for worker in range(8):
  def r(node,cmd,data=None,timeout=45,worker=worker):return remote(node,cmd,data=data,timeout=timeout,worker=worker)
  def ss(node,worker=worker):return ssh(node,worker=worker)
  stage_east(n,r,ss)
  code="import pathlib,json,sys; q=json.load(sys.stdin);p=pathlib.Path("+repr(str(P))+ ");p.mkdir(exist_ok=True);(p/'remote_agent.py').write_text(q['code'])"
  remote(n,'python3 -c '+shlex.quote(code),dict(code=(P/'remote_agent.py').read_text()),worker=worker)
  remote(n,"JAX_PLATFORMS=cpu "+RT+"/venv/bin/python -c "+shlex.quote("import pathlib,sys,json;sys.path.insert(0,'"+RT+"/maxtext/src');from maxtext.inference.offline_engine import OfflineEngine;pathlib.Path('"+str(P/'runtime-staged.json')+"').write_text(json.dumps({'complete':True}))"),timeout=60,worker=worker)

def launch_v6e32(n,rid,step,source):
 assert zone(n) in ['europe-west4-a','us-central1-b','us-east5-b'] and 'rebecca' in n['name'].split('/')[-1].lower()
 session=uuid.uuid4().hex[:16];w=dict(node=n,session=session,step=step,resource_id=rid,assignment=None,mode='v6e32',workers=list(range(8)))
 identity=STORE.resolve_resources([rid]).get(rid)
 if not identity or identity['tpu_name']!=n['name'].split('/')[-1]:return
 shard='worker-'+session;DB.register_experiment_shards(E,[shard]);c=STORE.claim(E,shard,rid,expected_identity=identity);w['claim']=c
 root=P/'workers'/session;reference=S
 provenance=json.loads((P/'sources'/f'{step}.json').read_text())
 checkpoint=provenance['checkpoint'] if step=='human233' else provenance['checkpoint_dir']+str(step)+'/model_params'
 task=dict(step=step,checkpoint=checkpoint,datasets=['gsm8k','math500'],total=1819,experiment='gemma4-26b-a4b-gsm8k-sft-step233-human-reference' if step=='human233' else 'gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916',reference_evaluator_sha256=sha(reference/'evaluate.py'),wandb_id=f'gemma4-step{step}-v6e32-minishards-{session}',zone=zone(n),region=zone(n).rsplit('-',1)[0],hf_receipt=(human_receipt() if step=='human233' else next(x for x in state['receipts'] if x['step']==step)),process_count=8,device_count=32,local_device_count=4,accelerator='v6e-32',ici_fsdp_parallelism=4,per_device_batch_size=0.25)
 files={'evaluate.py':(P/'worker.py').read_text(),'restore_hf.py':(P/'restore_hf.py').read_text(),'checkpoint-source.json':json.dumps(provenance)}
 if step==160:
  for dataset in task['datasets']:files[dataset+'-reference-protocol.json']=(P/'reference'/dataset/'protocol.json').read_text()
 w['task']=task;w['started_at']=time.time();state['workers'][session]=w;save()
 for worker in range(8):ensure_netrc(n,worker)
 receipts=[]
 for worker in range(8):
  receipts.append(rpc_one(w,'launch',worker=worker,files=files,task=task,receipts=state.get('receipts'),tpu=n['name'].split('/')[-1],run_id=c['run_id'],experiment=E,worker_index=worker,devices_expected=4))
 w.update(dict(root=str(root),multihost_receipts=receipts,unit='gemma-minishard-'+session));save();STORE.observe(c['claim_token'],'RUNNING',detail=json.dumps(dict(phase='LOADING_CHECKPOINT',root=str(root),multihost=True,workers=8,progress_path=str(root/'progress.json'),log_path=str(root/'eval.log'),status_path=str(root/'worker.status.json'))))

def launch(n,rid,step,source):
 session=uuid.uuid4().hex[:16];w=dict(node=n,session=session,step=step,resource_id=rid,assignment=None)
 identity=STORE.resolve_resources([rid]).get(rid)
 if not identity or identity['tpu_name']!=n['name'].split('/')[-1]:return
 if not rpc(w,'idle')['idle']:return
 shard='worker-'+session;DB.register_experiment_shards(E,[shard]);c=STORE.claim(E,shard,rid,expected_identity=identity);w['claim']=c
 root=P/'workers'/session;reference=S if step else B
 provenance=json.loads((P/'sources'/f'{step}.json').read_text())
 checkpoint=provenance['checkpoint'] if step in (0,'human233') else provenance['checkpoint_dir']+str(step)+'/model_params'
 task=dict(step=step,checkpoint=checkpoint,datasets=['gsm8k','math500'],total=1819,experiment='google/gemma-4-26B-A4B' if step==0 else 'gemma4-26b-a4b-gsm8k-sft-step233-human-reference' if step=='human233' else 'gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916',reference_evaluator_sha256=sha(reference/'evaluate.py'),wandb_id=f'gemma4-step{step}-minishards-{session}')
 task.update(zone=zone(n),region=zone(n).rsplit('-',1)[0])
 if step=='human233':
  if zone(n).rsplit('-',1)[0]!='us-east5':
   receipt=human_receipt();assert receipt,'human-reference checkpoint lives in rebecca_east5; outside us-east5 it needs the HF publication receipt'
   task['hf_receipt']=receipt
 elif zone(n).rsplit('-',1)[0] in ['us-east5','us-central1']:
  assert step in [80,160,233]
  task['hf_receipt']=next(x for x in state['receipts'] if x['step']==step)
 files={'evaluate.py':(P/'worker.py').read_text(),'restore_hf.py':(P/'restore_hf.py').read_text(),'checkpoint-source.json':json.dumps(provenance)}
 if step==160:
  for dataset in task['datasets']:files[dataset+'-reference-protocol.json']=(P/'reference'/dataset/'protocol.json').read_text()
 w['task']=task;w['started_at']=time.time();state['workers'][session]=w;save()
 receipt=rpc(w,'launch',files=files,task=task,receipts=state.get('receipts'),tpu=n['name'].split('/')[-1],run_id=c['run_id'],experiment=E)
 w.update(receipt);save();STORE.observe(c['claim_token'],'RUNNING',detail=json.dumps(dict(phase='LOADING_CHECKPOINT',**receipt,progress_path=str(root/'progress.json'),log_path=str(root/'eval.log'),status_path=str(root/'worker.status.json'))))
def ensure_publication(nodes):
 """Pending work locked to a checkpoint's region while capacity sits idle elsewhere: publish the
 checkpoint through the approved source-region publisher instead of waiting (2026-09-23)."""
 if human_receipt() or not any(t['step']=='human233' for t in pending()):return
 pub=state.setdefault('publications',{}).setdefault('human233',{})
 if time.time()-pub.get('checked_at',0)<300:return
 pub['checked_at']=time.time()
 mine=[n for n in nodes if 'rebecca' in n['name'].split('/')[-1].lower() and n.get('state')=='READY']
 east_ready=any(zone(n).rsplit('-',1)[0]=='us-east5' and n.get('acceleratorType')=='v6e-8' for n in mine)
 elsewhere=any(zone(n).rsplit('-',1)[0]!='us-east5' and n.get('acceleratorType') in ['v6e-8','v6e-32'] for n in mine)
 import eval_publication as EP
 try:
  if not pub.get('dispatched_at'):
   if east_ready and not elsewhere:return
   pub['dispatch']=EP.dispatch(EP.HUMAN233);pub['dispatched_at']=time.time();pub['reason']=f'east5 v6e-8 ready={east_ready}, idle capacity elsewhere={elsewhere}'
  r=EP.poll(EP.HUMAN233);pub['status']=r.get('status.json');pub['log_tail']=r.get('log_tail','')[-300:]
  if r.get('receipt.json'):atomic(P/'human233-receipt.json',r['receipt.json']);pub['completed_at']=time.time()
 except Exception as e:pub['error']=str(e)[-600:]
 save()
def aggregate():
 totals={}
 for step in [160,233,80,0,'human233']:
  for ds in ['gsm8k','math500']:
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
   total=1319 if ds=='gsm8k' else 500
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
 if totals['0/gsm8k']['completed']==1319 and not state.get('base_complete'):
  DB.set_experiment_lifecycle('gemma4-base-chat6144-gsm8k-eval-20260919','COMPLETED',note='Base GSM8K 0shot/chat6144/corrected stopping complete; '+str(P/'results/0/gsm8k/summary.json'));state['base_complete']=True
 if all(totals[f'{step}/{ds}']['completed']==totals[f'{step}/{ds}']['total'] for step in [80,160,233] for ds in ['gsm8k','math500']) and not state.get('sft_complete'):
  DB.set_experiment_lifecycle('gemma4-cot6144-gsm8k-math500-eval-20260919','COMPLETED',note='All requested checkpoint evaluations collected by minishard queue; '+str(P/'summary.json'));state['sft_complete']=True
 return all(x['completed']==x['total'] for x in totals.values())

sys.path.insert(0,'/home/rebecca/controller');import controller_guard
GUARD=controller_guard.Guard(P,'gemma-eval-minishards-20260919.service',required=['worker.py', 'remote_agent.py', 'east_stage.py', 'discover_v6e8.py', 'restore_hf.py', 'restore_runtime.py', 'bootstrap_east.py', 'reference/gsm8k/protocol.json', 'reference/math500/protocol.json', 'sources/0.json', 'sources/80.json', 'sources/160.json', 'sources/233.json', 'sources/human233.json', 'upload-receipts.json', 'runtime-bundle.json'],watch=[str(P/w) if not w.startswith('/') else w for w in ['controller.py', 'east_stage.py', 'discover_v6e8.py', 'restore_runtime.py', '/home/rebecca/controller/central-recovery-20260920/instance_retry.py', '/home/rebecca/controller/central-recovery-20260920/staging_reservations.py']])
def main():
 global state
 lock=(P/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 GUARD.preflight()
 state=json.loads((P/'state.json').read_text()) if (P/'state.json').exists() else dict(workers={},failures={},capacity_errors={})
 prune_capacity_errors()
 lastcloud=0;nodes=[]
 while True:
  try:
   GUARD.tick()
   if time.time()-lastcloud>120:nodes=cloud();lastcloud=time.time();prune_capacity_errors(nodes or None)
   source=next((n for n in nodes if n['name'].endswith('/'+SOURCE) and n.get('state')=='READY'),None)
   if source is None:
    source=next((n for n in nodes if zone(n)=='europe-west4-a' and n.get('state')=='READY' and any(str(w['node']['id'])==str(n['id']) for w in state['workers'].values())),None)
   if not state.get('receipts') and (P/'upload-receipts.json').exists():
    receipts=json.loads((P/'upload-receipts.json').read_text())
    assert {x['step'] for x in receipts}=={80,160,233} and all(x['integrity_verified'] and x['repo']=='dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916' for x in receipts)
    state['receipts']=receipts;save()
   for sid,w in list(state['workers'].items()):
    if w.get('retired'):continue
    try:
     if not any(str(n.get('id'))==str(w['node']['id']) for n in nodes):
      check=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',w['node']['name'].split('/')[-1],'--project=vision-mix','--zone='+zone(w['node']),'--format=json'],capture_output=True,text=True,timeout=40)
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
     if not x['active']:
      if w.get('draining') and (x.get('progress.json') or {}).get('phase')=='DRAINED':
       receipt=rpc(w,'archive');STORE.observe(w['claim']['claim_token'],'SUCCEEDED',detail=json.dumps(dict(phase='MINISHARDS_ARCHIVED',completed=w.get('completed',0),**receipt)),output_uri=receipt['uri'],output_checksum=receipt['sha256']);w['durable']=receipt;w['retired']=True;w['assignment']=None;save();continue
      if not w.get('draining') and not w.get('failure_counted'):
       budget=state.setdefault('instance_retries',{}).setdefault(str(w['node']['id']),{'failures_without_progress':0});budget['failures_without_progress']+=1;state['failures'][str(w['step'])]=state['failures'].get(str(w['step']),0)+1;w['failure_counted']=True;w['failure_tail']=x.get('tail');atomic(P/'failures'/f'{sid}.json',x)
       state.setdefault('paused_steps',{})[str(w['step'])]=dict(reason='Worker exited; targeted diagnosis required before retrying unchanged code',session=sid,tail=x.get('tail','')[-2500:],at=time.time())
      # Positive service absence; retain lease until Jobman fences this attempt.
      row=observe_absent(w,json.dumps(dict(phase='DRAINED' if w.get('draining') else 'FAILED',tail=x.get('tail','')[-1800:])))
      if row['state']=='LOST':w['retired']=True;w['assignment']=None
      save();continue
     if w.get('assignment') and not x.get('assignment.json'):
      rpc(w,'assign',assignment=w['assignment'])
     if not w.get('assignment') and not w.get('ack_pending') and not w.get('draining'):
      active=[v for v in state['workers'].values() if not v.get('retired') and not v.get('draining')]
      occupied={v['step'] for v in active}
      if sum(v['step']==w['step'] for v in active)>1 and any(t['step'] not in occupied for t in pending()):
       rpc(w,'drain');w['draining']=True;w['drain_reason']='checkpoint-coverage';save();continue
      base_needed=zone(w['node'])=='europe-west4-a' and any(t['step']==0 for t in pending())
      base_reserved=any(not v.get('retired') and (v['step']==0 or v.get('drain_reason')=='base-priority') for v in state['workers'].values())
      if w['step']!=0 and base_needed and not base_reserved:
       rpc(w,'drain');w['draining']=True;w['drain_reason']='base-priority';save();continue
      choices=[t for t in pending() if t['step']==w['step']]
      if choices:
       job=dict(choices[0],lease=uuid.uuid4().hex);w['assignment']=job;save();rpc(w,'assign',assignment=job)
      elif not any(v.get('assignment') and v['step']==w['step'] for v in state['workers'].values() if not v.get('retired')):
       rpc(w,'drain');w['draining']=True
     STORE.observe(w['claim']['claim_token'],'RUNNING',detail=json.dumps(dict(phase=(w.get('progress') or {}).get('phase','STARTING'),root=w.get('root'),log_path=str(P/'workers'/sid/'eval.log'),status_path=str(P/'workers'/sid/'worker.status.json'),progress_path=str(P/'workers'/sid/'progress.json'),progress=w.get('progress'),completed=w.get('completed',0),last_progress_at=w.get('last_progress_at'),wandb_url=w.get('wandb_url'),assignment=w.get('assignment'))))
    except Exception as e:w['observation_error']=str(e)[:1000]
    save()
   ensure_publication(nodes)
   available=pending();busy={w['node']['name'] for w in state['workers'].values() if not w.get('retired')}
   external_rows=STORE.rows()
   active_resource_ids={r['resource_id'] for r in external_rows if r.get('resource_id') and r['state'] in ['LAUNCHING','RUNNING','UNKNOWN']}
   from staging_reservations import reservations
   staging=reservations()
   training_blockers=training_capacity_blockers(external_rows,load_registry(default_registry_path(DB)),DB.experiment_states(),time.time(),staging)
   state['v6e32_training_priority']=dict(checked_at=time.time(),waiting_for=training_blockers,policy='Launch spare rebecca v6e-32 inference only when all active training experiments have fresh running placements; completed and paused training excluded')
   lifecycle=DB.experiment_states().get(E)
   launch_enabled=lifecycle is None or lifecycle['lifecycle']=='ACTIVE'
   if available and launch_enabled and (source or (P/'runtime-bundle.json').exists()):
    for n in nodes:
     budget=state.setdefault('instance_retries',{}).setdefault(str(n['id']),{'failures_without_progress':0})
     if not retry_permitted(budget,n):continue
     if n.get('acceleratorType') not in ['v6e-8','v6e-32'] or n.get('state')!='READY' or n.get('health')!='HEALTHY' or n['name'] in busy or 'rebecca' not in n['name'].split('/')[-1].lower():continue
     if n.get('acceleratorType')=='v6e-8' and len(n.get('networkEndpoints',[]))!=1:continue
     try:
      # Resolve only already-registered existing capacity; never allocate or preempt.
      name=n['name'].split('/')[-1]
      with DB.transaction() as con:
       records=con.execute('SELECT id AS resource_id FROM resources').fetchall()
      ids=[r['resource_id'] for r in records if (DB.resource_observation_identity(r['resource_id']) or {}).get('tpu_name')==name]
      ids=[rid for rid in ids if not rid.startswith('jobman-recovery')] or ids
      if len(ids)!=1:raise RuntimeError('No unique registered resource for '+name)
      if n.get('acceleratorType')=='v6e-32':
       if training_blockers or name in staging:continue
       if zone(n) not in ['europe-west4-a','us-central1-b','us-east5-b'] or not name.startswith('rebecca') or len(n.get('networkEndpoints',[]))!=8:continue
       if ids[0] in active_resource_ids:continue
       probe="import glob,subprocess,json;d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);print(json.dumps(dict(idle=len(d)==4 and p.returncode==1 and not p.stdout and not p.stderr,devices=len(d),pids=p.stdout.decode() if hasattr(p.stdout,'decode') else str(p.stdout))))"
       proofs=[]
       for worker in range(8):proofs.append(json.loads(remote(n,'python3 -c '+shlex.quote(probe),worker=worker)))
       if not all(x.get('idle') for x in proofs):continue
       ident=str(n['id'])+'-v6e32'
       if ident not in STAGED:
        if ident not in STAGING:STAGING[ident]=POOL.submit(stage_v6e32,n)
        if not STAGING[ident].done():continue
        try:STAGING.pop(ident).result()
        except Exception:
         budget['failures_without_progress']+=1;state['recovery_failures']=budget['failures_without_progress'];save()
         if budget['failures_without_progress']>=5:
          budget['phase']='REPEATED_FAILURES_NO_PROGRESS'
         raise
        STAGED.add(ident)
       occupied={w['step'] for w in state['workers'].values() if not w.get('retired') and not w.get('draining')}
       # human233 excluded from v6e-32 (2026-09-23): the 8-host OfflineEngine run halts with 'unexpected peer ... different launch id'
       # once generation starts (hosts launch TPU programs in different orders); v6e-8 in us-east5 is the only validated path.
       choices=[t for t in pending() if t['step'] in [80,160,233]]
       if choices:launch_v6e32(n,ids[0],next((t for t in choices if t['step'] not in occupied),choices[0])['step'],source)
       continue
      probe="import glob,subprocess,json;d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True);print(json.dumps(len(d)==8 and p.returncode==1 and not p.stdout and not p.stderr))"
      if not json.loads(remote(n,'python3 -c '+shlex.quote(probe))):continue
      old=[] if n.get('acceleratorType')=='v6e-32' else [r for r in STORE.rows() if r['resource_id']==ids[0] and r['state'] in ['LAUNCHING','RUNNING','UNKNOWN']]
      for r in old:STORE.observe(r['claim_token'],'ABSENT',detail='Fresh all-device idle evidence before requested minishard launch; reconcile stale placement')
      if ids[0] in active_resource_ids:continue
      ident=str(n['id'])
      if ident not in STAGED:
       if ident not in STAGING:STAGING[ident]=POOL.submit(stage,n,source)
       if not STAGING[ident].done():continue
       try:STAGING.pop(ident).result()
       except Exception:
        budget['failures_without_progress']+=1;state['recovery_failures']=budget['failures_without_progress'];save()
        if budget['failures_without_progress']>=5:
         budget['phase']='REPEATED_FAILURES_NO_PROGRESS'
        raise
       STAGED.add(ident)
      occupied={w['step'] for w in state['workers'].values() if not w.get('retired') and not w.get('draining')}
      region=zone(n).rsplit('-',1)[0];choices=[t for t in pending() if (t['step']!=0 or region=='europe-west4') and (t['step']!='human233' or region=='us-east5' or human_receipt())]
      if choices:launch(n,ids[0],next((t for t in choices if t['step'] not in occupied),choices[0])['step'],source)
     except Exception as e:
      if 'rebecca' in n['name'].split('/')[-1].lower():state['capacity_errors'][n['name']]=dict(at=time.time(),error=str(e)[:1200])
   done=aggregate();state['updated_at']=time.time();save()
   if done and all(w.get('retired') for w in state['workers'].values()):DB.set_experiment_lifecycle(E,'COMPLETED',note='All requested evaluation minishards collected; '+str(P/'summary.json'));return
  except Exception as e:atomic(P/'controller-error.json',dict(at=time.time(),error=str(e),traceback=traceback.format_exc()))
  time.sleep(15)
if __name__=='__main__':main()
