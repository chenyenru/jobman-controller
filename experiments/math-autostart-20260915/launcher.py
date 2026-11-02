"""Scoped MATH SFT workload adapter. No capacity creation or training takeover."""
import contextlib,fcntl,hashlib,json,os,shlex,shutil,subprocess,sys,tarfile,time,traceback
from pathlib import Path
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry
from jobman.board_assignments import request_lock
from jobman.board_activity import publish_workload_observation
import yaml
A=Path(__file__).parent
LIVE={'LAUNCHING','RUNNING','UNKNOWN'}
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def atomic(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
 with t.open('w') as f:os.chmod(t,0o600);json.dump(x,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
 fd=os.open(p.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
def run(args,timeout=120,input=None):
 p=subprocess.run(args,input=input,capture_output=True,text=True,timeout=timeout)
 if p.returncode:raise RuntimeError(p.stderr[-1800:])
 return p.stdout
class Wait(Exception):pass
class Blocked(Exception):pass
class ScoringMismatch(Exception):pass
class Adapter:
 def __init__(self,family):
  self.d=A/family;self.j=read(self.d/'job.json');self.db=Database();self.store=ExternalRuns(self.db);self.exp=self.j['experiment'];self.family=family;self.root=self.j['root'];self.batch=self.j['devices'];self.out=family+'-sft';self.wb=None
  self.ref=read(self.d/'reference-protocol.json');self.data=read(self.d/'bundle/test.json');self.claim=read(self.d/'claim.json');self.p=read(self.d/'protocol.json')
 def status(self,phase,**kw):
  atomic(self.d/'status.json',dict(phase=phase,observed_at=time.time(),experiment=self.exp,**kw))
 def cloud(self,i):
  p=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',i['tpu_name'],'--project='+i['project'],'--zone='+i['zone'],'--format=json'],capture_output=True,text=True,timeout=90)
  if p.returncode:
   if 'NOT_FOUND' in p.stderr or 'was not found' in p.stderr:return {'state':'NOT_FOUND'}
   raise Wait('Cloud observation failed: '+p.stderr[-600:])
  x=json.loads(p.stdout)
  if x['state']=='READY':
   if x['acceleratorType']!=self.j['accelerator'] or len(x.get('networkEndpoints',[]))!=1:raise Blocked('Unexpected physical topology')
  return x
 def ssh(self,code,i=None,timeout=180):
  i=i or self.claim['identity']
  return run(['gcloud','compute','tpus','tpu-vm','ssh',i['tpu_name'],'--project='+i['project'],'--zone='+i['zone'],'--worker=0','--command='+code],timeout)
 def rpc(self,code,i=None,python='python3'):
  return json.loads(self.ssh(python+' -c '+shlex.quote(code),i).strip().splitlines()[-1])
 def idle(self,i):
  devices=[f'/dev/vfio/{n}' for n in range(8)] if self.family=='qwen' else [f'/dev/accel{n}' for n in range(4)]
  code="import pathlib,subprocess,json;ds="+repr(devices)+";assert all(pathlib.Path(d).is_char_device() for d in ds),'Missing devices';p=subprocess.run(['sudo','-n','fuser',*ds],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip(),'Devices occupied or idle unverified';print(json.dumps({'boot_id':pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'checked_at':__import__('time').time()}))"
  return self.rpc(code,i)
 @contextlib.contextmanager
 def lock(self):
  with (self.db.root/'external-inference-controller.lock').open('a') as f:
   fcntl.flock(f,fcntl.LOCK_EX)
   with request_lock(self.db.root):yield
 def eligible(self,rid,identity=None):
  i=self.db.resource_observation_identity(rid)
  if not i or i.get('accelerator')!=self.j['accelerator'] or not i.get('tpu_name'):return False
  if identity is not None and i!=identity:return False
  mapping=read(self.db.root/'board-resource-assignments.json',{})
  if rid in mapping and mapping[rid].get('experiment_id')!=self.exp:return False
  b=yaml.safe_load((self.db.root/'control-board.yaml').read_text())
  if any(e['id']!=self.exp and rid in e.get('assigned_resource_ids',[]) for e in b['experiments']):return False
  if any(r['state'] in LIVE and (r['resource_id']==rid or r['experiment_id']==self.exp) for r in self.store.rows()):return False
  with self.db.connect() as c:
   if c.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','BLOCKED','CANCELLED','ARCHIVED')",(rid,)).fetchone():return False
  resource=dict(self.db.resource(rid))
  if resource.get('current_job'):return False
  return True
 def cleanup_assignment(self,c):
  # Called only for a positively fenced terminal attempt, under both locks.
  assert next(x for x in self.store.rows(self.exp) if x['run_id']==c['run_id'])['state'] in {'LOST','SUCCEEDED'}
  bp=self.db.root/'control-board.yaml';b=yaml.safe_load(bp.read_text());rid=c['resource_id']
  for e in b['experiments']:
   if e['id']==self.exp:e['assigned_resource_ids']=[r for r in e.get('assigned_resource_ids',[]) if r!=rid]
  BoardRegistry.model_validate(b);t=bp.with_suffix('.tmp-math-auto');t.write_text(yaml.safe_dump(b,sort_keys=False));os.replace(t,bp)
  mp=self.db.root/'board-resource-assignments.json';m=read(mp,{})
  if m.get(rid,{}).get('experiment_id')==self.exp:
   del m[rid];atomic(mp,m)
 def acquire(self):
  if any(r['state'] in LIVE for r in self.store.rows(self.exp)):raise Wait('Existing logical experiment placement is still owned; no duplicate')
  with self.db.connect() as c:rids=[r['id'] for r in c.execute("SELECT r.id FROM resources r JOIN queues q ON q.name=r.queue_name WHERE json_extract(q.config_json,'$.tpu.accelerator')=? ORDER BY r.updated_at DESC",(self.j['accelerator'],))]
  retry=read(self.d/'candidate-backoff.json',{});notes=[];checked=0
  for rid in rids:
   if not self.eligible(rid):continue
   i=self.db.resource_observation_identity(rid)
   if retry.get(rid,{}).get('identity')==i and retry[rid]['until']>time.time():continue
   checked+=1
   try:
    x=self.cloud(i)
    if x['state']!='READY':raise Wait('Cloud '+x['state'])
    self.status('VERIFYING_AVAILABLE_TPU',resource_id=rid,tpu=i['tpu_name'])
    idle=self.idle(i)
    with self.lock():
     if not self.eligible(rid,i):raise Wait('Ownership changed before claim')
     if time.time()-idle['checked_at']>120:raise Wait('Idle evidence expired')
     shards=self.db.experiment_shards(self.exp);pending=[r for r in shards if r['status']=='PENDING'];assert len(pending)==1
     self.db.set_experiment_lifecycle(self.exp,'ACTIVE',note='User authorized automatic matched MATH SFT evaluation on verified idle compatible TPUs.')
     r=self.store.claim(self.exp,pending[0]['shard_id'],rid,expected_tpu_name=i['tpu_name'])
     self.claim={'run_id':r['run_id'],'claim_token':r['claim_token'],'experiment_id':self.exp,'resource_id':rid,'identity':i,'boot_id':idle['boot_id'],'created_at':time.time()}
     atomic(self.d/'claim.json',self.claim);atomic(self.d/'attempts'/r['run_id']/'claim.json',self.claim)
     bp=self.db.root/'control-board.yaml';b=yaml.safe_load(bp.read_text())
     for e in b['experiments']:
      if e['id']==self.exp:
       e['assigned_resource_ids']=[rid];e['allowed_regions']=sorted(set(e.get('allowed_regions',[])+[i['zone'].rsplit('-',1)[0]]))
     BoardRegistry.model_validate(b);t=bp.with_suffix('.tmp-math-auto');t.write_text(yaml.safe_dump(b,sort_keys=False));os.replace(t,bp)
     mp=self.db.root/'board-resource-assignments.json';m=read(mp,{});m[rid]={'experiment_id':self.exp,'identity':i,'observed_at':time.time(),'request_id':'math-sft-autostart-20260915','reason':'User authorized automatic launch; verified exact topology and all devices idle'};atomic(mp,m);self.db.update_resource(rid,'BUSY')
    self.status('CLAIMED_FOR_STAGING',resource_id=rid,tpu=i['tpu_name']);return
   except (Wait,RuntimeError,subprocess.TimeoutExpired) as e:
    notes.append({'resource_id':rid,'reason':str(e)[-500:]});retry[rid]={'identity':i,'until':time.time()+300};atomic(self.d/'candidate-backoff.json',retry)
   if checked>=3:break
  raise Wait('Waiting for compatible unreserved capacity; '+json.dumps(notes))
 def fence_check(self):
  r=next(x for x in self.store.rows(self.exp) if x['run_id']==self.claim['run_id'])
  if r['state']=='SUCCEEDED':return 'DONE'
  if r['state']=='LOST':
   with self.lock():self.cleanup_assignment(self.claim)
   self.claim=None;(self.d/'claim.json').unlink();return 'LOST'
  x=self.cloud(self.claim['identity'])
  if x['state'] in {'NOT_FOUND','DELETING','PREEMPTED','TERMINATED','STOPPED'}:
   self.store.observe(r['claim_token'],'ABSENT',detail=json.dumps({'phase':'WAITING_FOR_CAPACITY','cause':'Exact claimed TPU '+x['state'],'cached_batches':len(self.cached())}))
   raise Wait('Confirmed lost TPU; waiting for claim fencing before replacement')
  if x['state']!='READY':raise Wait('Claimed TPU is '+x['state'])
  if self.db.resource_observation_identity(self.claim['resource_id'])!=self.claim['identity']:raise Blocked('Resource identity changed without previous claim being fenced')
  return 'READY'
 def wb_start(self):
  if self.wb:return
  import wandb
  self.wb=wandb.init(entity='yec01764',project='math-transfer',id=self.j['wandb_id'],name=self.family+' SFT MATH500 zero-shot 2048-new auto-resume',resume='allow',dir=str(self.d),config={'automatic_recovery':True,'job_manifest':self.j})
  atomic(self.d/'wandb.json',{'id':self.wb.id,'url':self.wb.url})
 def attempt(self):return self.d/'attempts'/self.claim['run_id']
 def stage(self):
  self.wb_start();a=self.attempt();receipt=a/'staged.json'
  if receipt.exists():return
  self.status('STAGING',tpu=self.claim['identity']['tpu_name'])
  root=self.root
  identity=dict(run_id=self.claim['run_id'],experiment=self.exp,tpu_name=self.claim['identity']['tpu_name'],boot_id=self.claim['boot_id'],worker=0,variant='sft',range_start=0,range_end=500)
  # Never overlay a worker directory from an uncertain live attempt.
  self.rpc("import pathlib,json; p=pathlib.Path("+repr(root)+");p.mkdir(parents=True,exist_ok=True);f=p/'run-identity.json';assert not f.exists() or json.loads(f.read_text())['run_id']=="+repr(self.claim['run_id'])+";print('{}')")
  files={n:(self.d/'bundle'/n).read_text() for n in self.j['assets']}
  assert all(hashlib.sha256(files[n].encode()).hexdigest()==h for n,h in self.j['assets'].items())
  files.update({'run-identity.json':json.dumps(identity),'logging.json':json.dumps(read(self.d/'wandb.json'))})
  # Transfer only an HF download token; W&B credentials remain on the controller.
  from huggingface_hub import get_token
  token=get_token();assert token,'Missing authorized Hugging Face token'
  files['.hf-token']=token
  code="import pathlib,json,os,sys;p=pathlib.Path("+repr(root)+");x=json.load(sys.stdin)\nfor n,v in x.items():\n f=p/n;f.write_text(v);os.chmod(f,0o600)\n"
  i=self.claim['identity'];args=['gcloud','compute','tpus','tpu-vm','ssh',i['tpu_name'],'--project='+i['project'],'--zone='+i['zone'],'--worker=0','--command=python3 -c '+shlex.quote(code)]
  run(args,input=json.dumps(files));atomic(receipt,{'staged_at':time.time(),'assets':self.j['assets']})
 def unit(self,phase):return 'math-auto-'+self.family+'-'+self.claim['run_id'][:10]+'-'+phase
 def launch(self,phase):
  p=self.attempt()/(phase+'-launch.json');unit=self.unit(phase)
  if p.exists():return
  with self.lock():
   assert self.db.resource_observation_identity(self.claim['resource_id'])==self.claim['identity']
   assert next(x for x in self.store.rows(self.exp) if x['run_id']==self.claim['run_id'])['state'] in LIVE
   # Worker systemd StartTransientUnit is atomic by unique name. A receipt is
   # written before submission; uncertain launches are inspected, never duplicated.
   atomic(p,{'phase':'SUBMITTING','unit':unit,'at':time.time()})
   args=['/usr/bin/python3',self.root+'/setup_tracker.py','setup'] if phase=='setup' else ['/usr/bin/python3',self.root+'/wrapper.py','sft',phase]
   cmd=['sudo','-n','systemd-run','--uid=rebecca','--setenv=HOME=/home/rebecca','--unit='+unit,'--property=LimitNOFILE=65536','--property=LimitMEMLOCK=infinity',*args]
   self.ssh(shlex.join(cmd));atomic(p,{'phase':'SUBMITTED','unit':unit,'at':time.time()})
 def observe(self):
  names=['setup-status.json','wrapper-status.json',self.out+'/progress.json',self.out+'/completed.json',self.out+'-smoke/progress.json']
  code="import pathlib,json,subprocess;p=pathlib.Path("+repr(self.root)+");x={n:json.loads((p/n).read_text()) for n in "+repr(names)+" if (p/n).exists()};x['boot_id']=pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip();x['units']={}\n"
  code+="for n in "+repr([self.unit(x) for x in ['setup','smoke','full']])+":\n r=subprocess.run(['systemctl','show',n,'--property=LoadState,ActiveState,SubState,Result'],capture_output=True,text=True);x['units'][n]=dict(l.split('=',1) for l in r.stdout.splitlines() if '=' in l)\nprint(json.dumps(x))"
  x=self.rpc(code);atomic(self.attempt()/'observation.json',x)
  for phase in ['setup','smoke','full']:
   receipt=read(self.attempt()/(phase+'-launch.json'))
   if receipt:
    u=x['units'].get(self.unit(phase),{})
    if u.get('ActiveState')=='failed':raise Blocked('Tracked '+phase+' service failed; inspect its durable worker log')
    finished = (phase=='setup' and x.get('setup-status.json',{}).get('phase')=='SETUP_COMPLETE' and x['setup-status.json'].get('exit_code')==0) or (phase in {'smoke','full'} and x.get('wrapper-status.json',{}).get('mode')==phase and x['wrapper-status.json'].get('phase') in {'SMOKE_GENERATED','COMPLETE'} and x['wrapper-status.json'].get('exit_code')==0) or (phase=='smoke' and (self.attempt()/'smoke-reviewed.json').exists())
    if u.get('LoadState')=='not-found' and not finished and time.time()-receipt.get('at',0)>300:raise Blocked('Uncertain '+phase+' launch did not produce a tracked service; no duplicate submission')
  if x['boot_id']!=self.claim['boot_id']:raise Blocked('TPU rebooted; old attempt requires positive ownership reconciliation')
  for n in ['setup-status.json','wrapper-status.json']:
   if n in x and x[n]['run_id']!=self.claim['run_id']:raise Blocked('Worker run identity mismatch')
  return x
 def validate_protocol(self,p):
  h=p['protocol_hash'];assert canonical({k:v for k,v in p.items() if k!='protocol_hash'})==h
  allowed={'variant','checkpoint_step','checkpoint','checkpoint_hf_source','resolved_cli_overrides','evaluator_sha256','protocol_hash','runtime_versions','python_version','kv_cache_dtype','kvcache_source_sha256'}
  for k,v in self.ref.items():
   if k not in allowed:assert p[k]==v,('Protocol mismatch',k)
  norm=lambda a:[v for v in a if not v.startswith(('load_parameters_path=','tokenizer_path='))]
  assert norm(p['resolved_cli_overrides'])==norm(self.ref['resolved_cli_overrides'])
  assert p['variant']=='sft' and p['checkpoint_step']==self.j['checkpoint']['step']
  assert p['checkpoint_hf_source']['repo']==self.j['checkpoint']['repo'] and p['checkpoint_hf_source']['revision']==self.j['checkpoint']['revision']
  assert p['evaluator_sha256']==self.j['evaluator_sha256']
  assert p['kv_cache_dtype']=='bfloat16'
  if 'runtime_versions' in self.ref:assert p['runtime_versions']==self.ref['runtime_versions']
  else:
   expected=json.loads((A/'gemma/reference-protocol.json').read_text())['runtime_versions'];assert p['runtime_versions']==expected
  assert p['python_version']=='3.12.14'
  if self.p:assert self.p==p,'Attempt protocol differs from cached generations'
 def prepare(self):
  if (self.attempt()/'protocol-verified.json').exists():return
  cmd=shlex.join([self.j['runtime']+'/.venv/bin/python',self.root+'/eval_'+self.family+'.py','--variant','sft','--prepare'])
  p=json.loads(self.ssh('JAX_PLATFORMS=cpu '+cmd));self.validate_protocol(p);self.p=p
  atomic(self.d/'protocol.json',p);atomic(self.attempt()/'protocol.json',p)
  self.wb_start();self.wb.config.update(p,allow_val_change=False);self.wb.save(str(self.d/'protocol.json'),base_path=str(self.d),policy='now')
  atomic(self.attempt()/'protocol-verified.json',{'protocol_hash':p['protocol_hash'],'at':time.time()})
 def score_rows(self,rows,indices):
  sys.path.insert(0,'/home/rebecca/math-transfer-20260915')
  from eval_qwen import number,equivalent
  assert [r['index'] for r in rows]==indices
  mismatches=[]
  for r in rows:
   d=self.data[r['index']];assert r['question']==d['question'] and r['reference']==d['answer'] and r['protocol_hash']==self.p['protocol_hash']
   assert r['generated_tokens']==len(r['completion_token_ids'])<=2048
   assert not any(t in self.p['stop_token_ids'] for t in r['completion_token_ids'])
   if r['finish_reason']=='length':assert len(r['completion_token_ids'])==2048 and r['stop_token_id'] is None
   else:assert r['finish_reason']=='stop' and r['stop_token_id'] in self.p['stop_token_ids'] and len(r['completion_token_ids'])<2048
   pred=number(r['generated_text']);gold=number(r['reference']);assert gold
   correct=equivalent(pred,gold);parsed=str(pred) if pred else None
   if correct!=r['correct'] or parsed!=r['predicted_number']:mismatches.append({'index':r['index'],'worker_correct':r['correct'],'controller_correct':correct,'worker_parsed':r['predicted_number'],'controller_parsed':parsed})
  if mismatches:raise ScoringMismatch(json.dumps(mismatches))
 def smoke(self):
  p=self.attempt()/'smoke-reviewed.json'
  if p.exists():return
  code="import pathlib,json;from transformers import AutoTokenizer;r=pathlib.Path("+repr(self.root)+");p=r/"+repr(self.out+'-smoke')+";protocol=json.loads((p/'protocol.json').read_text());rows=[json.loads(l) for l in (p/'batch-0000.jsonl').read_text().splitlines()];tok=AutoTokenizer.from_pretrained("+repr(self.root+'/qwen-assets' if self.family=='qwen' else self.j['memory']+'/hf')+",local_files_only=True)\n"
  if self.family=='gemma':code+="tok.chat_template=(r/'chat_template.jinja').read_text()\n"
  code+="for a in rows:\n expected=tok.apply_chat_template([{'role':'user','content':a['question']+'\\nPlease reason step by step, and put your final answer within \\\\boxed{}.'}],tokenize=False,add_generation_prompt=True)\n assert a['prompt']==expected and len(tok.encode(expected,add_special_tokens=False))==a['prompt_length']\n assert tok.decode(a['completion_token_ids'],skip_special_tokens=True)==a['generated_text']\nprint(json.dumps({'rows':rows,'protocol':protocol,'runtime':json.loads((p/'resolved-config.json').read_text())}))"
  e=self.rpc(code,python='JAX_PLATFORMS=cpu '+self.j['runtime']+'/.venv/bin/python');assert e['protocol']==self.p
  c=e['runtime'];assert c['max_target_length']==4096 and c['max_prefill_predict_length']==2048 and c['ici_expert_parallelism']==self.batch and c['ici_tensor_parallelism']==1 and c['quantize_kvcache'] is False
  assert 'bfloat16' in str(c['dtype']) and 'bfloat16' in str(c['weight_dtype'])
  self.score_rows(e['rows'],list(range(self.batch)));assert any(r['generated_text'].strip() for r in e['rows'])
  review={'approved_for_full':True,'protocol_hash':self.p['protocol_hash'],'examples':self.batch,'reviewed_at':time.time(),'checks':'Exact native rendered prompts, token/decode roundtrip, completion slicing evaluator assertions, native stops, cap, precision/topology and independent scoring. No accuracy threshold.'}
  atomic(self.attempt()/'smoke-evidence.json',e);atomic(p,review)
  self.rpc("import pathlib,json;p=pathlib.Path("+repr(self.root+'/'+self.out+'-smoke/smoke-reviewed.json')+");p.write_text("+repr(json.dumps(review))+");print('{}')")
 def cached(self):
  return {s:self.d/'batches'/f'batch-{s:04d}.jsonl' for s in range(0,500,self.batch) if (self.d/'batches'/f'batch-{s:04d}.jsonl').exists()}
 def restore(self):
  marker=self.attempt()/'restored.json'
  if marker.exists():return
  files={p.name:p.read_text() for p in self.cached().values()}
  # Smoke is separately measured, so old production is never selected by score.
  code="import pathlib,json,sys,os;p=pathlib.Path("+repr(self.root+'/'+self.out)+");files=json.load(sys.stdin)\nfor n,v in files.items():\n f=p/n;assert not f.exists() or f.read_text()==v;t=p/(n+'.restore');t.write_text(v);os.replace(t,f)\n"
  i=self.claim['identity'];run(['gcloud','compute','tpus','tpu-vm','ssh',i['tpu_name'],'--project='+i['project'],'--zone='+i['zone'],'--worker=0','--command=python3 -c '+shlex.quote(code)],input=json.dumps(files))
  atomic(marker,{'cached_batches':len(files),'at':time.time()})
 def sync(self,x):
  progress=x.get(self.out+'/progress.json',{});done=progress.get('completed',0)
  missing=[s for s in range(0,done,self.batch) if s not in self.cached()]
  if missing:
   code="import pathlib,json;p=pathlib.Path("+repr(self.root+'/'+self.out)+");print(json.dumps({s:(p/f'batch-{s:04d}.jsonl').read_text() for s in "+repr(missing)+" if (p/f'batch-{s:04d}.jsonl').exists()}))"
   for s,text in self.rpc(code).items():
    s=int(s);rows=[json.loads(l) for l in text.splitlines()]
    # Preserve raw output before scoring, including evidence needed to diagnose disagreements.
    raw=self.d/'raw-batches'/f'batch-{s:04d}.jsonl';raw.parent.mkdir(exist_ok=True)
    if raw.exists():assert raw.read_text()==text,'Conflicting generation batch'
    else:
     tmp=raw.with_suffix('.tmp')
     with tmp.open('w') as f:f.write(text);f.flush();os.fsync(f.fileno())
     os.replace(tmp,raw)
    try:self.score_rows(rows,list(range(s,min(s+self.batch,500))))
    except ScoringMismatch as error:
     atomic(self.d/'scoring-disagreements'/f'batch-{s:04d}.json',{'protocol_hash':self.p['protocol_hash'],'mismatches':json.loads(str(error)),'raw_batch':str(raw),'final_score_verified':False})
    p=self.d/'batches'/f'batch-{s:04d}.jsonl';p.parent.mkdir(exist_ok=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:f.write(text);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p);fd=os.open(p.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
  rows=[json.loads(l) for p in self.cached().values() for l in p.read_text().splitlines()]
  if rows and len(rows)!=read(self.d/'cached-progress.json',{}).get('completed'):
   self.wb_start();self.wb.log({'completed':len(rows),'correct':sum(r['correct'] for r in rows),'accuracy':sum(r['correct'] for r in rows)/len(rows)})
   atomic(self.d/'cached-progress.json',{'completed':len(rows),'observed_at':time.time()})
  return rows
 def finish(self,rows):
  self.score_rows(rows,list(range(500)));idle=self.idle(self.claim['identity']);assert idle['boot_id']==self.claim['boot_id']
  p=self.d/'generations.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
  result={'phase':'VERIFIED_COMPLETE','correct':sum(r['correct'] for r in rows),'total':500,'metric':'mathematical_equivalence','accuracy':sum(r['correct'] for r in rows)/500,'truncated':sum(r['finish_reason']=='length' for r in rows),'extraction_failures':sum(r['predicted_number'] is None for r in rows),'num_fewshot':0,'max_new_tokens':2048,'checkpoint':self.j['checkpoint'],'protocol_hash':self.p['protocol_hash'],'generations_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'wandb_url':self.wb.url,'observed_at':time.time()}
  atomic(self.d/'verified-summary.json',result)
  arc=self.d/'completed-evaluation.tar'
  with tarfile.open(arc,'w') as t:
   for n in ['protocol.json','generations.jsonl','verified-summary.json']:t.add(self.d/n,arcname=n)
  for durable in [p,arc]:
   with durable.open('rb') as stream:os.fsync(stream.fileno())
  self.wb.summary.update(result);self.wb.save(str(p),base_path=str(self.d),policy='now')
  with self.lock():
   assert self.db.resource_observation_identity(self.claim['resource_id'])==self.claim['identity']
   self.store.observe(self.claim['claim_token'],'SUCCEEDED',detail=json.dumps(result),output_uri=str(arc),output_checksum=hashlib.sha256(arc.read_bytes()).hexdigest())
   self.cleanup_assignment(self.claim);self.db.update_resource(self.claim['resource_id'],'IDLE');self.db.set_experiment_lifecycle(self.exp,'COMPLETED',note='All 500 generations durably saved and independently verified.')
  self.wb.finish();self.status('VERIFIED_COMPLETE',result=result)
 def tick(self):
  if read(self.d/'status.json',{}).get('phase') in {'BLOCKED','VERIFIED_COMPLETE'}:return
  state=self.db.experiment_states().get(self.exp)
  if not state or state['lifecycle']!='ACTIVE':raise Wait('Experiment is not ACTIVE; respecting board lifecycle')
  if shutil.disk_usage(self.d).free<80*1024**2:raise Wait('Controller needs at least 80 MiB free for durable results')
  if not self.claim:self.acquire()
  check=self.fence_check()
  if check=='DONE':self.status('VERIFIED_COMPLETE');return
  if check=='LOST':raise Wait('Old claim fenced; replacement eligible next cycle')
  self.stage();self.launch('setup');x=self.observe();setup=x.get('setup-status.json',{})
  if setup.get('phase')=='SETUP_FAILED':raise Blocked('Checkpoint/runtime setup failed; inspect '+str(self.attempt()/'observation.json'))
  if setup.get('phase')!='SETUP_COMPLETE':self.status('STAGING',tpu=self.claim['identity']['tpu_name'],evidence=setup);return
  self.prepare();self.launch('smoke');x=self.observe();s=x.get('wrapper-status.json',{})
  if s.get('phase')=='FAILED':raise Blocked('Evaluation process failed; retained claim and cached batches')
  if not (self.attempt()/'smoke-reviewed.json').exists():
   if s.get('phase')!='SMOKE_GENERATED':self.status('SMOKE_RUNNING',evidence=s);return
   self.smoke()
  self.restore();self.launch('full');x=self.observe();s=x.get('wrapper-status.json',{});rows=self.sync(x)
  p=x.get(self.out+'/progress.json',{});detail={'phase':p.get('phase','PROCESS_SUBMITTED'),'progress':{'completed':p.get('completed',0),'total':500},'progress_observed_at':p.get('observed_at'),'wandb_urls':[read(self.d/'wandb.json')['url']],'controller_cached':len(rows)}
  active=s.get('phase')=='PROCESS_ACTIVE' and time.time()-s.get('heartbeat_at',0)<90
  observed_run=self.store.observe(self.claim['claim_token'],'RUNNING' if active else 'UNKNOWN',detail=json.dumps(detail));publish_workload_observation(self.db,observed_run,self.claim['identity'],state='RUNNING' if active else 'UNKNOWN',detail=detail,observed_at=time.time())
  self.status(detail['phase'],completed=p.get('completed',0),cached=len(rows),tpu=self.claim['identity']['tpu_name'])
  if s.get('phase')=='FAILED':raise Blocked('Production failed; retained durable completed batches')
  if s.get('phase')=='COMPLETE' and len(rows)==500:self.wb_start();self.finish(rows)
def main():
 a=Adapter(sys.argv[1]);lock=(a.d/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  try:a.tick()
  except Wait as e:a.status('WAITING',reason=str(e))
  except (subprocess.TimeoutExpired,RuntimeError) as e:a.status('OBSERVATION_RETRY',reason=str(e)[-1800:])
  except Exception as e:a.status('BLOCKED',reason=repr(e),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
  if read(a.d/'status.json',{}).get('phase')=='VERIFIED_COMPLETE':return
  time.sleep(60)
if __name__=='__main__':main()
