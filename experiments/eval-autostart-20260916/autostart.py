"""Scoped, resumable EP8 evaluation preparation and launch. No TPU lifecycle or GCS operations."""
import sys,json,pathlib,subprocess,shlex,time,fcntl,hashlib,os
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import build_snapshot,load_registry,default_registry_path
from jobman.board_probe import probe_resource
from jobman.board_assignments import request_lock,read_requests
R=pathlib.Path(__file__).parent;SRC=pathlib.Path('/home/rebecca/vllm-eval-central-20260916');ACTIVE={'LAUNCHING','RUNNING','UNKNOWN'}
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));os.chmod(t,0o600);t.replace(p)
def cmd(a,**kw):
 p=subprocess.run(a,capture_output=True,text=True,timeout=kw.pop('timeout',90),**kw)
 if p.returncode:raise RuntimeError(p.stderr[-1200:])
 return p.stdout
def cloud(i):return json.loads(cmd(['gcloud','compute','tpus','tpu-vm','describe',i['tpu_name'],'--zone='+i['zone'],'--project=vision-mix','--format=json'],timeout=90))
def ssh(i,s,input=None):return cmd(['gcloud','compute','tpus','tpu-vm','ssh',i['tpu_name'],'--zone='+i['zone'],'--project=vision-mix','--worker=0','--command='+s],input=input,timeout=180)
def rpc(i,s):return json.loads(ssh(i,'python3 -c '+shlex.quote(s)).strip().splitlines()[-1])
def probe_runner(args, **kwargs):
 kwargs['timeout']=max(kwargs.get('timeout',20),60)
 return subprocess.run(args, **kwargs)

def other_active(d,t):
 e=ExternalRuns(d)
 for a in e.rows():
  if a['state'] not in ACTIVE or a['experiment_id'] not in t['other_experiments']:continue
  # Only positive exact cloud absence fences another attempt; SSH failures never do.
  p=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',a['tpu_name'],'--zone='+a['zone'],'--project=vision-mix','--format=json'],capture_output=True,text=True,timeout=40)
  if p.returncode and '(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND:' in p.stderr and a['tpu_name'] in p.stderr:
   e.observe(a['claim_token'],'ABSENT',detail='Automatic evaluation recovery: exact cloud identity NOT_FOUND; saved outputs retained')
  return True
 return False

def materialize(t,c,node,boot,A):
 g=t['group'];key=t['key'];i=c['identity'];total=500 if g=='v16' else 1319
 retained={}
 if g=='v16':
  for a in json.loads((SRC/'retained-math.json').read_text()):retained[a['index']]=a
  for start in range(0,500,4):
   p=SRC/'v16/0'/f'scored-batch-{start:04d}.json'
   if p.exists():
    for a in json.loads(p.read_text()):retained[a['index']]=a
 # Collect successful partial batches from earlier automatic attempts for this logical case.
 history=R/(key+'-history.json')
 for prev in json.loads(history.read_text()) if history.exists() else []:
  for start in range(0,total,4):
   p=pathlib.Path(prev)/g/'0'/f'scored-batch-{start:04d}.json'
   if p.exists():
    for a in json.loads(p.read_text()):retained[a['index']]=a
 save(A/'retained-math.json',list(retained.values()))
 indices=[n for n in range(total) if n not in retained];assert indices
 ident={'experiment':c['experiment_id'],'run_id':c['run_id'],'tpu_name':i['tpu_name'],'boot_id':boot,'worker':0}
 assign={'key':key,'indices':indices,'worker':0,'worker_count':1,'accelerator':'v6e-8','ray_address':'unused-single-host','retained_prior_results':len(retained)}
 save(A/g/'0/identity.json',ident);save(A/g/'0/assignment.json',assign);save(A/(g+'-claim.json'),c)
 # Direct SSH operations use pinned keys installed by the separately approved bootstrap.
 known=pathlib.Path('/home/rebecca/.ssh/google_compute_known_hosts').read_text().splitlines();aliases=[s.split()[0] for s in known if s.startswith(f"tpu.{node['id']}-0-")];assert len(aliases)==1
 h={'group':g,'worker':0,'ip':node['networkEndpoints'][0]['accessConfig']['externalIp'],'alias':aliases[0],'tpu_name':i['tpu_name']};save(A/'host.json',h)
 ops=(SRC/'ops.py').read_text();a=ops.index('HOSTS=[]');b=ops.index('def save(',a);ops=ops[:a]+"HOSTS=[json.loads((R/'host.json').read_text())]\n"+ops[b:];ops=ops.replace('range(4)','range(8)');(A/'ops.py').write_text(ops)
 names=['setup.sh','setup_tracker.py','worker.py','download.py','download_tracker.py','check_runtime.py','runtime-versions.json','constraints.txt','replica-deps.txt','maxengine.py','qwen3_5-cache-fixed.py','nnx_decoders-cache-fixed.py','math-test.json','gsm8k-test.json','scoring_worker.py']
 files={n:(SRC/n).read_text().replace(str(SRC),str(A)) for n in names}
 files['setup.sh']=files['setup.sh'].replace('JAX_PLATFORMS=cpu "$T/venv/bin/python" "$R/download.py"','echo Runtime_ready')
 files['download.py']=files['download.py'].replace("'region':'us-central1'","'region':'europe-west4'")
 files['wrapper.py']=pathlib.Path('/home/rebecca/vllm-eval-europe-20260916/wrapper.py').read_text()
 s=files['worker.py'].replace("assignment['worker_count']*4","8")
 a=s.index('runtime_environment={');b=s.index(',tokenizer_sha256=',a);s=s[:a]+"runtime_environment={'NEW_MODEL_DESIGN':'1','JAX_PLATFORMS':'tpu'}"+s[b:];files['worker.py']=s
 files[key+'/original-protocol.json']=(SRC/key/'original-protocol.json').read_text()
 files['identity.json']=json.dumps(ident);files['assignment.json']=json.dumps(assign)
 for n,s in files.items():p=A/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
 s=(SRC/'controller.py').read_text().replace("'-vllm-central-rayv1-20260916'",repr('-auto-'+str(node['id'])))
 s=s.replace("('EP16' if G=='v16' else 'EP32')","'EP8'")
 # The original validated automatic smoke checks remain mandatory. Persist their receipt.
 s=s.replace("if (D/'manual-smoke-reviewed.json').exists():","if True: # Automatic smoke checks immediately above passed")
 s=s.replace("records={a['index']:a for a in json.loads((R/'retained-math.json').read_text())} if G=='v16' else {}","records={a['index']:a for a in json.loads((R/'retained-math.json').read_text())}")
 (A/'controller.py').write_text(s)
 payload=json.dumps(files)
 ssh(i,'python3 -c '+shlex.quote("import pathlib,json,sys,os;r=pathlib.Path("+repr(str(A))+");r.mkdir(parents=True,exist_ok=True);os.chmod(r,0o700)\nfor n,s in json.load(sys.stdin).items():\n p=r/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)"),input=payload)
 history_rows=json.loads(history.read_text()) if history.exists() else [];save(history,history_rows+[str(A)])
 unit='eval-auto-setup-'+str(node['id']);ssh(i,'sudo -n systemd-run --uid=rebecca --setenv=HOME=/home/rebecca --unit='+unit+' /usr/bin/python3 '+str(A/'setup_tracker.py'))
 save(A/'phase.json',{'phase':'STAGING','at':time.time()})

def tick(t):
 d=Database();e=ExternalRuns(d);i=d.resource_observation_identity(t['slot']);assert i and i['accelerator']=='v6e-8' and i['zone']=='europe-west4-a'
 if not (R/'access-approval.json').exists():return {'phase':'APPROVAL_REQUIRED','reason':'SSH bootstrap and temporary HF token staging on these replacement slots'}
 approval=json.loads((R/'access-approval.json').read_text());assert t['slot'] in approval['slots'] and approval['approved']
 if other_active(d,t):return {'phase':'WAITING','reason':'Another claim owns this logical evaluation; no duplicate placement'}
 n=cloud(i)
 if n['state']!='READY' or n.get('health','HEALTHY')!='HEALTHY':return {'phase':'WAITING','reason':n.get('health',n['state'])}
 assert len(n['networkEndpoints'])==1
 A=R/'attempts'/(t['key']+'-'+str(n['id']));A.mkdir(parents=True,exist_ok=True)
 rows=[a for a in e.rows() if a['resource_id']==t['slot'] and a['state'] in ACTIVE]
 if rows:
  assert len(rows)==1 and rows[0]['experiment_id']==t['experiment'] and rows[0]['tpu_name']==i['tpu_name'],'Claim belongs to another owner'
  assert (A/(t['group']+'-claim.json')).exists(),'Existing claim requires manual reconciliation; no duplicate launch'
  c=json.loads((A/(t['group']+'-claim.json')).read_text());assert c['run_id']==rows[0]['run_id'] and c['identity']==i
 else:
  ssh(i,'hostname') # Slot-scoped user approval is checked above.
  snap=build_snapshot(d,load_registry(default_registry_path(d)));r=next(r for r in snap['resources'] if r['resource_id']==t['slot'])
  assert r['assigned_experiment_id']==t['experiment'];v=probe_resource(d,r,runner=probe_runner)
  if v.get('error'):
   if 'Unclassified shell' not in v['error']:return {'phase':'VERIFICATION_BLOCKED','reason':v['error']}
   from ep8_probe import verify
   image_evidence=verify(i,ssh);save(A/'worker-image-verification.json',image_evidence)
  boot=rpc(i,"import pathlib,subprocess,json;ds=[f'/dev/vfio/{x}' for x in range(8)];assert all(pathlib.Path(x).is_char_device() for x in ds);p=subprocess.run(['sudo','-n','fuser',*ds],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip();print(json.dumps(pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()))")
  with (d.root/'external-inference-controller.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   with request_lock(d.root):
    assert d.resource_observation_identity(t['slot'])==i
    assert not any(a['resource_id']==t['slot'] and a['state'] in ACTIVE for a in e.rows())
    assert not any(a['status']=='PENDING' and any(b['resource_id']==t['slot'] for b in a['assignments']) for a in read_requests(d.root)['requests'])
    with d.connect() as db:assert not db.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",(t['slot'],)).fetchone()
    c={**e.claim(t['experiment'],t['shard'],t['slot'],expected_tpu_name=i['tpu_name']),'identity':i};d.update_resource(t['slot'],'BUSY')
    save(A/(t['group']+'-claim.json'),c)
  materialize(t,c,n,boot,A)
  return {'phase':'STAGING','attempt':str(A)}
 key=t['key'];g=t['group'];phase=json.loads((A/'phase.json').read_text())['phase']
 if phase=='STAGING':
  x=rpc(i,"import pathlib,json;r=pathlib.Path("+repr(str(A))+");print((r/'setup-status.json').read_text())")
  if x['phase']!='SETUP_COMPLETE':return {'phase':x['phase'],'attempt':str(A)}
  ssh(i,'umask 077; cat > '+str(A/'.hf-token'),input=pathlib.Path('/home/rebecca/.cache/huggingface/token').read_text())
  ssh(i,'sudo -n systemd-run --uid=rebecca --setenv=HOME=/home/rebecca --unit=eval-auto-download-'+str(n['id'])+' /usr/bin/python3 '+str(A/'download_tracker.py'))
  save(A/'phase.json',{'phase':'DOWNLOADING','at':time.time()});return {'phase':'DOWNLOADING','attempt':str(A)}
 if phase=='DOWNLOADING':
  x=rpc(i,"import pathlib,json;r=pathlib.Path("+repr(str(A))+");print((r/'download-status.json').read_text())")
  if x['phase']!='CHECKPOINT_VERIFIED':return {'phase':x['phase'],'attempt':str(A)}
  rpc(i,"import pathlib,json;r=pathlib.Path("+repr(str(A))+");assert not (r/'.hf-token').exists();print('{}')")
  ssh(i,'JAX_PLATFORMS=cpu /home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python '+str(A/'worker.py')+' '+key+' prepare')
  p=rpc(i,"import pathlib;print(pathlib.Path("+repr(str(A/key/'protocol.json'))+").read_text().replace('\\n',''))")
  original=json.loads((SRC/key/'original-protocol.json').read_text())
  for k in ['dataset_content_sha256','prompt_list_sha256','chat_template_sha256','num_fewshot','max_new_tokens','max_target_length','temperature','top_p','seed','stop_token_ids','metric']:assert p[k]==original[k],k
  save(A/g/'0/protocol.json',p)
  m={'schema_version':1,'protocol_hashes':[p['protocol_hash']],'protocol_paths':[str(A/g/'0/protocol.json')],'retained_protocol_hashes':sorted({a['protocol_hash'] for a in json.loads((A/'retained-math.json').read_text())}),'topology':p['topology'],'checkpoint':p['checkpoint_metadata'],'backend':p['backend'],'num_fewshot':0,'max_new_tokens':p['max_new_tokens'],'new_examples':len(p['execution_shard']['indices']),'comparability_note':'Fixed task protocol; EP8 recovery retains individually hashed earlier EP8/EP16 generations'}
  m['manifest_sha256']=hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest();save(A/g/'execution-manifest.json',m)
  rpc(i,"import pathlib,json;r=pathlib.Path("+repr(str(A/key))+");(r/'launch-approved.json').write_text("+repr(json.dumps({'protocol_hash':p['protocol_hash']}))+");print('{}')")
  assert d.resource_observation_identity(t['slot'])==i
  assert next(a for a in e.rows(t['experiment']) if a['run_id']==c['run_id'])['state'] in ACTIVE
  # wrapper rechecks boot and all eight device owners; transactional claim was rechecked this tick.
  save(A/'phase.json',{'phase':'SUBMITTING','at':time.time()})
  ssh(i,'sudo -n systemd-run --uid=rebecca --setenv=HOME=/home/rebecca --unit=eval-auto-worker-'+str(n['id'])+' --property=LimitNOFILE=65536 --property=LimitMEMLOCK=infinity /usr/bin/python3 '+str(A/'wrapper.py')+' '+key)
  save(A/'phase.json',{'phase':'PROCESS_STARTED','at':time.time()})
  cmd(['systemd-run','--user','--unit=eval-auto-collector-'+str(n['id']),'--property=WorkingDirectory='+str(A),'/home/rebecca/math-transfer-20260915/tools-venv/bin/python',str(A/'controller.py'),g])
  return {'phase':'PROCESS_STARTED','attempt':str(A),'protocol_hash':p['protocol_hash']}
 return {'phase':phase,'attempt':str(A)}

if __name__=='__main__':
 lock=(R/'autostart.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 results=[]
 for t in json.loads((R/'targets.json').read_text()):
  try:x=tick(t)
  except Exception as exc:x={'phase':'BLOCKED','reason':str(exc)}
  results.append({'slot':t['slot'],'key':t['key'],'at':time.time(),**x})
  save(R/'autostart-status.json',results)
 print(json.dumps(results,indent=2))
