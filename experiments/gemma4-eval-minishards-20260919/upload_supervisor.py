"""Preserve the upload prerequisite across evaluation TPU replacement."""
import sys,json,time,shlex,subprocess,base64,fcntl
from pathlib import Path
from controller import remote,cloud,atomic,RT
P=Path(__file__).parent;U=Path('/home/rebecca/gemma4-checkpoint-upload-20260919');R=Path('/home/rebecca/gemma4-cot6144-eval-20260919');BACK=P/'upload-backup';BACK.mkdir(exist_ok=True)
PRIMARY='rebecca-europe-west4-a-v6e8-machine-2-r-ra9bd5c228341fd600ece'
NAMES=['upload.py','README.md','status.json','completed.json']+[f'{kind}-{step}.{ext}' for step in [80,160,233] for kind,ext in [('operations','pickle'),('receipt','json')]]
INPUTS=[f'upload-{kind}-{step}.json' for step in [80,160,233] for kind in ['inventory','source']]
def backup(n):
 code="""import pathlib,json,base64,subprocess,sys
q=json.load(sys.stdin);out={}
for group,root in [('upload',q['u']),('inputs',q['r'])]:
 for name in q[group]:
  p=pathlib.Path(root)/name
  if p.exists():out[group+'/'+name]=base64.b64encode(p.read_bytes()).decode()
p=subprocess.run(['systemctl','is-active','--quiet','gemma-cot6144-hf-upload-20260919']);bundle=pathlib.Path('/home/rebecca/gemma4-eval-minishards-20260919/runtime-bundle.json');print(json.dumps(dict(files=out,active=p.returncode==0,runtime_bundle=json.loads(bundle.read_text()) if bundle.exists() else None)))
"""
 x=json.loads(remote(n,'python3 -c '+shlex.quote(code),dict(u=str(U),r=str(R),upload=NAMES,inputs=INPUTS),timeout=60))
 if x.get('runtime_bundle'):
  receipt=x['runtime_bundle'];assert receipt['bucket_region'].upper()=='EUROPE-WEST4' and receipt['uri'].startswith('gs://rebecca_europe_west4/afterpretraining/evaluation-runtime/');atomic(P/'runtime-bundle.json',receipt)
 for name,v in x['files'].items():
  assert name in ['upload/'+n for n in NAMES]+['inputs/'+n for n in INPUTS]
  p=BACK/name;p.parent.mkdir(exist_ok=True);t=p.with_suffix('.tmp');t.write_bytes(base64.b64decode(v));t.replace(p)
 completed=BACK/'upload/completed.json'
 if completed.exists():
  receipts=json.loads(completed.read_text());assert {x['step'] for x in receipts}=={80,160,233} and all(x['integrity_verified'] and x['repo']=='dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916' for x in receipts);atomic(P/'upload-receipts.json',receipts)
 return x

def recover(n):
 assert all((BACK/'inputs'/name).exists() for name in INPUTS),'Cached generation-pinned source manifests required'
 token=(Path('/home/rebecca/.cache/huggingface/token')).read_text().strip()
 files={str(U/name):base64.b64encode((BACK/'upload'/name).read_bytes()).decode() for name in NAMES if name not in ['status.json','completed.json'] and (BACK/'upload'/name).exists()}
 files.update({str(R/name):base64.b64encode((BACK/'inputs'/name).read_bytes()).decode() for name in INPUTS})
 code="""import pathlib,json,sys,base64,subprocess,os
q=json.load(sys.stdin);u=pathlib.Path(q['u']);u.mkdir(exist_ok=True,mode=0o700)
assert subprocess.run(['systemctl','is-active','--quiet','gemma-cot6144-hf-upload-20260919']).returncode!=0
for name,value in q['files'].items():
 p=pathlib.Path(name);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(base64.b64decode(value))
p=u/'.hf-token';fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
with os.fdopen(fd,'w') as f:f.write(q['token'])
cmd=['sudo','-n','systemd-run','--collect','--uid=rebecca','--unit=gemma-cot6144-hf-upload-20260919','--property=WorkingDirectory='+str(u),'--property=Nice=10','--property=LimitNOFILE=1048576','--property=StandardOutput=append:'+str(u/'upload.log'),'--property=StandardError=append:'+str(u/'upload.log'),'--setenv=JAX_PLATFORMS=cpu',q['python'],'-u',str(u/'upload.py')]
_unit=next(x.split('=',1)[1] for x in cmd if x.startswith('--unit='))
subprocess.run((['sudo','-n'] if 'sudo' in cmd else [])+['systemctl']+(['--user'] if '--user' in cmd else [])+['reset-failed',_unit],capture_output=True,text=True)
p=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert p.returncode==0,p.stderr;print('{}')
"""
 remote(n,'python3 -c '+shlex.quote(code),dict(u=str(U),files=files,token=token,python=RT+'/venv/bin/python'),timeout=60)

def main():
 lock=(P/'upload-supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 sp=P/'upload-supervisor-state.json';state=json.loads(sp.read_text()) if sp.exists() else dict(name=PRIMARY,failures_without_progress=0,last_bytes=0)
 while True:
  try:
   nodes=cloud();current=next((n for n in nodes if n['name'].endswith('/'+state['name'])),None)
   if current:
    x=backup(current);status_path=BACK/'upload/status.json';status=json.loads(status_path.read_text()) if status_path.exists() else {};state['upload']=status
    progress=(status.get('step',0),status.get('bytes',0))
    if list(progress)>state.get('last_progress',[0,0]):state['failures_without_progress']=0;state['last_progress']=list(progress)
    if (P/'upload-receipts.json').exists():state['phase']='COMPLETE';atomic(sp,dict(state,at=time.time()));return
    state['phase']='UPLOADING' if x['active'] else 'PENDING_DIAGNOSIS'
    if not x['active']:
     state['error']=status.get('error','Upload service exited');atomic(sp,dict(state,at=time.time()));return
   else:
    q=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',state['name'],'--project=vision-mix','--zone=europe-west4-a','--format=json'],capture_output=True,text=True,timeout=45)
    if not(q.returncode and 'NOT_FOUND' in q.stderr):raise RuntimeError('Uploader observation unavailable; no duplicate launched')
    if state['failures_without_progress']>=3:state['phase']='PENDING_RECOVERY_PAUSED';atomic(sp,dict(state,at=time.time()));return
    workers=json.loads((P/'state.json').read_text())['workers'];candidates=[n for n in nodes if n['state']=='READY' and any(str(w['node']['id'])==str(n['id']) and not w.get('retired') for w in workers.values())]
    state['phase']='WAITING_FOR_PREPARED_EUROPE_WORKER'
    if candidates:
     recover(candidates[0]);state['name']=candidates[0]['name'].split('/')[-1];state['failures_without_progress']+=1;state['phase']='UPLOAD_RECOVERED'
   atomic(sp,dict(state,at=time.time()))
  except Exception as e:atomic(sp,dict(state,at=time.time(),observation_error=str(e)[:1500]))
  time.sleep(60)
if __name__=='__main__':main()
