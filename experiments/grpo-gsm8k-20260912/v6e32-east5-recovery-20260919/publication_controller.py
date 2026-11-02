"""Independent CPU publication continuation; never starts or stops training."""
import base64,fcntl,json,os,shlex,subprocess,time,traceback
from pathlib import Path
import controller as training
P=Path(__file__).parent
REPO='dureduck/gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1'
PYTHON='/home/rebecca/grpo-gsm8k-runtime/venv/bin/python'
STATE=P/'publication-state.json'
KEYS=('model_name','batch_size','train_micro_batch_size','rollout_micro_batch_size','num_batches','learning_rate_schedule_steps','learning_rate','seed','rl','weight_dtype','dtype','mu_dtype','grad_dtype','max_prefill_predict_length','max_target_length','decode_sampling_temperature','decode_sampling_top_k','decode_sampling_nucleus_p','reward_exact_answer','reward_white_space_format_match','reward_exact_format_match','reward_partial_format_match','load_parameters_path','checkpoint_dir')

def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)

def checkpoint(node,step):
 code="""import json,pathlib,sys,urllib.request
from google.cloud import storage
q=json.load(sys.stdin);z=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode();assert z.split('/')[-1].rsplit('-',1)[0]=='us-east5'
p=pathlib.Path(q['root'])/(q['job']+'.worker-0.audit/resolved-trainer.json');cfg=json.loads(p.read_text());directory=cfg['checkpoint_dir'].rstrip('/')+'/actor';assert directory.startswith(q['output'].rstrip('/')+'/')
b=storage.Client().bucket('rebecca_east5');b.reload();assert b.location.upper()=='US-EAST5';blob=b.blob(directory.split('/',3)[3].rstrip('/')+'/'+str(q['step'])+'/_CHECKPOINT_METADATA')
if not blob.exists():print(json.dumps({'committed':False}));sys.exit(0)
m=json.loads(blob.download_as_bytes());ok=bool(m.get('commit_timestamp_nsecs')) and {'model_params','optimizer_state'}<=set(m.get('item_handlers',{}));print(json.dumps({'committed':ok,'checkpoint_dir':directory,'config':{k:cfg[k] for k in q['keys'] if k in cfg},'metadata_generation':blob.generation}))
"""
 q=dict(root=str(P),job=training.PLAN['job_id'],output=training.PLAN['output_uri'],step=step,keys=KEYS)
 v=subprocess.run(training.ssh(node,0)+['JAX_PLATFORMS=cpu '+PYTHON+' -c '+shlex.quote(code)],input=json.dumps(q),capture_output=True,text=True,timeout=60)
 if v.returncode:raise RuntimeError(v.stderr[-1500:])
 return json.loads(v.stdout)

def poll(upload):
 code="""import pathlib,json,sys,base64,subprocess
q=json.load(sys.stdin);r=pathlib.Path(q['root']);files={}
for name in ['publication.json','inventory.json','operations.pickle','status.json','receipt.json']:
 p=r/name
 if p.exists():files[name]=base64.b64encode(p.read_bytes()).decode()
x=subprocess.run(['systemctl','is-active','--quiet',q['unit']]);print(json.dumps(dict(active=x.returncode==0,files=files)))
"""
 x=training.remote(upload['node'],0,code,dict(root=upload['root'],unit=upload['unit']),timeout=90)
 dest=P/'publication-backups'/str(upload['step']);dest.mkdir(parents=True,exist_ok=True)
 for name,value in x['files'].items():
  assert name in {'publication.json','inventory.json','operations.pickle','status.json','receipt.json'}
  p=dest/name;t=p.with_suffix('.tmp');t.write_bytes(base64.b64decode(value));t.replace(p)
 x['status']=json.loads((dest/'status.json').read_text()) if (dest/'status.json').exists() else {}
 x['receipt']=json.loads((dest/'receipt.json').read_text()) if (dest/'receipt.json').exists() else None
 return x

def launch(node,step,config):
 root=P/'publications'/str(step);unit='gemma-rlvr-hf-'+training.PLAN['job_id']+'-'+str(step)
 # Only this approved destination receives the personal token, via SSH stdin.
 token=Path('/home/rebecca/.cache/huggingface/token').read_text().strip();assert token
 backup=P/'publication-backups'/str(step)
 files={'publish_checkpoint.py':base64.b64encode((P/'publish_checkpoint.py').read_bytes()).decode()}
 for name in ['inventory.json','operations.pickle']:
  p=backup/name
  if p.exists():files[name]=base64.b64encode(p.read_bytes()).decode()
 code="""import pathlib,sys,json,base64,os,subprocess
q=json.load(sys.stdin);r=pathlib.Path(q['root']);r.mkdir(parents=True,exist_ok=True,mode=0o700);os.chmod(r,0o700)
assert subprocess.run(['systemctl','is-active','--quiet',q['unit']]).returncode!=0
assert not (r/'receipt.json').exists(),'Receipt already exists; collect it instead'
for name,value in q['files'].items():(r/name).write_bytes(base64.b64decode(value))
(r/'publication.json').write_text(json.dumps(q['configuration'],indent=2));p=r/'.hf-token';fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600);os.fchmod(fd,0o600)
with os.fdopen(fd,'w') as f:f.write(q['token'])
cmd=['sudo','-n','systemd-run','--collect','--uid=rebecca','--unit='+q['unit'],'--property=WorkingDirectory='+str(r),'--property=Nice=15','--property=LimitNOFILE=1048576','--property=StandardOutput=append:'+str(r/'publication.log'),'--property=StandardError=append:'+str(r/'publication.log'),'--setenv=JAX_PLATFORMS=cpu',q['python'],'-u',str(r/'publish_checkpoint.py')]
_unit=next(x.split('=',1)[1] for x in cmd if x.startswith('--unit='))
subprocess.run((['sudo','-n'] if 'sudo' in cmd else [])+['systemctl']+(['--user'] if '--user' in cmd else [])+['reset-failed',_unit],capture_output=True,text=True)
v=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert v.returncode==0,v.stderr;print('{}')
"""
 training.remote(node,0,code,dict(root=str(root),unit=unit,files=files,configuration=config,token=token,python=PYTHON),timeout=90)
 return dict(node=node,step=step,root=str(root),unit=unit,configuration=config,started_at=time.time())

def main():
 lock=(P/'publication.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 s=json.loads(STATE.read_text()) if STATE.exists() else dict(repo=REPO,receipts=[],phase='WAITING_FOR_COMMITTED_CHECKPOINT')
 while True:
  try:
   plan=json.loads((P/'plan.json').read_text())
   if plan.get('checkpoint_publication',{}).get('enabled',True) is False:
    s['phase']='PAUSED_BY_USER';atomic(STATE,dict(s,at=time.time()));return
   ts=json.loads((P/'controller-state.json').read_text());a=ts.get('attempt');upload=s.get('upload')
   if upload:
    try:x=poll(upload)
    except Exception:
     old=upload['node'];v=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',old['name'].split('/')[-1],'--project=vision-mix','--zone=us-east5-b','--format=json'],capture_output=True,text=True,timeout=45)
     if not(v.returncode and 'NOT_FOUND' in v.stderr):raise
     s['phase']='WAITING_FOR_REPLACEMENT_WORKER'
     if a and str(a['node']['id'])!=str(old['id']) and ts.get('last_optimizer_step',0)>0:
      s['upload']=launch(a['node'],upload['step'],upload['configuration']);s['phase']='UPLOAD_RECOVERED'
     atomic(STATE,dict(s,at=time.time()));time.sleep(60);continue
    s['upload_status']=x['status']
    if x['receipt']:
     receipt=x['receipt'];assert receipt['repo']==REPO and receipt['step']==upload['step'] and receipt['integrity_verified']
     if not any(r['step']==receipt['step'] for r in s['receipts']):s['receipts'].append(receipt)
     s['last_publication_at']=receipt['finished_at'];s.pop('upload');s['phase']='WAITING_FOR_NEXT_CHECKPOINT'
     if receipt['step']==233:s['phase']='COMPLETE';atomic(STATE,dict(s,at=time.time()));return
    elif not x['active']:
     s['phase']='PENDING_DIAGNOSIS';s['error']=x['status'].get('error','Publication service exited');atomic(STATE,dict(s,at=time.time()));return
    else:s['phase']='UPLOADING'
   if not s.get('upload') and a:
    step=int(ts.get('last_optimizer_step',0));published={r['step'] for r in s['receipts']}
    due=step>0 and step not in published and (not published or step==233 or time.time()-s.get('last_publication_at',0)>=3600)
    if due:
     q=checkpoint(a['node'],step)
     if q['committed']:
      config=dict(step=step,repo=REPO,checkpoint_dir=q['checkpoint_dir'],resume_configuration=dict(resolved_training=q['config'],completed_optimizer_updates=step,consumed_training_prompts=step*32,maxtext_revision='cc79eb8b0172849875f9dd767946113dc9c40d28',restore_verified=False))
      atomic(P/'publication-backups'/str(step)/'publication.json',config)
      s['upload']=launch(a['node'],step,config);s['phase']='UPLOADING'
     else:s['phase']='WAITING_FOR_COMMITTED_CHECKPOINT'
   s.pop('observation_error',None);atomic(STATE,dict(s,at=time.time()))
  except Exception as e:
   s['observation_error']=str(e)[:1500];atomic(STATE,dict(s,at=time.time()))
  time.sleep(60)
if __name__=='__main__':main()
