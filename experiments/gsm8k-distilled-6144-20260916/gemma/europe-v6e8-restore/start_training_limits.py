"""Bounded continuation on the exact claimed Europe TPU; never duplicate dispatch."""
import sys,json,shlex,time,fcntl,subprocess
from pathlib import Path
R=Path(__file__).parent;sys.path.insert(0,str(R));from transport import for_claim
W='/home/rebecca/gemma4-cot6144-europe-v6e8-runtime';JOB='gemma4-cot6144-europe-v6e8-restore1'
c=json.loads((R/'claim.json').read_text())
env=dict(COT_RUN_ID=c['run_id'],COT_WORKER_INDEX='0',COT_EXPECTED_RESTORE_STEP='1',COT_RESTORE_RECEIPT=str(R/'hf-import/east-import-receipt.json'),COT_MODE='smoke',MAXTEXT_ROOT=W+'/maxtext',JAX_PLATFORMS='tpu',WANDB_MODE='online',WANDB_PROJECT='gemma4-gsm8k-distilled-sft',WANDB_ENTITY='yec01764',WANDB_RUN_ID=JOB,TOKENIZERS_PARALLELISM='false',TPU_NAME=c['identity']['tpu_name'],TPU_ZONE='europe-west4-a',TPU_WORKER_COUNT='1')
REMOTE=r'''
import json,sys,os,pathlib,subprocess,time,fcntl,hashlib
q=json.load(sys.stdin);r=pathlib.Path(q['root']);w=pathlib.Path(q['work'])
lock=(r/'launch-controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
status=json.loads((w/'bootstrap-status.json').read_text());assert status['run_id']==q['run'] and status['exit_code']==0
for name,sha in json.loads((r/'payload-manifest-r2.json').read_text()).items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==sha,name
marker=r/(q['phase']+'-dispatch-limits.json')
if marker.exists():raise ValueError('Memory-lock repair already dispatched; inspect before retry')
previous=json.loads((r/(q['job']+'.worker-0.status.json')).read_text())
assert previous['state']=='FAILED' and previous['exit_code']==-6 and previous['optimizer_step'] is None
assert not pathlib.Path('/proc/'+str(previous['child_pid'])).exists()
import shutil
for suffix in ('.status.json','.log'):
 old=r/(q['job']+'.worker-0'+suffix);backup=old.with_name(old.name+'.failed-nofile')
 assert not backup.exists();shutil.copy2(old,backup)
subprocess.run(['python3',str(r/'device_guard.py')],check=True,timeout=30)
job=q['job'] if q['phase']=='training' else q['job']+'-config-r2'
prefix=r/(job+'.worker-0')
cmd=[str(w/'venv/bin/python'),str(r/'tracked_entry.py'),'--log',str(prefix)+'.log','--status',str(prefix)+'.status.json','--run-id',q['run'],'--job-id',job,'--worker','0','--total-steps','233','--wandb-project','gemma4-gsm8k-distilled-sft','--wandb-run-name',q['job'],'--']
cmd+=['bash',str(r/'smoke_r2.sh')] if q['phase']=='training' else [str(w/'venv/bin/python'),str(r/'resolve_config_r2.py')]
record=dict(run_id=q['run'],at=time.time(),state='DISPATCH_MAY_START',phase=q['phase'],job=job)
with marker.open('x') as f:json.dump(record,f);f.flush();os.fsync(f.fileno())
unit='gemma-europe-limits-'+q['phase']+'-'+q['run']
command=['sudo','-n','systemd-run','--unit='+unit,'--uid=rebecca','--property=RuntimeMaxSec=5400','--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576','--property=WorkingDirectory='+str(r)]
command+=['--setenv='+k+'='+v for k,v in q['env'].items()];command+=cmd
subprocess.run(command,check=True,capture_output=True,text=True,timeout=30)
print(json.dumps(dict(record,unit=unit,state='DISPATCHED')))
'''
def state(phase,**kw):
 out=dict(at=time.time(),run_id=c['run_id'],phase=phase,**kw);p=R/'continuation.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(p);print(json.dumps(out),flush=True)
def read(t,path):return json.loads(t.ssh('cat '+shlex.quote(str(path)),timeout=60))
def idle():
 subprocess.run([sys.executable,str(R/'inspect_target.py')],check=True,timeout=100,stdout=subprocess.DEVNULL)
 e=json.loads((R/'idle.json').read_text());assert e['worker']['device_idle'] and not e['worker'].get('error') and time.time()-e['worker']['observed_at']<60
with (R/'continuation.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  idle();t=for_claim(c['run_id'])
  imported=read(t,R/'hf-import/east-status.json')
  assert imported['phase']=='COMPLETE' and imported['files_imported']==312
  q=dict(root=str(R),work=W,run=c['run_id'],job=JOB,phase='training',env=env)
  result=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=90))
  (R/'training-direct-dispatch-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
  state('TRAINING_DISPATCHED',standalone_preflight_skipped_per_user=True,receipt=result)
 except Exception as e:
  state('DIRECT_LAUNCH_BLOCKED',error=type(e).__name__+': '+str(e));raise
