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
marker=r/(q['phase']+'-dispatch-r2.json')
if marker.exists():raise ValueError('Single-use dispatch already recorded; inspect existing attempt')
subprocess.run(['python3',str(r/'device_guard.py')],check=True,timeout=30)
if q['phase']=='training':
 pre=json.loads((r/'config-preflight.json').read_text());assert pre['run_id']==q['run'] and pre['state']=='EXACT_CONFIG_VALIDATED_NO_TRAINER_CREATED'
 assert pre['boot_id']==pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
 assert time.time()-pre['at']<180
job=q['job'] if q['phase']=='training' else q['job']+'-config-r2'
prefix=r/(job+'.worker-0')
cmd=[str(w/'venv/bin/python'),str(r/'tracked_entry.py'),'--log',str(prefix)+'.log','--status',str(prefix)+'.status.json','--run-id',q['run'],'--job-id',job,'--worker','0','--total-steps','233','--wandb-project','gemma4-gsm8k-distilled-sft','--wandb-run-name',q['job'],'--']
cmd+=['bash',str(r/'smoke_r2.sh')] if q['phase']=='training' else [str(w/'venv/bin/python'),str(r/'resolve_config_r2.py')]
record=dict(run_id=q['run'],at=time.time(),state='DISPATCH_MAY_START',phase=q['phase'],job=job)
with marker.open('x') as f:json.dump(record,f);f.flush();os.fsync(f.fileno())
unit='gemma-europe-r2-'+q['phase']+'-'+q['run']
command=['sudo','-n','systemd-run','--unit='+unit,'--uid=rebecca','--property=RuntimeMaxSec=5400','--property=WorkingDirectory='+str(r)]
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
  assert json.loads((R/'topology-resume-validation.json').read_text())['state']=='CPU_TOPOLOGY_RESUME_PASSED'
  assert (R/'training-staged.json').exists()
  deadline=time.time()+3600;state('WAITING_FOR_VERIFIED_HF_IMPORT')
  while time.time()<deadline:
   t=for_claim(c['run_id']);s=read(t,R/'hf-import/east-status.json')
   if s['phase']=='COMPLETE':break
   if s['phase']=='FAILED':raise RuntimeError('HF import failed: '+s.get('error','unknown'))
   time.sleep(45)
  else:raise TimeoutError('Bounded checkpoint import wait expired')
  (R/'europe-import-receipt.json').write_text(json.dumps(read(t,R/'hf-import/east-import-receipt.json'),indent=2)+'\n')
  for phase in ['config','training']:
   idle();t=for_claim(c['run_id'])
   q=dict(root=str(R),work=W,run=c['run_id'],job=JOB,phase=phase,env=env)
   receipt=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=90));(R/(phase+'-dispatch-receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n');state(phase.upper()+'_DISPATCHED',receipt=receipt)
   if phase=='training':break
   for _ in range(40):
    time.sleep(15);s=read(t,R/(JOB+'-config-r2.worker-0.status.json'))
    if s['state']=='SUCCEEDED':
     pre=read(t,R/'config-preflight.json');(R/'config-preflight.json').write_text(json.dumps(pre,indent=2)+'\n');break
    if s['state']=='FAILED':raise RuntimeError('Exact configuration preflight failed; inspect tracked config log')
   else:raise TimeoutError('Exact configuration preflight timed out')
  state('TRAINING_PROCESS_DISPATCHED_OPTIMIZER_PROGRESS_UNVERIFIED')
 except Exception as e:
  state('BLOCKED_INSPECT_BEFORE_RETRY',error=type(e).__name__+': '+str(e));raise
