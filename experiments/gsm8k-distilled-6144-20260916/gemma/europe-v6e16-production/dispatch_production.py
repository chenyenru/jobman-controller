import json,sys,shlex,time,netrc,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent
from transport import for_claim
from jobman.database import Database
from jobman.external import ExternalRuns
JOB='gemma4-cot6144-europe-v6e16-production-20260918-r1'
REMOTE=r'''
import sys,json,pathlib,subprocess,hashlib,os,fcntl
q=json.load(sys.stdin);r=pathlib.Path(q['root']);work=pathlib.Path('/home/rebecca/gemma4-cot6144-central-runtime')
lock=(r/'production-launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
s=json.loads((work/'bootstrap-status.json').read_text())
if s.get('run_id')!=q['run'] or s.get('exit_code')!=0:raise ValueError('Pinned runtime not installed for this attempt')
for name,digest in json.loads((r/'payload-manifest.json').read_text()).items():
 if hashlib.sha256((r/name).read_bytes()).hexdigest()!=digest:raise ValueError('Staged payload changed: '+name)
subprocess.run(['python3',str(r/'device_guard.py')],check=True,timeout=30)
# Authenticate only the explicitly enabled W&B destination.
p=pathlib.Path('/home/rebecca/.netrc')
if p.is_symlink():raise ValueError('Credential path is a symlink')
if p.exists():
 import netrc
 a=netrc.netrc(str(p)).authenticators('api.wandb.ai')
 if not a or a[0]!=q['login'] or a[2]!=q['password']:raise ValueError('Existing W&B login differs')
else:
 fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\n login '+q['login']+'\n password '+q['password']+'\n')
marker=r/'production-dispatched.json'
if marker.exists():raise ValueError('Existing dispatch requires inspection; no duplicate')
prefix=r/(q['job']+'.worker-'+str(q['worker']))
env=dict(COT_RUN_ID=q['run'],COT_WORKER_INDEX=str(q['worker']),COT_EXPECTED_RESTORE_STEP='1',COT_RESTORE_RECEIPT=str(r/'europe-import-receipt.json'),COT_MODE='production',MAXTEXT_ROOT=str(work/'maxtext'),JAX_PLATFORMS='tpu',WANDB_MODE='online',WANDB_PROJECT='gemma4-gsm8k-distilled-sft',WANDB_ENTITY='yec01764',WANDB_RUN_ID=q['job'],TOKENIZERS_PARALLELISM='false',TPU_NAME=q['tpu'],TPU_ZONE='europe-west4-a',TPU_WORKER_COUNT='4',PYTHONUNBUFFERED='1')
unit='gemma-sft-europe16-'+q['run'][:12]+'-w'+str(q['worker'])
command=['sudo','-n','systemd-run','--uid=rebecca','--unit='+unit,'--property=WorkingDirectory='+str(r),'--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576']
command+=['--setenv='+k+'='+v for k,v in env.items()]
command += [str(work/'venv/bin/python'),str(r/'tracked_entry.py'),'--log',str(prefix)+'.log','--status',str(prefix)+'.status.json','--run-id',q['run'],'--job-id',q['job'],'--worker',str(q['worker']),'--total-steps','233','--wandb-project','gemma4-gsm8k-distilled-sft','--wandb-run-name',q['job'],'--','bash',str(r/'production.sh')]
record=dict(run_id=q['run'],worker=q['worker'],unit=unit,phase='DISPATCH_MAY_START')
with marker.open('x') as f:json.dump(record,f);f.flush();os.fsync(f.fileno())
subprocess.run(command,check=True,capture_output=True,text=True,timeout=30)
print(json.dumps(dict(record,phase='PRODUCTION_DISPATCHED')))
'''
def main():
 claim=json.loads((C/'claim.json').read_text());auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
 ts=[for_claim(claim['run_id'],w) for w in range(4)]
 # Resolve all runtime results before starting any worker.
 for t in ts:
  status=json.loads(t.ssh('cat /home/rebecca/gemma4-cot6144-central-runtime/bootstrap-status.json',timeout=45))
  if status.get('exit_code')!=0 or status.get('run_id')!=claim['run_id']:raise ValueError('Runtime setup not complete')
 def one(w):
  q=dict(root=str(C),run=claim['run_id'],worker=w,job=JOB,tpu=claim['identity']['tpu_name'],login=auth[0],password=auth[2])
  got=json.loads(ts[w].ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=120))
  (C/f'production-dispatch-{w}.json').write_text(json.dumps(got));print('PRODUCTION_DISPATCHED',w,flush=True)
 with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one,range(4)))
if __name__=='__main__':main()
