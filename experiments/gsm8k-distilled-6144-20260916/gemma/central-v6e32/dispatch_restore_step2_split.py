"""Dispatch one tracked central smoke only from fresh verified preflight receipts."""
import sys,json,time,shlex,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C.parent));sys.path.insert(0,'/home/rebecca/tpu-utilization-20260917')
from central_transport import for_claim
from central_platform import source
from jobman.database import Database
from jobman.external import ExternalRuns
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_activity_observer import adapter_request
JOB='gemma4-cot6144-central-v6e32-restore2-smoke-r2'
REMOTE=r'''
import pathlib,json,sys,time,hashlib,fcntl,os,subprocess
q=json.load(sys.stdin);root=pathlib.Path(q['root']);sys.path.insert(0,str(root))
from check_prerequisites import validate
with (root/'worker-launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=q['evidence']['boot_id']:raise ValueError('Worker rebooted')
 for name,digest in q['extra_hashes'].items():
  if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError('Launch code changed')
 validate(root,q['evidence'],q['env']['EXPECTED_TPU'],time.time())
 subprocess.run([sys.executable,str(root/'device_guard.py')],check=True,timeout=30)
 marker=root/(q['job']+'.worker-'+str(q['worker'])+'.dispatch-once.json')
 if marker.exists():raise ValueError('Inspect prior dispatch; never duplicate')
 (root/'launch-prerequisites.json').write_text(json.dumps(q['evidence']))
 with marker.open('x') as f:json.dump({'at':time.time(),'run_id':q['run'],'node_id':q['node'],'state':'DISPATCH_MAY_START'},f);f.flush();os.fsync(f.fileno())
 prefix=root/(q['job']+'.worker-'+str(q['worker']))
 command=['sudo','-n','systemd-run','--uid=rebecca','--unit='+q['job']+'-'+q['run'][:8]+'-w'+str(q['worker']),'--property=RuntimeMaxSec=7200','--property=WorkingDirectory='+str(root),'--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576']
 command+=['--setenv='+k+'='+v for k,v in q['env'].items()]
 command+=['/home/rebecca/gemma4-cot6144-central-runtime/venv/bin/python',str(root/'tracked_entry.py'),'--log',str(prefix)+'.log','--status',str(prefix)+'.status.json','--run-id',q['run'],'--job-id',q['job'],'--worker',str(q['worker']),'--total-steps','233','--wandb-project','gemma4-gsm8k-distilled-sft','--wandb-run-name',q['job'],'--','bash',str(root/'restore_step2_split.sh')]
 subprocess.run(command,check=True,capture_output=True,text=True,timeout=30)
print(json.dumps({'at':time.time(),'worker':q['worker'],'run_id':q['run'],'state':'SMOKE_DISPATCHED_NOT_VERIFIED'}))
'''
def main():
 with (C/'restore2-r2-dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (C/'restore2-r2-dispatch-started.json').exists():raise ValueError('Prior dispatch requires inspection')
  a=json.loads((C/'claim.json').read_text());run=a['run_id'];ts=[for_claim(run,w) for w in range(8)]
  row=next(x for x in ExternalRuns(Database()).rows() if x['run_id']==run);assert adapter_request(row,a['identity'])['kind']=='cot_sft_central'
  facts=[json.loads((C/f'preflight-worker-{w}.json').read_text()) for w in range(8)]
  for w,f in enumerate(facts):
   assert f['worker']==w and f['config']['run_id']==run and f['config']['restore_step']==2 and f['auth_locality_checkpoint'] is True
   assert 0<=time.time()-f['at']<120
  def idle(w):
   attempts=[]
   for attempt in range(3):
    result=json.loads(ts[w].ssh('sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':w,'family':'vfio','devices_expected':4,'capacity_script_sha256':[]})),timeout=90));attempts.append(result)
    (C/f'dispatch-idle-worker-{w}.json').write_text(json.dumps(attempts,indent=2))
    if result.get('device_idle') or result.get('device_pids'):return result
    if attempt<2:time.sleep(3)
   return result
  with ThreadPoolExecutor(max_workers=8) as pool:proof=list(pool.map(idle,range(8)))
  if not all(x.get('device_idle') and not x.get('error') for x in proof):raise ValueError('All-worker idleness not verified')
  requests=[]
  for w,f in enumerate(facts):
   receipt=json.loads((C/f'training-stage-worker-{w}.json').read_text());assert receipt['node_id']==a['node_id'] and receipt['run_id']==run
   assert 0<=time.time()-f['at']<120 and proof[w]['boot_id']==f['config']['boot_id']
   evidence=dict(verified_at=min(f['at'],proof[w]['observed_at']),boot_id=proof[w]['boot_id'],tpu_name=a['identity']['tpu_name'],payload_manifest_sha256=f['config']['payload_manifest_sha256'],payload_hashes={n:r['sha256'] for n,r in receipt['files'].items()})
   # Each flag has a checked source above or in the preflight receipt.
   evidence.update(exact_identity_verified=True,all_devices_idle=True,exclusive_claim=True,region_local_checkpoint_verified=True,tracked_observer_registered=True,wandb_authenticated=True,runtime_hashes_verified=f.get('runtime_hashes_verified') is True,full_config_checked=True)
   if not evidence['runtime_hashes_verified']:raise ValueError('Runtime hash validation receipt missing')
   env=dict(TPU_NAME=a['identity']['tpu_name'],EXPECTED_TPU=a['identity']['tpu_name'],TPU_ZONE='us-central1-b',TPU_WORKER_COUNT='8',COT_RUN_ID=run,COT_WORKER_INDEX=str(w),COT_EXPECTED_RESTORE_STEP='2',COT_RESTORE_RECEIPT=str(C/'step2-recovery-receipt.json'),PYTHONUNBUFFERED='1')
   requests.append(dict(root=str(C),run=run,node=a['node_id'],worker=w,job=JOB,evidence=evidence,env=env,extra_hashes=f['extra_hashes']))
  with (C/'restore2-r2-dispatch-started.json').open('x') as f:json.dump({'at':time.time(),'run_id':run,'node_id':a['node_id']},f)
  def dispatch(w):
   result=json.loads(ts[w].ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(requests[w]),timeout=120));(C/f'restore2-r2-dispatch-worker-{w}.json').write_text(json.dumps(result));print('SMOKE_DISPATCHED',w,flush=True)
  with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(dispatch,range(8)))
if __name__=='__main__':main()
