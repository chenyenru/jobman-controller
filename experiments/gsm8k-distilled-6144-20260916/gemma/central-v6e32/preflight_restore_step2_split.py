"""Stage exact launch additions and run bounded tracked eight-worker config validation."""
import sys,json,shlex,hashlib,base64,time,netrc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C.parent));sys.path.insert(0,'/home/rebecca/tpu-utilization-20260917')
from central_transport import for_claim
from central_platform import source
import stage_bootstrap
RUN=json.loads((C/'claim.json').read_text())['run_id'];WORK='/home/rebecca/gemma4-cot6144-central-runtime';JOB='gemma4-cot6144-central-v6e32-config-restore2-r2'
REMOTE=r'''
import json,sys,pathlib,os,subprocess,time,hashlib
q=json.load(sys.stdin);root=pathlib.Path(q['root']);work=pathlib.Path(q['work'])
status=json.loads((work/'bootstrap-status.json').read_text())
if status['run_id']!=q['run'] or status['exit_code']!=0:raise ValueError('Setup binding differs')
# Only the approved W&B login; no ambient credential bundle.
p=pathlib.Path('/home/rebecca/.netrc')
if p.is_symlink():raise ValueError('Credential destination symlink')
if p.exists():
 import netrc
 a=netrc.netrc(str(p)).authenticators('api.wandb.ai')
 if not a or a[0]!=q['login'] or a[2]!=q['password']:raise ValueError('Existing W&B login differs; preserve it')
else:
 fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\n login '+q['login']+'\n password '+q['password']+'\n')
for name,sha in q['extra_hashes'].items():
 if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:raise ValueError('Launch addition changed')
env=os.environ.copy();env.update(COT_RUN_ID=q['run'],COT_WORKER_INDEX=str(q['worker']),COT_EXPECTED_RESTORE_STEP='2',COT_RESTORE_RECEIPT=str(root/'step2-recovery-receipt.json'),JAX_PLATFORMS='tpu',MAXTEXT_ROOT=str(work/'maxtext'),WANDB_MODE='online',WANDB_PROJECT='gemma4-gsm8k-distilled-sft',WANDB_ENTITY='yec01764',WANDB_RUN_ID='gemma4-cot6144-central-v6e32-restore2-smoke-r2',TOKENIZERS_PARALLELISM='false')
probe="import wandb,json;from google.cloud import storage;assert wandb.Api(timeout=20).viewer is not None;b=storage.Client().bucket('rebecca_central1');b.reload(timeout=30);assert b.location.upper()=='US-CENTRAL1';m=json.loads(b.blob('afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1/0/_CHECKPOINT_METADATA').download_as_bytes(timeout=30));assert m.get('item_handlers') and m.get('commit_timestamp_nsecs');print('AUTH_LOCALITY_CHECKPOINT_VERIFIED')"
subprocess.run([str(work/'venv/bin/python'),'-c',probe],env=env,check=True,capture_output=True,text=True,timeout=90)
runtime_probe="import importlib.metadata,importlib.util,pathlib,hashlib,json,platform; p=pathlib.Path(importlib.util.find_spec('tunix').submodule_search_locations[0])/'sft/sharding_utils.py'; print(json.dumps({'python':platform.python_version(),'distributions':{d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions()},'patch_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))"
actual=json.loads(subprocess.check_output([str(work/'venv/bin/python'),'-c',runtime_probe],text=True,timeout=45))
expected=json.loads((root/'runtime-setup/runtime-installed-provenance.json').read_text())
if actual['python']!=expected['python'] or actual['patch_sha256']!=expected['sharding_sha256']:raise ValueError('Runtime Python/patch changed')
for record in expected['distributions']:
 if actual['distributions'].get(record['name'].lower().replace('_','-'))!=record['version']:raise ValueError('Runtime version changed: '+record['name'])
prefix=root/(q['job']+'.worker-'+str(q['worker']))
cmd=[str(work/'venv/bin/python'),str(root/'tracked_entry.py'),'--log',str(prefix)+'.log','--status',str(prefix)+'.status.json','--run-id',q['run'],'--job-id',q['job'],'--worker',str(q['worker']),'--total-steps','0','--wandb-project','gemma4-gsm8k-distilled-sft','--wandb-run-name',q['job'],'--',str(work/'venv/bin/python'),str(root/'resolve_restore_step2_split.py')]
r=subprocess.run(cmd,env=env,timeout=480,capture_output=True,text=True)
if r.returncode:raise ValueError('Tracked config preflight failed: '+(r.stderr or r.stdout)[-1500:])
print(json.dumps({'worker':q['worker'],'at':time.time(),'auth_locality_checkpoint':True,'runtime_hashes_verified':True,'config':json.loads((root/'config-preflight.json').read_text()),'extra_hashes':q['extra_hashes']}))
'''
def main():
 ts=[for_claim(RUN,w) for w in range(8)]
 def idle(w):
  attempts=[]
  for retry in range(3):
   result=json.loads(ts[w].ssh('sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':w,'family':'vfio','devices_expected':4,'capacity_script_sha256':[]})),timeout=90));attempts.append(result)
   (C/f'preflight-idle-worker-{w}.json').write_text(json.dumps(attempts,indent=2))
   if result.get('device_idle') or result.get('device_pids'):return result
   if retry<2:time.sleep(3)
  return result
 with ThreadPoolExecutor(max_workers=8) as pool:proof=list(pool.map(idle,range(8)))
 (C/'preflight-idle.json').write_text(json.dumps(proof,indent=2))
 if not all(x.get('device_idle') and not x.get('error') for x in proof):
  print('READINESS_WAIT: all-worker idle required',flush=True);raise SystemExit(75)
 files={n:(C/n).read_bytes() for n in ['restore_step2_split.sh','resolve_restore_step2_split.py','step2-recovery-receipt.json']};files['setup_util.py']=(C/'runtime-setup/setup_util.py').read_bytes()
 remote=stage_bootstrap.REMOTE.replace(str(C.parent),str(C));a=remote.index('allowed=');b=remote.index('\nif q',a);remote=remote[:a]+'allowed='+repr(set(files))+remote[b:]
 auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
 def one(w):
  for name,raw in files.items():ts[w].ssh('python3 -c '+shlex.quote(remote),input=json.dumps({'name':name,'payload':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()}),timeout=90)
  q=dict(root=str(C),work=WORK,run=RUN,worker=w,job=JOB,login=auth[0],password=auth[2],extra_hashes={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})
  try:
   r=json.loads(ts[w].ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=600));(C/f'preflight-worker-{w}.json').write_text(json.dumps(r,indent=2));print('PREFLIGHT_PASSED',w,flush=True)
  except Exception as e:
   (C/f'preflight-worker-{w}-failure.json').write_text(json.dumps({'at':time.time(),'worker':w,'error':str(e)}));raise
 with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,range(8)))
if __name__=='__main__':main()
