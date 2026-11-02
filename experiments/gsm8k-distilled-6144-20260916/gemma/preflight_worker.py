"""Bounded exact-claim SFT configuration preflight; no training dispatch."""
import argparse,base64,hashlib,json,shlex
from sft_transport import for_claim
from dispatch_smoke import request
from prepare_attempt import ROOT
from checkpoint_lifecycle import atomic

REMOTE=r'''
import base64,fcntl,hashlib,json,os,pathlib,subprocess,sys,time
q=json.load(sys.stdin);root=pathlib.Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma');work=pathlib.Path('/home/rebecca/gemma4-cot6144-runtime');sys.path.insert(0,str(root))
from regional_checkpoint import local_tree
from launch_once import validate_binding
local_tree(root);local_tree(work)
a=json.loads((root/'saved-attempt.json').read_text())
if a!=q['attempt']:raise ValueError('Staged attempt differs')
validate_binding(a,{k:a[k] for k in ('run_id','resource_id','cloud_node_id','cloud_create_time','identity')},q['env'])
status=json.loads((work/'bootstrap-status.json').read_text())
if status.get('run_id')!=a['run_id'] or status.get('exit_code')!=0 or status.get('phase')!='RUNTIME_INSTALLED_NOT_TPU_VALIDATED':raise ValueError('Runtime setup not verified complete')
lock=(root/'worker-launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
subprocess.run(['python3',str(root/'device_guard.py')],check=True,timeout=30)
raw=base64.b64decode(q['source'],validate=True)
if hashlib.sha256(raw).hexdigest()!=q['sha256']:raise ValueError('Preflight source changed')
path=root/'resolve_smoke_config.py'
if path.exists():
 if path.is_symlink() or path.read_bytes()!=raw:raise ValueError('Existing preflight differs')
else:
 with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
env=os.environ.copy();env.update(q['env']);env.update(COT_RUN_ID=a['run_id'],JAX_PLATFORMS='tpu',MAXTEXT_ROOT=str(work/'maxtext'),WANDB_MODE='online',WANDB_PROJECT='gemma4-gsm8k-distilled-sft',WANDB_ENTITY='yec01764',TOKENIZERS_PARALLELISM='false')
record={'run_id':a['run_id'],'at':time.time(),'phase':'CONFIG_PREFLIGHT','exit_code':None}
from checkpoint_lifecycle import atomic
atomic(root/'preflight-status.json',record)
with (root/'preflight.log').open('ab',buffering=0) as log:
 try:
  result=subprocess.run([str(work/'venv/bin/python'),'-u',str(path)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=480)
 except subprocess.TimeoutExpired:
  record.update(at=time.time(),phase='EXPIRED_BOUNDED_CONFIG_VERIFICATION',error='480 second configuration bound expired');atomic(root/'preflight-status.json',record);raise
record.update(at=time.time(),exit_code=result.returncode,phase='CONFIG_PREFLIGHT_PASSED' if result.returncode==0 else 'CONFIG_PREFLIGHT_FAILED');atomic(root/'preflight-status.json',record)
if result.returncode:raise ValueError('Inspect tracked preflight.log for configuration failure')
config=json.loads((root/'config-preflight.json').read_text())
if config['run_id']!=a['run_id'] or config['restore_step']!=a['restore_step']:raise ValueError('Resolved config belongs to another attempt')
print(json.dumps({'status':record,'config':config}))
'''

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',required=True);parser.add_argument('--restore-step',type=int,choices=(0,1),default=0);args=parser.parse_args()
    t=for_claim(args.run_id);a=json.loads((ROOT/'controller-attempts'/f'{args.run_id}-restore{args.restore_step}.json').read_text());q=request(a,t.binding)
    raw=(ROOT/'resolve_smoke_config.py').read_bytes();q.update(source=base64.b64encode(raw).decode(),sha256=hashlib.sha256(raw).hexdigest())
    value=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=600))
    if value['config']['run_id']!=args.run_id:raise ValueError('Returned preflight identity differs')
    atomic(ROOT/'controller-attempts'/f'{args.run_id}-preflight{args.restore_step}.json',value)
    print(json.dumps(value['status']))
if __name__=='__main__':main()
