"""Dispatch an already staged SFT smoke once; never create prerequisite evidence."""
import argparse,json,shlex,re
from pathlib import Path
from sft_transport import for_claim
from prepare_attempt import ROOT
from checkpoint_lifecycle import atomic

RUNTIME='/home/rebecca/gemma4-cot6144-runtime/venv/bin/python'

def request(attempt,binding):
    for x,y in [('run_id','run_id'),('resource_id','resource_id'),('identity','identity'),('cloud_node_id','node_id'),('cloud_create_time','created_at')]:
        if attempt.get(x)!=binding.get(y):raise ValueError('Prepared physical claim changed')
    run=attempt['run_id'];step=attempt.get('restore_step')
    if not re.fullmatch('[0-9a-f]{32}',run) or type(step) is not int or step not in (0,1):raise ValueError('Unsupported attempt')
    identity=attempt['identity']
    if identity.get('zone')!='us-east5-b' or identity.get('accelerator')!='v6e-8' or identity.get('project')!='vision-mix':raise ValueError('Unsupported topology or region')
    return {'attempt':attempt,'unit':f'gemma-cot6144-{run}-restore{step}',
            'env':{'TPU_NAME':identity['tpu_name'],'EXPECTED_TPU':identity['tpu_name'],'TPU_ZONE':'us-east5-b','TPU_WORKER_COUNT':'1','COT_EXPECTED_RESTORE_STEP':str(step)}}

REMOTE=r'''
import fcntl,json,os,pathlib,subprocess,sys,time
q=json.load(sys.stdin);root=pathlib.Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma');sys.path.insert(0,str(root))
from regional_checkpoint import local_tree
from launch_once import validate_binding,reserve_marker
from check_prerequisites import validate
local_tree(root)
lock=(root/'controller-dispatch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
a=json.loads((root/'saved-attempt.json').read_text());e=json.loads((root/'launch-prerequisites.json').read_text())
if a!=q['attempt']:raise ValueError('Staged attempt differs')
step=validate_binding(a,e,q['env']);validate(root,e,q['env']['EXPECTED_TPU'],time.time())
if step:
 receipt=root/'restore-receipt.json'
 if not receipt.is_file() or receipt.is_symlink():raise ValueError('Restore receipt missing')
 q['env']['COT_RESTORE_RECEIPT']=str(receipt)
marker=root/f"controller-dispatched-{a['run_id']}-restore{step}.json"
if marker.exists() or (root/f"dispatched-{a['run_id']}-restore{step}.json").exists():raise ValueError('Prior dispatch requires inspection')
with (root/'worker-launch.lock').open('a') as worker:
 fcntl.flock(worker,fcntl.LOCK_EX|fcntl.LOCK_NB)
 # Worker launch guard owns this lock for its entire tracked lifetime.
 status=root/'worker-0.status.json'
 if status.exists():
  previous=json.loads(status.read_text())
  if previous.get('exit_code') is None:raise ValueError('Existing worker status is not conclusively stopped')
 devices=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True)
 if devices.returncode!=1 or devices.stdout.strip() or devices.stderr.strip():raise ValueError('Device owner present or device check failed')
 for i in range(8):
  if not pathlib.Path(f'/dev/vfio/{i}').is_char_device():raise ValueError('Expected device missing')
 record={'run_id':a['run_id'],'unit':q['unit'],'restore_step':step,'at':time.time(),'state':'DISPATCH_MAY_START','attempt':a}
 reserve_marker(marker,record)
command=['sudo','-n','systemd-run','--unit='+q['unit'],'--uid=rebecca','--property=RuntimeMaxSec=7200','--property=WorkingDirectory='+str(root),'--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576']
command += ['--setenv='+k+'='+v for k,v in q['env'].items()]
command += ['/home/rebecca/gemma4-cot6144-runtime/venv/bin/python','-u',str(root/'launch_once.py')]
subprocess.run(command,check=True,timeout=30,capture_output=True,text=True)
print(json.dumps(record))
'''

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',required=True);parser.add_argument('--restore-step',type=int,choices=(0,1),default=0);args=parser.parse_args()
    t=for_claim(args.run_id);a=json.loads((ROOT/'controller-attempts'/f'{args.run_id}-restore{args.restore_step}.json').read_text());q=request(a,t.binding)
    result=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=90))
    if result.get('run_id')!=args.run_id or result.get('unit')!=q['unit']:raise ValueError('Dispatch receipt mismatch; inspect before retry')
    atomic(ROOT/'controller-attempts'/f'{args.run_id}-dispatch{args.restore_step}.json',result);print(json.dumps(result))
if __name__=='__main__':main()
