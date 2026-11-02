"""One bounded SFT setup service on the already staged exclusive claim."""
import argparse,json,shlex
from sft_transport import for_claim
from prepare_attempt import ROOT
from dispatch_smoke import request
from checkpoint_lifecycle import atomic
from stage_bootstrap import PYTHON_SHA

REMOTE=r'''
import fcntl,hashlib,json,os,pathlib,subprocess,sys,time
q=json.load(sys.stdin);root=pathlib.Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma')
if root.resolve()!=root:raise ValueError('Noncanonical setup root')
lock=(root/'controller-setup.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
marker=root/('bootstrap-dispatched-'+q['attempt']['run_id']+'.json')
if marker.exists():raise ValueError('Inspect existing bounded setup attempt before retry')
if json.loads((root/'saved-attempt.json').read_text())!=q['attempt']:raise ValueError('Staged attempt differs')
with (root/'worker-launch.lock').open('a') as worker:
 fcntl.flock(worker,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for record in q['inputs']:
  path=root/record['name']
  if path.resolve()!=path or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Bootstrap input differs')
 namespace={};exec(q['installer'],namespace)
 python=namespace['install'](root/'worker-staging/python-3.12.14.tar.gz',root/'worker-staging/python-3.12.14',q['python_sha256'])
 if subprocess.check_output([python,'--version'],text=True,timeout=30).strip()!='Python 3.12.14':raise ValueError('Interpreter version differs')
 unit='gemma-cot6144-setup-'+q['attempt']['run_id']
 receipt={'run_id':q['attempt']['run_id'],'unit':unit,'at':time.time(),'state':'SETUP_MAY_START','python':python,'inputs':q['inputs']}
 with marker.open('x') as f:json.dump(receipt,f);f.flush();os.fsync(f.fileno())
command=['sudo','-n','systemd-run','--unit='+unit,'--uid=rebecca','--property=RuntimeMaxSec=5400','--property=WorkingDirectory='+str(root)]
env=dict(q['env'],SFT_UV=str(root/'worker-staging/uv'))
command+=['--setenv='+k+'='+v for k,v in env.items()]
command+=[python,'-u',str(root/'bootstrap_runtime.py')]
subprocess.run(command,check=True,timeout=30,capture_output=True,text=True)
print(json.dumps(receipt))
'''

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',required=True);args=parser.parse_args()
    t=for_claim(args.run_id);a=json.loads((ROOT/'controller-attempts'/f'{args.run_id}-restore0.json').read_text());q=request(a,t.binding)
    receipt=json.loads((ROOT/'staging'/f'{args.run_id}-bootstrap.json').read_text())
    if receipt.get('complete') is not True or receipt['run_id']!=args.run_id or receipt['node_id']!=t.binding['node_id']:raise ValueError('Setup inputs not completely staged on exact node')
    q.update(inputs=receipt['inputs'],installer=(ROOT/'install_interpreter.py').read_text(),python_sha256=PYTHON_SHA)
    result=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=600))
    if result.get('run_id')!=args.run_id:raise ValueError('Setup result identity differs; inspect existing service')
    atomic(ROOT/'staging'/f'{args.run_id}-setup-dispatch.json',result);print(json.dumps(result))
if __name__=='__main__':main()
