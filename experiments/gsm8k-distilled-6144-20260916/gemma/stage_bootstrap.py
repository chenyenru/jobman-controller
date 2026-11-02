"""Stage allowlisted SFT setup inputs on an existing prepared exclusive claim."""
import argparse,base64,hashlib,json,shlex,subprocess
from pathlib import Path
from sft_transport import for_claim
from prepare_attempt import ROOT
from checkpoint_lifecycle import atomic

UV=ROOT.parent/'runtime-build-tools/bin/uv'
PYTHON=Path('/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14.tar.gz')
PYTHON_SHA='3e7d9ea504d4e1ac310a5a7599ab801a21d65c36f20ee75006e366d61ca0f5e5'
REMOTE=r'''
import base64,fcntl,hashlib,json,os,pathlib,sys,tempfile
q=json.load(sys.stdin);root=pathlib.Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma')
allowed={'bootstrap_runtime.py','runtime-installed-provenance.json','runtime-source-review/prepared/sharding_utils.py','worker-staging/uv','worker-staging/python-3.12.14.tar.gz','saved-attempt.json'}
if q['name'] not in allowed:raise ValueError('Unapproved setup destination')
path=root/q['name']
if path.resolve()!=path:raise ValueError('Symlink setup destination')
raw=base64.b64decode(q['payload'],validate=True)
if len(raw)>67108864 or hashlib.sha256(raw).hexdigest()!=q['sha256']:raise ValueError('Setup content changed')
with (root/'worker-launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if path.exists():
  if not path.is_file() or path.read_bytes()!=raw:raise ValueError('Existing setup input differs; preserve and inspect')
 else:
  path.parent.mkdir(parents=True,exist_ok=True)
  fd,tmp=tempfile.mkstemp(prefix='.bootstrap-',dir=path.parent)
  try:
   with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
   os.chmod(tmp,0o700 if q['name']=='worker-staging/uv' else 0o600);os.link(tmp,path)
  finally:os.unlink(tmp)
print(json.dumps({'name':q['name'],'sha256':q['sha256'],'bytes':len(raw)}))
'''

def inputs(attempt):
    if subprocess.check_output([str(UV),'--version'],text=True,timeout=10).split()[:2]!=['uv','0.12.15']:raise ValueError('Builder version differs')
    files={n:(ROOT/n).read_bytes() for n in ['bootstrap_runtime.py','runtime-installed-provenance.json','runtime-source-review/prepared/sharding_utils.py']}
    files.update({'worker-staging/uv':UV.read_bytes(),'worker-staging/python-3.12.14.tar.gz':PYTHON.read_bytes(),'saved-attempt.json':(json.dumps(attempt,sort_keys=True,indent=2)+'\n').encode()})
    if hashlib.sha256(files['worker-staging/python-3.12.14.tar.gz']).hexdigest()!=PYTHON_SHA:raise ValueError('Interpreter archive changed')
    if any(len(raw)>64*1024**2 for raw in files.values()):raise ValueError('Input exceeds bounded transport')
    return files

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',required=True);args=parser.parse_args()
    t=for_claim(args.run_id);a=json.loads((ROOT/'controller-attempts'/f'{args.run_id}-restore0.json').read_text())
    from dispatch_smoke import request
    request(a,t.binding)
    installed=json.loads((ROOT/'staging'/f'{args.run_id}-installed.json').read_text())
    if installed['run_id']!=args.run_id or installed['node_id']!=t.binding['node_id']:raise ValueError('Payload installation is from another physical attempt')
    receipts=[]
    for name,raw in inputs(a).items():
        sha=hashlib.sha256(raw).hexdigest();q=dict(name=name,payload=base64.b64encode(raw).decode(),sha256=sha)
        got=json.loads(t.ssh('python3 -c '+shlex.quote(REMOTE),input=json.dumps(q),timeout=600))
        if got!={'name':name,'sha256':sha,'bytes':len(raw)}:raise ValueError('Remote setup receipt changed')
        receipts.append(got)
        atomic(ROOT/'staging'/f'{args.run_id}-bootstrap.json',dict(run_id=args.run_id,node_id=t.binding['node_id'],inputs=receipts,complete=len(receipts)==6))
    print(json.dumps({'run_id':args.run_id,'state':'BOOTSTRAP_INPUTS_STAGED_NOT_INSTALLED','files':len(receipts)}))
if __name__=='__main__':main()
