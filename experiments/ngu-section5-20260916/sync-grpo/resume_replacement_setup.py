"""Stage the pinned installer and start one bounded setup worker, no training."""
import base64,hashlib,json,shlex
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;S=R/'replacement-staging'
attempt=json.loads((R/'replacement-attempt.json').read_text());t=for_claim(attempt['run_id'])
original=Path('/home/rebecca/eval-autostart-20260916/attempts/qwen-sft-gsm8k-5403051650814008472')
paths={p.name:p for p in [S/'install-runtime.sh',S/'check-runtime.py',S/'setup-wrapper.py',R/'protocol.json']}
paths.update({n:original/n for n in ['replica-deps.txt','maxengine.py','qwen3_5-cache-fixed.py','nnx_decoders-cache-fixed.py']})
files={n:p.read_bytes() for n,p in paths.items()}
files['setup-identity.json']=json.dumps({'run_id':attempt['run_id'],'node_id':attempt['node_id'],'boot_id':attempt['boot_id'],'worker':0}).encode()
request={n:{'data':base64.b64encode(v).decode(),'sha256':hashlib.sha256(v).hexdigest()} for n,v in files.items()}
source=r'''
import base64,hashlib,json,os,pathlib,subprocess,sys
R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/installer3')
for p in [R,*R.parents]:
 if p.is_symlink():raise ValueError('Symlink installer parent')
previous=R.parent/'installer2'
python_receipt=json.loads((R.parent/'python-3.12.14/VERIFIED.json').read_text())
if python_receipt['version']!='Python 3.12.14':raise ValueError('Exact Python not staged')
status=json.loads((previous/'setup-status.json').read_text())
if status['phase']!='SETUP_FAILED' or status['exit_code']!=2:raise ValueError('Unexpected prior setup state')
import fcntl
lock=(previous/'setup.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
R.mkdir(exist_ok=True)
for name,record in json.load(sys.stdin).items():
 if pathlib.Path(name).name!=name:raise ValueError('Invalid installer path')
 raw=base64.b64decode(record['data'],validate=True)
 if hashlib.sha256(raw).hexdigest()!=record['sha256']:raise ValueError('Installer checksum mismatch')
 p=R/name
 if p.exists():
  if p.is_symlink() or p.read_bytes()!=raw:raise ValueError('Existing installer differs')
 else:
  with p.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
identity=json.loads((R/'setup-identity.json').read_text())
if pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=identity['boot_id']:raise ValueError('Boot identity changed')
if not (R/'setup-started.json').exists():
 with (R/'setup-wrapper.log').open('ab') as log:
  subprocess.Popen(['python3',str(R/'setup-wrapper.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
print(json.dumps({'status_path':str(R/'setup-status.json'),'log_path':str(R/'setup.log'),'training_dispatched':False}))
'''
result=json.loads(t.ssh('python3 -c '+shlex.quote(source),input=json.dumps(request),timeout=120))
(S/'setup-dispatch.json').write_text(json.dumps(dict(result,run_id=attempt['run_id'],node_id=attempt['node_id'],source_hashes={n:x['sha256'] for n,x in request.items()}),indent=2)+'\n')
print(json.dumps(result))
