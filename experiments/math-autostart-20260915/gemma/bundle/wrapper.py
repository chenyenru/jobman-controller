import fcntl,json,os,subprocess,sys,time,netrc,resource
from pathlib import Path
ROOT=Path('/home/rebecca/math-autostart-20260915/gemma/worker')
soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE,(min(65536,hard),hard))
assert resource.getrlimit(resource.RLIMIT_NOFILE)[0]>=65536,'Insufficient worker file-descriptor limit'
variant,mode=sys.argv[1:];assert variant in ['base','sft'] and mode in ['smoke','full']
identity=json.loads((ROOT/'run-identity.json').read_text())
lock=(ROOT/'device.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==identity['boot_id']
status_path=ROOT/'wrapper-status.json'
def write(phase,child=None,rc=None):
 progress={}
 p=ROOT/('gemma-'+variant+('-smoke' if mode=='smoke' else ''))/'progress.json'
 if p.exists():progress=json.loads(p.read_text())
 x={'run_id':identity['run_id'],'experiment':identity['experiment'],'tpu_name':identity['tpu_name'],'worker':identity['worker'],'variant':variant,'mode':mode,'phase':phase,'child_pid':child,'exit_code':rc,'heartbeat_at':time.time(),'progress':progress}
 t=status_path.with_suffix('.tmp');t.write_text(json.dumps(x,sort_keys=True)+'\n');os.replace(t,status_path)
write('PREFLIGHT')
r=subprocess.run(['sudo','-n','fuser',*[f'/dev/accel{i}' for i in range(4)]],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(),'Devices not verified idle'
out=ROOT/('gemma-'+variant+('-smoke' if mode=='smoke' else ''))
if mode=='full':
 smoke=json.loads((ROOT/('gemma-'+variant+'-smoke')/'smoke-reviewed.json').read_text());protocol=json.loads((out/'protocol.json').read_text());assert smoke['approved_for_full'] and smoke['protocol_hash']==protocol['protocol_hash']
if (out/'completed.json').exists():raise RuntimeError('Evaluation already complete')
env=os.environ.copy();env.update(JAX_PLATFORMS='tpu',MAXTEXT_ROOT='/home/rebecca/math-autostart-20260915/gemma/runtime/maxtext',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',WANDB_MODE='disabled',JAX_COMPILATION_CACHE_DIR=str(ROOT/'jax-cache'),PYTHONUNBUFFERED='1')
args=['/home/rebecca/math-autostart-20260915/gemma/runtime/.venv/bin/python','-u',str(ROOT/'eval_gemma.py'),'--variant',variant]
if mode=='smoke':args+=['--smoke']
with (ROOT/f'gemma-{variant}-{mode}.log').open('ab',buffering=0) as log:
 child=subprocess.Popen(args,cwd=env['MAXTEXT_ROOT'],env=env,stdout=log,stderr=subprocess.STDOUT)
 write('PROCESS_STARTED',child.pid)
 while child.poll() is None:
  write('PROCESS_ACTIVE',child.pid);time.sleep(15)
 rc=child.returncode
write('FAILED' if rc else ('SMOKE_GENERATED' if mode=='smoke' else 'COMPLETE'),None,rc)
sys.exit(rc)
