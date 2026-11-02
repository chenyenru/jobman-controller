import os,sys,json,time,subprocess,fcntl,signal
from pathlib import Path
R=Path(__file__).parent;key=sys.argv[1];d=R/key;identity=json.loads((R/'identity.json').read_text())
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==identity['boot_id']
lock=(R/'device.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{n}' for n in range(8)]],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip()
env=os.environ.copy();env.update(HOME='/home/rebecca',JAX_PLATFORMS='tpu',NEW_MODEL_DESIGN='1',MAXTEXT_ROOT='/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/maxtext',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
with (d/'run.log').open('ab',buffering=0) as log:
 child=subprocess.Popen(['/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python','-u',str(R/'worker.py'),key,'run'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 while True:
  rc=child.poll();x={**identity,'key':key,'child_pid':child.pid,'exit_code':rc,'heartbeat_at':time.time(),'phase':'RUNNING' if rc is None else ('COMPLETE' if rc==0 else 'FAILED')};t=d/'status.tmp';t.write_text(json.dumps(x));os.replace(t,d/'status.json')
  if rc is not None:break
  time.sleep(10)
 try:os.killpg(child.pid,signal.SIGTERM)
 except ProcessLookupError:pass
sys.exit(rc)
