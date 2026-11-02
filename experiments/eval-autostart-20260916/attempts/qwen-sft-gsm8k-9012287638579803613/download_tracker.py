import pathlib,json,time,subprocess,os
R=pathlib.Path(__file__).parent
identity=json.loads((R/'identity.json').read_text())
assert pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()==identity['boot_id']
def status(phase,**kwargs):
 t=R/'download-status.tmp';t.write_text(json.dumps({**identity,'phase':phase,'heartbeat_at':time.time(),**kwargs}));os.replace(t,R/'download-status.json')
try:
 for _ in range(120):
  s=json.loads((R/'setup-status.json').read_text())
  if s['phase']=='SETUP_FAILED':raise RuntimeError('Runtime setup failed')
  if s['phase']=='SETUP_COMPLETE':break
  status('WAITING_FOR_RUNTIME');time.sleep(15)
 else:raise TimeoutError('Runtime did not finish in30minutes')
 with (R/'download.log').open('ab',buffering=0) as log:
  p=subprocess.Popen(['/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python',str(R/'download.py')],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'JAX_PLATFORMS':'cpu','HOME':'/home/rebecca','PYTHONUNBUFFERED':'1'})
  while p.poll() is None:status('DOWNLOADING',pid=p.pid);time.sleep(10)
  assert p.returncode==0,('Checkpoint download failed',p.returncode)
 status('CHECKPOINT_VERIFIED')
except Exception as e:
 status('FAILED',error=str(e));raise
finally:(R/'.hf-token').unlink(missing_ok=True)
