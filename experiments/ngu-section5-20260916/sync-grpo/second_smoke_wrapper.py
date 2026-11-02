import os,json,time,pathlib,subprocess,fcntl,signal
R=pathlib.Path(__file__).parent;T='/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5'
c=json.loads((R/'claim.json').read_text())
assert pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()==c['boot_id']
lock=(R/'device.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
dev=[f'/dev/vfio/{i}' for i in range(8)];assert all(pathlib.Path(x).is_char_device() for x in dev)
p=subprocess.run(['sudo','-n','fuser',*dev],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip()
def save(x):
 t=R/'worker-status.tmp';t.write_text(json.dumps(x));t.replace(R/'worker-status.json')
env=os.environ.copy();env.update(HOME='/home/rebecca',JAX_PLATFORMS='tpu',NEW_MODEL_DESIGN='1',MAXTEXT_ROOT=T+'/maxtext',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
with (R/'worker.log').open('ab',buffering=0) as log:
 child=subprocess.Popen([T+'/venv/bin/python','-u',str(R/'second_smoke_driver.py')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 while True:
  rc=child.poll();progress=json.loads((R/'progress.json').read_text()) if (R/'progress.json').exists() else {}
  save({'run_id':c['run_id'],'tpu_name':c['tpu_name'],'worker':0,'child_pid':child.pid,'exit_code':rc,'heartbeat_at':time.time(),'phase':progress.get('phase','STARTING') if rc is None else (progress.get('phase','DIAGNOSTIC_FINISHED') if rc==0 else 'FAILED'),'progress':progress})
  if rc is not None:break
  time.sleep(10)
 try:os.killpg(child.pid,signal.SIGTERM)
 except ProcessLookupError:pass
raise SystemExit(rc)
