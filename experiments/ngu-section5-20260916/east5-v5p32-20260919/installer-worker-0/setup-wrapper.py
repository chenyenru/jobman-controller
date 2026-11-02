import fcntl,json,os,pathlib,subprocess,time,signal
R=pathlib.Path(__file__).parent
identity=json.loads((R/'setup-identity.json').read_text())
def save(phase,**kw):
 p=R/'setup-status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(dict(identity,phase=phase,at=time.time(),optimizer_step=None,**kw)));t.replace(p)
with (R/'setup.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 marker=R/'setup-started.json'
 with marker.open('x') as f:json.dump(dict(identity,at=time.time()),f)
 with (R/'setup.log').open('ab',buffering=0) as log:
  child=subprocess.Popen(['bash',str(R/'install-runtime.sh')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  started=time.monotonic()
  while child.poll() is None:
   save('INSTALLING_RUNTIME',pid=child.pid)
   if time.monotonic()-started>1800:
    os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=30);save('SETUP_TIMEOUT',exit_code=child.returncode);raise SystemExit(1)
   time.sleep(10)
  save('RUNTIME_VALIDATED_CPU_ONLY' if child.returncode==0 else 'SETUP_FAILED',exit_code=child.returncode)
