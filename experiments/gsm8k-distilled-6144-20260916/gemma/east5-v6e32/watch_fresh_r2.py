"""Bounded verification of the single fresh smoke; never dispatches another run."""
import subprocess,json,time,fcntl
from pathlib import Path
C=Path(__file__).resolve().parent;JOB='gemma4-cot6144-east5-v6e32-fresh-smoke-r2'
f=(C/'watch-fresh-r2.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
end=time.monotonic()+2400
while time.monotonic()<end:
 r=subprocess.run(['/home/rebecca/.venvs/jobman-v4/bin/python',str(C/'inspect_recovery.py'),'--job',JOB],stdout=subprocess.DEVNULL,timeout=150)
 if r.returncode:raise SystemExit(r.returncode)
 x=json.loads((C/(JOB+'-current.json')).read_text());states=[(w.get('status') or {}).get('state') for w in x['workers']]
 (C/'watch-fresh-r2.json').write_text(json.dumps({'at':time.time(),'mode':'VERIFICATION_ONLY_NO_LAUNCH','states':states,'evidence':str(C/(JOB+'-current.json'))},indent=2)+'\n')
 if len(states)==8 and all(s in ('SUCCEEDED','FAILED') for s in states):break
 time.sleep(45)
else:(C/'watch-fresh-r2.json').write_text(json.dumps({'at':time.time(),'mode':'EXPIRED_BOUNDED_VERIFICATION','launch_capability':False})+'\n')
