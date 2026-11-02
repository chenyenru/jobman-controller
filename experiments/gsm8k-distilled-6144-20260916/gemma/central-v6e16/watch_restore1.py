"""Bounded read-only watcher. No launch, restart, assignment, or timer changes."""
import fcntl,json,subprocess,sys,time
from pathlib import Path
C=Path(__file__).resolve().parent
JOB='gemma4-cot6144-central-v6e16-restore-r1'
def save(data):
 p=C/'watch-restore1.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)
with (C/'watch-restore1.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 start=time.time();deadline=start+1740
 while time.time()<deadline:
  checked=time.time()
  try:
   result=subprocess.run([sys.executable,str(C/'inspect_smoke.py'),'--job',JOB],capture_output=True,text=True,timeout=120)
   if result.returncode:raise RuntimeError('Inspector exit '+str(result.returncode))
   observation=json.loads(result.stdout)
   rows=observation['workers'];statuses=[r.get('status') or {} for r in rows]
   failed=any(s.get('state')=='FAILED' or s.get('phase')=='runtime-error' for s in statuses)
   complete=len(statuses)==4 and all(s.get('state')=='SUCCEEDED' for s in statuses)
   data=dict(started_at=start,expires_at=deadline,checked_at=checked,mode='VERIFICATION_ONLY',state='FAILURE_DETECTED' if failed else 'WORKERS_SUCCEEDED_REVIEW_REQUIRED' if complete else 'WATCHING',observation=observation)
   save(data)
   if failed or complete:break
  except Exception as exc:
   save(dict(started_at=start,expires_at=deadline,checked_at=checked,mode='VERIFICATION_ONLY',state='OBSERVATION_FAILED',error=str(exc)))
   break
  time.sleep(min(60,max(0,deadline-time.time())))
 else:
  data.update(state='BOUNDED_VERIFICATION_EXPIRED',expired_at=time.time());save(data)
