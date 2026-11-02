"""Bounded current-claim recovery launch: retry only pre-dispatch readiness waits."""
import fcntl,json,subprocess,sys,time
from pathlib import Path
C=Path(__file__).resolve().parent
with (C/'step2-bounded-launch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 a=json.loads((C/'claim.json').read_text());deadline=time.time()+1200
 def record(state,**extra):
  q=dict(at=time.time(),deadline=deadline,state=state,run_id=a['run_id'],node_id=a['node_id'],restore_step=2,production_dispatched=False,scheduled_monitor_resumed=False,**extra);t=C/'step2-bounded-launch.tmp';t.write_text(json.dumps(q,indent=2)+'\n');t.replace(C/'step2-bounded-launch.json')
 assert not (C/'restore2-r1-dispatch-started.json').exists(),'Inspect existing dispatch, never duplicate'
 with (C/'step2-bounded-launch.log').open('ab',buffering=0) as log:
  for attempt in range(12):
   if time.time()>=deadline:break
   assert json.loads((C/'claim.json').read_text())==a,'Claim changed'
   record('CHECKING_READINESS_AND_RESOLVED_CONFIGURATION',attempt=attempt+1)
   try:r=subprocess.run([sys.executable,str(C/'recover_step2.py')],stdout=log,stderr=subprocess.STDOUT,timeout=min(920,deadline-time.time()))
   except subprocess.TimeoutExpired:record('EXPIRED_INSPECT_TRACKED_WORKERS_BEFORE_RETRY');break
   if r.returncode==75 and not (C/'restore2-r1-dispatch-started.json').exists():
    record('WAITING_FOR_ALL_WORKER_IDLE',attempt=attempt+1)
    time.sleep(min(30,max(0,deadline-time.time())));continue
   record('RECOVERY_SMOKE_DISPATCHED' if r.returncode==0 else 'FAILED_INSPECT_BEFORE_RETRY',exit_code=r.returncode)
   break
  else:record('EXPIRED_BOUNDED_READINESS')
  if time.time()>=deadline:record('EXPIRED_BOUNDED_READINESS')
