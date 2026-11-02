"""One bounded SFT preflight/dispatch attempt, independent of the paused monitor."""
import fcntl,json,subprocess,sys,time
from pathlib import Path
C=Path(__file__).resolve().parent

def main():
 with (C/'bounded-start.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  a=json.loads((C/'claim.json').read_text());end=time.time()+900
  def state(phase,**fields):
   r=dict(at=time.time(),deadline=end,run_id=a['run_id'],node_id=a['node_id'],phase=phase,scheduled_monitor_resumed=False,**fields);tmp=C/'bounded-start.tmp';tmp.write_text(json.dumps(r,indent=2));tmp.replace(C/'bounded-start.json')
  if (C/'smoke-dispatch-started.json').exists():raise ValueError('Prior smoke dispatch requires inspection')
  with (C/'bounded-start.log').open('ab',buffering=0) as log:
   for attempt in range(6):
    if time.time()>=end:break
    state('WAITING_FOR_READINESS_OR_CONFIG_PREFLIGHT',attempt=attempt+1)
    try:r=subprocess.run([sys.executable,str(C/'preflight_central.py')],stdout=log,stderr=subprocess.STDOUT,timeout=min(650,end-time.time()))
    except subprocess.TimeoutExpired:state('EXPIRED_BOUNDED_VERIFICATION',note='Inspect every tracked preflight worker before retry');return
    if r.returncode==75:
     state('WAITING_FOR_ALL_WORKER_IDLE',attempt=attempt+1)
     if attempt<5:time.sleep(min(20,max(0,end-time.time())))
     continue
    if r.returncode:
     sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
     from board_cloud_reader import ExactTpuReader
     try:
      node=ExactTpuReader().describe(a['identity'])
      hardware_blocked=(str(node.get('id'))!=str(a['node_id']) or node.get('state')!='READY' or node.get('health')!='HEALTHY')
     except Exception as exc:
      state('IDENTITY_OR_ACCESS_BLOCKED',exit_code=r.returncode,error=str(exc));return
     if hardware_blocked:
      state('CAPACITY_OR_HEALTH_BLOCKED',exit_code=r.returncode,cloud_state=node.get('state'),health=node.get('health'),note='Preserve staging; rebind only after supported claim recovery')
     else:state('CONFIG_OR_SETUP_PREFLIGHT_FAILED',exit_code=r.returncode,note='Inspect saved failure; no unchanged failed configuration retry')
     return
    state('CONFIG_PREFLIGHT_PASSED_DISPATCHING')
    try:r=subprocess.run([sys.executable,str(C/'dispatch_central_smoke.py')],stdout=log,stderr=subprocess.STDOUT,timeout=min(240,max(1,end-time.time())))
    except subprocess.TimeoutExpired:state('DISPATCH_UNCERTAIN_INSPECT_WORKERS');return
    state('SMOKE_DISPATCHED_NOT_PASSED' if r.returncode==0 else 'DISPATCH_FAILED_INSPECT_BEFORE_RETRY',exit_code=r.returncode);return
   state('EXPIRED_BOUNDED_READINESS',note='No training dispatched; scheduler remains paused')
if __name__=='__main__':main()
