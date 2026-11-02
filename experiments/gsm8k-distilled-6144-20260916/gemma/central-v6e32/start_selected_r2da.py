"""Bounded exact-target preparation path; fails closed on health/access or old ownership."""
import sys,json,time,subprocess,fcntl
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader
C=Path(__file__).resolve().parent
RID='us-central1-b-v6e32-five-20260915:2'
NAME='rebecca-jobman-us-central1-b-v6e32-five-r2da9674d4b183a4d370e'
def main():
 with (C/'selected-target.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  db=Database();i=db.resource_observation_identity(RID);assert i['tpu_name']==NAME
  n=ExactTpuReader().describe(i)
  def record(phase,**fields):(C/'selected-target-start.json').write_text(json.dumps(dict(at=time.time(),phase=phase,node_id=n.get('id'),tpu_name=NAME,scheduled_monitor_resumed=False,**fields),indent=2))
  record('VERIFYING')
  if str(n['id'])!='50134238285410829' or n['state']!='READY' or n.get('health')!='HEALTHY':
   record('BLOCKED_NODE_HEALTH_OR_IDENTITY',cloud_state=n['state'],health=n.get('health'),worker_access_evidence='/home/rebecca/tpu-utilization-20260917/r2da-internal-access.json');return
  old=json.loads((C/'claim.json').read_text());row=next(r for r in ExternalRuns(db).rows() if r['run_id']==old['run_id'])
  if row['state']!='LOST':record('BLOCKED_PRIOR_CLAIM_NOT_RETIRED',prior_run_id=old['run_id']);return
  # Claim helper verifies every worker/device and exclusive logical ownership.
  phases=[('CLAIMING',C.parent/'claim_selected_r2da.py',240),('SETTING_UP',C/'setup_runtime.py',1800),('STAGING_TRAINING',C/'stage_training.py',1800),('STARTING_BOUNDED_SMOKE',C/'start_when_ready.py',1000)]
  for phase,path,bound in phases:
   record(phase)
   try:r=subprocess.run([sys.executable,str(path)],timeout=bound)
   except subprocess.TimeoutExpired:record('EXPIRED_PHASE_INSPECT_BEFORE_RETRY',expired_phase=phase);return
   if r.returncode:record('FAILED_PHASE_INSPECT_BEFORE_RETRY',failed_phase=phase,exit_code=r.returncode);return
  record('BOUNDED_PATH_RETURNED_INSPECT_SMOKE_RESULT')
if __name__=='__main__':main()
