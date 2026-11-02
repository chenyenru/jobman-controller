"""Bounded availability verification only; never allocate, stage, or launch."""
import fcntl,json,sys,time
from pathlib import Path
from jobman.database import Database
from jobman.board import build_snapshot,default_registry_path,load_registry
from jobman.board_probe import probe_resource
from jobman.external import ExternalRuns
ROOT=Path(__file__).resolve().parent
with (ROOT/'availability.lock').open('a') as lock:
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:sys.exit(0)
 db=Database();snap=build_snapshot(db,load_registry(default_registry_path(db)))
 queues={q['name']:q for q in snap['queues']}
 occupied={r['resource_id'] for r in ExternalRuns(db).rows() if r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}}
 candidates=[]
 for r in snap['resources']:
  q=queues[r['queue']]
  if r.get('accelerator')!='v6e-8' or q['zone']!='us-east5-b':continue
  if r['resource_id'] in occupied or r.get('reservation',{}).get('kind')!='NONE':continue
  candidates.append(r)
 ready=[r for r in candidates if r.get('cloud_state')=='READY' and time.time()-(r.get('cloud_observed_at') or 0)<120]
 result=dict(checked_at=time.time(),mode='availability-verification-only',automatic_launch=False,
   launch_entry=str(ROOT/'smoke_v6e8.sh'),recovery_guard=str(ROOT/'resume_guard.py'),
   blockers=['No enabled validated Gemma6144 launch/recovery adapter: pinned remote runtime staging, registered observer, saved-attempt/collector wiring, live regional restore validation, and exact-topology smoke remain required'],
   compatible_unreserved_candidates=[dict(resource_id=r['resource_id'],tpu_name=r['tpu_name'],cloud_state=r.get('cloud_state'),cloud_observed_at=r.get('cloud_observed_at')) for r in candidates])
 if ready:
  result['probe']=probe_resource(db,ready[0])
  result['state']='CANDIDATE_CHECKED_SETUP_BLOCKED'
 else:result['state']='NO_VERIFIED_CAPACITY_SETUP_BLOCKED'
 tmp=ROOT/'availability.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(ROOT/'availability.json')
 print(json.dumps({k:v for k,v in result.items() if k!='compatible_unreserved_candidates'}))
