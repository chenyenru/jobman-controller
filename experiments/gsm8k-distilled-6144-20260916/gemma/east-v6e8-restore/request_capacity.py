import json,time,fcntl
from pathlib import Path
from jobman.config import load_queue
from jobman.service import register_queue
from jobman.database import Database
from jobman.cloud import CloudRuntime
ROOT=Path(__file__).resolve().parent
with (ROOT/'capacity.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 q=load_queue(ROOT/'queue.yaml');db=Database()
 register_queue(db,q)
 row=db.resources(q.config.name)[0];name=row['tpu_name']
 assert name=='rebecca-us-east5-v6e-8-machine-15',name
 cloud=CloudRuntime(q)
 result=dict(at=time.time(),resource_id=row['id'],tpu_name=name,training_started=False)
 try:
  cloud.validate_bucket_region()
  cloud.request_capacity(name)
  result['state']='CAPACITY_REQUESTED'
 except Exception as e:
  result.update(state='CAPACITY_REQUEST_FAILED',error=str(e))
 (ROOT/'capacity-request.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result))
