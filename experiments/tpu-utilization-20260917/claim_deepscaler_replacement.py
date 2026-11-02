"""Claim the verified idle replacement once; no training or remote writes."""
import sys,json,time,fcntl
from pathlib import Path
sys.path.insert(0,'/home/rebecca/ngu-section5-20260916/sync-grpo')
from stage_replacement import Database,ExternalRuns,request_lock,read_requests,EXPERIMENT,ACTIVE,save
import inspect_deepscaler_replacement as probe
P=Path(__file__).parent;STATE=P/'deepscaler-new-claim.json'
def main():
 db=Database();store=ExternalRuns(db)
 with (P/'deepscaler-new-claim.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if STATE.exists():raise ValueError('Existing claim receipt; inspect instead of claiming again')
  probe.main();e=json.loads((P/'deepscaler-current-platform-check.json').read_text())
  assert e['verified_idle'] and time.time()-e['workers'][0]['observed_at']<60
  with request_lock(db.root):
   i=db.resource_observation_identity(probe.RID);assert i==e['identity']
   assert not any(r['state'] in ACTIVE and (r['resource_id']==probe.RID or r['experiment_id']==EXPERIMENT) for r in store.rows())
   assert not any(r['status']=='PENDING' and any(a['resource_id']==probe.RID for a in r['assignments']) for r in read_requests(db.root)['requests'])
   with db.connect() as c:
    assert not c.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",(probe.RID,)).fetchone()
   claim=store.claim(EXPERIMENT,'sync-grpo',probe.RID,expected_tpu_name=i['tpu_name'])
   save(STATE,dict(run_id=claim['run_id'],identity=i,node_id=e['cloud_node_id'],boot_id=e['workers'][0]['boot_id'],at=time.time(),phase='CLAIMED_FOR_STEP19_RECOVERY',training_dispatched=False))
   print('Claimed',claim['run_id'])
if __name__=='__main__':main()
