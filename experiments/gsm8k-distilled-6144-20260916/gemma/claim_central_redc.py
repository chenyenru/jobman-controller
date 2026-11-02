"""Claim the authorized central v6e32 once after eight-worker ownership checks."""
import json,time,sys,shlex,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/rebecca/tpu-utilization-20260917')
import setup_central_grpo as s
from central_platform import source
from central_transport import EXPERIMENT,ACTIVE,for_claim
ROOT=Path(__file__).parent;RID='us-central1-b-v6e32-five-20260915:4';STATE=ROOT/'central-v6e32/claim.json'
def main():
 db=s.Database();store=s.ExternalRuns(db)
 with (ROOT/'central-v6e32/claim.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if STATE.exists():
   old=json.loads(STATE.read_text());prior=next(r for r in store.rows() if r['run_id']==old['run_id'])
   if prior['state']!='LOST':raise ValueError('Existing central claim is not retired')
   archive=STATE.with_name('claim-'+old['run_id']+'.json')
   if not archive.exists():archive.write_text(STATE.read_text())
  i=db.resource_observation_identity(RID);reader=s.ExactTpuReader();n=reader.describe(i)
  assert n['id']=='276521207670086409' and n['state']=='READY' and n['health']=='HEALTHY' and i['accelerator']=='v6e-32'
  a=s.t._known_host_aliases(n,8,s.t.HOSTS);code=source()
  def one(w):
   q={'index':w,'family':'vfio','devices_expected':4,'capacity_script_sha256':[]}
   for attempt in range(3):
    result=json.loads(s.t.remote(n,a,w,'sudo -n python3 -c '+shlex.quote(code)+' '+shlex.quote(json.dumps(q)),60))
    if result.get('device_idle') or result.get('device_pids') or result.get('error_code')!='PROCESS_UNCLASSIFIED':return result
    if attempt<2:time.sleep(2)
   return result
  with ThreadPoolExecutor(max_workers=8) as pool:workers=list(pool.map(one,range(8)))
  (ROOT/'central-v6e32/idle.json').write_text(json.dumps({'identity':i,'node_id':n['id'],'workers':workers,'at':time.time()},indent=2)+'\n')
  assert all(w.get('device_idle') is True and not w.get('error') and time.time()-w['observed_at']<60 for w in workers)
  with s.request_lock(db.root):
   assert reader.describe(i)['id']==n['id'] and db.resource_observation_identity(RID)==i
   assert not any(r['state'] in ACTIVE and (r['resource_id']==RID or r['experiment_id']==EXPERIMENT) for r in store.rows())
   from jobman.board_assignments import read_requests
   assert not any(q['status']=='PENDING' and any(a['resource_id']==RID for a in q['assignments']) for q in read_requests(db.root)['requests'])
   with db.connect() as c:assert not c.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",(RID,)).fetchone()
   # Explicit current user instruction starts SFT; prior PAUSED was a setup state.
   db.set_experiment_lifecycle(EXPERIMENT,'ACTIVE',note='User authorized central v6e32 SFT start')
   claim=store.claim(EXPERIMENT,'full-train-seed42',RID,expected_tpu_name=i['tpu_name'])
   result={'run_id':claim['run_id'],'identity':i,'node_id':n['id'],'at':time.time(),'state':'CLAIMED_FOR_CENTRAL_SFT_PREPARATION','training_dispatched':False,'restore_required_step':2,'restore_receipt_path':str(ROOT/'central-v6e16/step2-recovery-receipt.json'),'step_zero_allowed':False}
   STATE.write_text(json.dumps(result,indent=2)+'\n')
  for w in range(8):for_claim(claim['run_id'],w)
  print(json.dumps(result))
if __name__=='__main__':main()
