import sys,json,fcntl,time,subprocess
from pathlib import Path
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT));from transport import EXPERIMENT,for_claim,ACTIVE
sys.path.insert(0,'/home/rebecca/tpu-utilization-20260917');import setup_central_grpo as s
RID='europe-west4-a-v6e8-extra2-20260913:1'
with (ROOT/'claim.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not (ROOT/'claim.json').exists(),'Existing claim; inspect instead of duplicating'
 subprocess.run([sys.executable,str(ROOT/'inspect_target.py')],check=True,timeout=90,stdout=subprocess.DEVNULL)
 e=json.loads((ROOT/'idle.json').read_text());w=e['worker'];assert w['device_idle'] and not w.get('error') and time.time()-w['observed_at']<60
 db=s.Database();store=s.ExternalRuns(db);reader=s.ExactTpuReader();i=e['identity']
 with s.request_lock(db.root):
  assert db.resource_observation_identity(RID)==i
  n=reader.describe(i);assert n['id']==e['node_id'] and n['state']=='READY' and n['health']=='HEALTHY'
  assert not any(x['state'] in ACTIVE and (x['resource_id']==RID or x['experiment_id']==EXPERIMENT) for x in store.rows())
  from jobman.board_assignments import read_requests
  assert not any(q['status']=='PENDING' and any(a['resource_id']==RID for a in q['assignments']) for q in read_requests(db.root)['requests'])
  with db.connect() as conn:assert not conn.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",(RID,)).fetchone()
  db.register_experiment_shards(EXPERIMENT,['step1-to-step2'])
  db.set_experiment_lifecycle(EXPERIMENT,'ACTIVE',note='User explicitly authorized parallel v6e-8 test on this exact Europe TPU')
  claim=store.claim(EXPERIMENT,'step1-to-step2',RID,expected_tpu_name=i['tpu_name'])
  result=dict(run_id=claim['run_id'],resource_id=RID,identity=i,node_id=n['id'],at=time.time(),state='CLAIMED_FOR_PARALLEL_TEST_SETUP',training_dispatched=False)
  (ROOT/'claim.json').write_text(json.dumps(result,indent=2)+'\n')
 for_claim(claim['run_id'])
 print(json.dumps(result))
