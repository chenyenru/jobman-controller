"""One exclusive replacement staging attempt; never dispatches training."""
import fcntl,json,os,subprocess,time
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_assignments import request_lock,read_requests
from replacement_transport import for_claim,EXPERIMENT,ACTIVE
from replacement_staging import stage_sources
R=Path(__file__).parent
RID='europe-west4-v6e8-extra-20260914:0'
STATE=R/'replacement-attempt.json'
def save(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');os.chmod(tmp,0o600);tmp.replace(path)
def main():
 db=Database();store=ExternalRuns(db)
 with (db.root/'external-inference-controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with request_lock(db.root):
   if STATE.exists():
    saved=json.loads(STATE.read_text());run_id=saved['run_id']
    transport=for_claim(run_id,database=db)
   else:
    subprocess.run(['/home/rebecca/.venvs/jobman-v4/bin/python','/home/rebecca/tpu-utilization-20260917/inspect_current_worker.py',RID,'--deepscaler-platform'],check=True,timeout=90,stdout=subprocess.DEVNULL)
    evidence=json.loads(Path('/home/rebecca/tpu-utilization-20260917/deepscaler-ownership-europe-west4-v6e8-extra-20260914-0.json').read_text())
    if not evidence['physical_identity_rechecked'] or len(evidence['workers'])!=1:raise ValueError('Incomplete physical evidence')
    worker=evidence['workers'][0]
    if not worker.get('device_idle') or worker.get('error') or time.time()-worker['observed_at']>60:raise ValueError('Worker not verified idle')
    identity=db.resource_observation_identity(RID)
    if identity!=evidence['identity'] or evidence['cloud_node_id']!='8093277981547329682':raise ValueError('Physical identity changed')
    if any(r['state'] in ACTIVE and (r['resource_id']==RID or r['experiment_id']==EXPERIMENT) for r in store.rows()):raise ValueError('Active placement conflict')
    if any(r['status']=='PENDING' and any(a['resource_id']==RID for a in r['assignments']) for r in read_requests(db.root)['requests']):raise ValueError('Pending allocation conflict')
    with db.connect() as connection:
     if connection.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",(RID,)).fetchone():raise ValueError('Native workload owns resource')
    claim=store.claim(EXPERIMENT,'sync-grpo',RID,expected_tpu_name=identity['tpu_name'])
    run_id=claim['run_id'];saved={'run_id':run_id,'identity':identity,'node_id':evidence['cloud_node_id'],'boot_id':worker['boot_id'],'created_at':time.time(),'phase':'CLAIMED_FOR_STAGING','training_dispatched':False}
    save(STATE,saved)
    transport=for_claim(run_id,database=db)
   claim=next(r for r in store.rows() if r['run_id']==run_id)
   store.observe(claim['claim_token'],'UNKNOWN',detail=json.dumps({'phase':'STAGING_RUNTIME_SOURCES','observed_at':time.time(),'training_dispatched':False,'root':str(R),'status_path':str(STATE)}))
   receipt=stage_sources(transport,R/'replacement-staging/latest.json')
   saved.update(phase=receipt['state'],source_staging=receipt,updated_at=time.time())
   save(STATE,saved)
   store.observe(claim['claim_token'],'UNKNOWN',detail=json.dumps({'phase':receipt['state'],'observed_at':time.time(),'training_dispatched':False,'root':str(R),'status_path':str(STATE)}))
   print(json.dumps(saved))
if __name__=='__main__':main()
