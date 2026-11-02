"""Single bounded, exact-target SFT staging and smoke continuation; no production bypass."""
import sys,json,time,fcntl,subprocess
from pathlib import Path
from urllib.request import Request
from jobman.database import Database
from jobman.external import ExternalRuns
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader,_request_json
from board_activity_observer import adapter_request
C=Path(__file__).resolve().parent
RID='us-central1-b-v6e16-extra-20260915:0'
NAME='rebecca-jobman-us-central1-b-v6e16-extr-re01b76814df3c92ffea1'
NODE='1568337220682596433'
def main():
 with (C/'selected-central16.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  end=time.time()+1200;d=Database();reader=ExactTpuReader()
  def state(phase,**fields):
   r=dict(at=time.time(),deadline=end,phase=phase,target=NAME,node_id=NODE,scheduled_monitor_resumed=False,**fields);tmp=C/'selected-central16.tmp';tmp.write_text(json.dumps(r,indent=2));tmp.replace(C/'selected-central16.json');print(phase,flush=True)
  def run(script,limit):
   remaining=end-time.time()
   if remaining<=0:raise TimeoutError('Bounded launch path expired')
   subprocess.run([sys.executable,str(script)],check=True,timeout=min(limit,remaining))
  try:
   # Supervisor owns identity handoff. Wait boundedly; never mutate its journal.
   for attempt in range(10):
    i=dict(project='vision-mix',zone='us-central1-b',accelerator='v6e-16',tpu_name=NAME)
    n=reader.describe(i)
    if str(n['id'])!=NODE or n['state']!='READY' or n.get('health')!='HEALTHY':state('CAPACITY_CHANGED',cloud_state=n['state'],health=n.get('health'));return
    q=_request_json(Request('https://tpu.googleapis.com/v2alpha1/projects/vision-mix/locations/us-central1-b/queuedResources/'+NAME,headers={'Authorization':'Bearer '+reader._token()}),10)
    identity=d.resource_observation_identity(RID)
    if q.get('state',{}).get('state')=='ACTIVE' and identity['tpu_name']==NAME:break
    state('WAITING_FOR_QUEUED_RESOURCE_AND_SUPERVISOR_HANDOFF',queued_resource=q.get('state',{}).get('state'),controller_tpu=identity['tpu_name'],attempt=attempt+1)
    if attempt==9:state('EXPIRED_BOUNDED_HANDOFF_VERIFICATION',note='No claim or training created');return
    time.sleep(20)
   # Reuse any exact active claim from this path; otherwise claim once after idle gates.
   rows=[x for x in ExternalRuns(d).rows() if x['experiment_id']=='gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916' and x['state'] in ('RUNNING','LAUNCHING','UNKNOWN')]
   if rows:
    if len(rows)!=1 or rows[0]['resource_id']!=RID or rows[0]['tpu_name']!=NAME:raise ValueError('Another active SFT placement exists')
    a=json.loads((C/'claim.json').read_text());assert a['run_id']==rows[0]['run_id'] and a['node_id']==NODE
   else:
    state('CLAIMING');run(C.parent/'claim_central16.py',180);a=json.loads((C/'claim.json').read_text())
   store=ExternalRuns(d);row=next(x for x in store.rows() if x['run_id']==a['run_id'])
   tracking=dict(schema_version=1,identity=a['identity'],resource_id=RID,root=str(C),workers=4,total_steps=233,job_id='gemma4-cot6144-central-v6e16-smoke-r1')
   detail=json.dumps({'tracking':tracking,'phase':'PREPARING'});assert adapter_request(dict(row,detail=detail),a['identity'])['root']==str(C);store.observe(row['claim_token'],'RUNNING',detail=detail)
   # Never rerun uncertain setup/dispatch. Completed receipts must bind to this claim.
   existing=[]
   for w in range(4):
    p=C/f'runtime-dispatch-worker-{w}.json';existing.append(p.exists() and json.loads(p.read_text()).get('run_id')==a['run_id'])
   if any(existing) and not all(existing):raise ValueError('Partial runtime dispatch: inspect workers before retry')
   if not all(existing):state('STAGING_RUNTIME');run(C/'setup_runtime.py',600)
   state('WAITING_FOR_RUNTIME')
   for attempt in range(30):
    run(C/'inspect_runtime.py',75);r=json.loads((C/'replacement-runtime-current.json').read_text());statuses=[w.get('status',{}) for w in r['workers']]
    if all(s.get('run_id')==a['run_id'] and s.get('exit_code')==0 for s in statuses):break
    if any(s.get('error') or s.get('exit_code') not in (None,0) for s in statuses):raise ValueError('Worker setup failed; inspect logs')
    if attempt==29:raise TimeoutError('Runtime verification expired')
    time.sleep(15)
   state('STAGING_TRAINING');run(C/'stage_training.py',600)
   state('EXACT_CONFIG_AND_SMOKE');run(C/'start_when_ready.py',900)
   state('SMOKE_PATH_RETURNED',result=json.loads((C/'bounded-start.json').read_text()))
  except Exception as exc:state('BLOCKED_INSPECT_BEFORE_RETRY',error=type(exc).__name__+': '+str(exc))
if __name__=='__main__':main()
