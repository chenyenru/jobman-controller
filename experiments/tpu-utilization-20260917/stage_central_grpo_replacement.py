"""Fenced source-only staging: no credentials, runtime execution, or training."""
import sys,json,time,fcntl,subprocess,shlex,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent;R=Path('/home/rebecca/grpo-gsm8k-20260912')
sys.path.insert(0,str(R));import auto_gemma_v6e32_smoke as transport
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_assignments import request_lock
RID='us-central1-b-v6e32-five-20260915:0';EID='gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1'
STATE=P/'central-grpo-replacement-source-staging.json'
def save(s):
 s['at']=time.time();q=STATE.with_suffix('.tmp');q.write_text(json.dumps(s,indent=2)+'\n');q.replace(STATE)
def main():
 with (P/'central-grpo-source-staging.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  db=Database();store=ExternalRuns(db);reader=ExactTpuReader();i=db.resource_observation_identity(RID);n=reader.describe(i)
  assert str(n['id'])=='879480011912368424' and n['state']=='READY' and n['health']=='HEALTHY'
  state=json.loads(STATE.read_text()) if STATE.exists() else {'identity':i,'node_id':n['id'],'phase':'PREPARING'}
  assert state['identity']==i and state['node_id']==n['id']
  aliases=transport._known_host_aliases(n,8,transport.HOSTS)
  row=next(x for x in transport.snapshot(db)['resources'] if x['resource_id']==RID)
  assert row['job_id'] is None and row['reservation'].get('kind')=='NONE'
  if not state.get('run_id'):
   subprocess.run([sys.executable,str(P/'verify_central_allocation.py'),RID],stdout=subprocess.DEVNULL,check=True,timeout=510)
   idle=json.loads((P/'allocation-idle-us-central1-b-v6e32-five-20260915-0.json').read_text())
   assert idle['all_idle'] and idle['stable'] and idle['identity']==i and time.time()-idle['at']<120
   with request_lock(db.root):
    assert db.resource_observation_identity(RID)==i
    assert not any(x['state'] in transport.ACTIVE and (x['experiment_id']==EID or x['resource_id']==RID) for x in store.rows())
    run=store.claim(EID,'gsm8k-grpo',RID,expected_tpu_name=i['tpu_name']);state['run_id']=run['run_id'];state['phase']='CLAIMED';save(state)
  run=next(x for x in store.rows(EID) if x['run_id']==state['run_id']);assert run['state'] in transport.ACTIVE
  target='/home/rebecca/grpo-staging/'+run['run_id'];state['remote_root']=target
  names=['external_entry.sh','run_nonpathways.sh','runtime_patch.py','tracked_entry.py','wandb_command.py','maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz','tpu_inference-0.0.0.post2.tar.gz','central1_rlzero_prepare.sh','rlzero_train_entry.py','rlzero_correctness.py','rlzero_gemma_central_smoke_r2.yml','central_rlzero_smoke.sh']
  specs=[{'source':str(R/x),'destination':target+'/'+x,'sha256':hashlib.sha256((R/x).read_bytes()).hexdigest()} for x in names]
  state['files']=specs;state['phase']='STAGING_SOURCES';save(state)
  store.observe(run['claim_token'],'UNKNOWN',detail=json.dumps({'phase':'STAGING_SOURCES','source_staging_receipt':str(STATE),'remote_root':target,'training_dispatched':False,'next_action':'Run tracked replacement runtime setup using existing credential approval'}))
  def stage(w):
   assert reader.describe(i)['id']==n['id'] and db.resource_observation_identity(RID)==i
   options,host=transport.ssh_args(n,aliases,w)
   transport.remote(n,aliases,w,'mkdir -p '+shlex.quote(target),30)
   for f in specs:
    check='import pathlib,hashlib; p=pathlib.Path('+repr(f['destination'])+'); print("missing" if not p.exists() else hashlib.sha256(p.read_bytes()).hexdigest())'
    have=transport.remote(n,aliases,w,'python3 -c '+shlex.quote(check),30).strip()
    if have=='missing':transport.command(['scp',*options,f['source'],host+':'+f['destination']],300)
    elif have!=f['sha256']:raise ValueError('Existing staged file conflicts; preserve it')
    assert transport.remote(n,aliases,w,'python3 -c '+shlex.quote(check),30).strip()==f['sha256']
   return {'worker':w,'phase':'SOURCES_STAGED','at':time.time(),'files':len(specs)}
  with ThreadPoolExecutor(max_workers=8) as pool:state['workers']=list(pool.map(stage,range(8)))
  assert reader.describe(i)['id']==n['id'] and db.resource_observation_identity(RID)==i
  state['phase']='SOURCES_STAGED';state['training_dispatched']=False;save(state);print('Source-only staging verified on all eight workers',flush=True)
if __name__=='__main__':main()
