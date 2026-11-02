"""Resume the existing source-staging claim into tracked runtime setup only."""
import sys,json,time,fcntl,subprocess,shlex,hashlib,netrc,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent;R=Path('/home/rebecca/grpo-gsm8k-20260912')
sys.path.insert(0,str(R));import auto_gemma_v6e32_smoke as t
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_assignments import request_lock
RID='us-central1-b-v6e32-two-20260914:1';JOB='gemma4-rlzero-central-generation8-prepare-20260918';STATE=P/'central-grpo-setup-retry1.json'
def save(s):
 s['at']=time.time();f=STATE.with_suffix('.tmp');f.write_text(json.dumps(s,indent=2)+'\n');f.replace(STATE)
def main():
 with (P/'central-grpo-source-staging.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert (P/'rebecca-credential-copy-authorization.json').exists()
  staged=json.loads((P/'central-grpo-source-staging.json').read_text());assert staged['phase']=='SOURCES_STAGED'
  db=Database();store=ExternalRuns(db);reader=ExactTpuReader();i=db.resource_observation_identity(RID);n=reader.describe(i)
  assert i==staged['identity'] and str(n['id'])==str(staged['node_id']) and n['state']=='READY'
  run=next(x for x in store.rows() if x['run_id']==staged['run_id']);assert run['state'] in t.ACTIVE
  assert not any(x['run_id']!=run['run_id'] and x['state'] in t.ACTIVE and (x['resource_id']==RID or x['experiment_id']==run['experiment_id']) for x in store.rows())
  row=next(x for x in t.snapshot(db)['resources'] if x['resource_id']==RID);assert row['job_id'] is None
  state=json.loads(STATE.read_text()) if STATE.exists() else {'run_id':run['run_id'],'identity':i,'node_id':n['id'],'job_id':JOB,'phase':'PREPARING'}
  assert state['identity']==i and state['run_id']==run['run_id']
  if state['phase'] in ('DISPATCHING','DISPATCHED'):raise ValueError('Inspect existing setup; never duplicate dispatch')
  aliases=t._known_host_aliases(n,8,t.HOSTS)
  def preserve_failed(w):
   prefix=str(R/(JOB+f'.worker-{w}'))
   code="import json,pathlib,shutil; p=pathlib.Path("+repr(prefix)+"); v=json.loads(pathlib.Path(str(p)+'.status.json').read_text()); assert v['run_id']=="+repr(run['run_id'])+" and v['state']=='FAILED' and v['exit_code']==-15 and v.get('optimizer_step') is None; [shutil.copyfile(str(p)+suffix,str(p)+'.failed-attempt1'+suffix) for suffix in ('.status.json','.log') if not pathlib.Path(str(p)+'.failed-attempt1'+suffix).exists()]"
   # Verification only: this launcher cannot enable lingering or change system settings.
   t.remote(n,aliases,w,'test "$(loginctl show-user rebecca -p Linger --value)" = yes && python3 -c '+shlex.quote(code),45)
  with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(preserve_failed,range(8)))

  entry=P/'central_generation8_prepare.sh';entry.write_text((R/'central1_rlzero_prepare.sh').read_text().replace('rebecca-jobman-us-central1-b-v6e32-two-20260914-1',i['tpu_name']))
  subprocess.run(['bash','-n',str(entry)],check=True)
  auth=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai');assert auth
  secret=P/'.central-wandb-netrc';fd=os.open(secret,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
  with os.fdopen(fd,'w') as f:f.write('machine api.wandb.ai\n login '+auth[0]+'\n password '+auth[2]+'\n')
  names=['external_entry.sh','run_nonpathways.sh','runtime_patch.py','tracked_entry.py','wandb_command.py','maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz','tpu_inference-0.0.0.post2.tar.gz']
  files=[(R/x,R/x) for x in names]+[(entry,R/entry.name),(secret,Path('/home/rebecca/.netrc'))]
  assets=Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets');files += [(x,x) for x in assets.iterdir() if x.is_file()]
  specs=[{'source':str(a),'destination':str(b),'sha256':hashlib.sha256(a.read_bytes()).hexdigest()} for a,b in files]
  detail={'launch':'tracked-log-wrapper','phase':'STAGING','tracking':dict(schema_version=1,root=str(R),job_id=JOB,config_name='rl_gsm8k_gemma4_26b_a4b_base_start.yml',total_steps=0,stage='runtime-and-checkpoint-preparation',wandb_project='gsm8k-grpo-maxtext-tunix',wandb_run_name=JOB)}
  state['phase']='STAGING';save(state);store.observe(run['claim_token'],'UNKNOWN',detail=json.dumps(detail))
  with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lambda w:t.stage_worker(n,aliases,w,specs),range(8)))
  state['phase']='STAGED';save(state)
  from central_platform import source as platform_source
  source=platform_source()
  from jobman.board_probe import _topology
  family,devices=_topology(i['accelerator'],8)
  def probe(w):
   request={'index':w,'family':family,'devices_expected':devices,'capacity_script_sha256':[]}
   try:return json.loads(t.remote(n,aliases,w,'sudo -n python3 -c '+shlex.quote(source)+' '+shlex.quote(json.dumps(request)),60))
   except subprocess.CalledProcessError as error:
    raise RuntimeError('Worker '+str(w)+' probe failed: '+error.stderr[-1500:]) from None
  checked=time.time()
  with ThreadPoolExecutor(max_workers=8) as pool:workers=list(pool.map(probe,range(8)))
  current=reader.describe(i)
  idle={'checked_at':checked,'completed_at':time.time(),'identity':i,'cloud_node_id':n['id'],'workers':workers,'physical_identity_rechecked':current['id']==n['id'] and current['networkEndpoints']==n['networkEndpoints'] and db.resource_observation_identity(RID)==i}
  idle['verified_idle']=idle['physical_identity_rechecked'] and all(w.get('device_idle') is True and not w.get('error') for w in workers)
  (P/'central-grpo-dispatch-idle.json').write_text(json.dumps(idle,indent=2)+'\n')
  assert idle['verified_idle'] and time.time()-checked<120
  with request_lock(db.root):
   assert db.resource_observation_identity(RID)==i and reader.describe(i)['id']==n['id']
   assert next(x for x in store.rows() if x['run_id']==run['run_id'])['state'] in t.ACTIVE
   state['phase']='DISPATCHING';save(state)
   def dispatch(w):
    prefix=str(R/(JOB+f'.worker-{w}'));marker=prefix+'.retry1.dispatch-once'
    cmd=['systemd-run','--user','--unit='+JOB+f'-retry1-w{w}','--property=RuntimeMaxSec=5400','--','env','PYTHONUNBUFFERED=1','TPU_NAME='+i['tpu_name'],'TPU_ZONE=us-central1-b','TPU_WORKER_COUNT=8','TPU_ACCELERATOR=v6e-32','JOBMAN_QUEUE_NAME='+i['queue_name'],'JOB_ID='+JOB,'ATTEMPT=2','GRPO_WORKER='+str(w),'BUCKET_MOUNT=/home/rebecca/bucket','python3',str(R/'tracked_entry.py'),'--log',prefix+'.log','--status',prefix+'.status.json','--run-id',run['run_id'],'--job-id',JOB,'--worker',str(w),'--total-steps','0','--wandb-project','gsm8k-grpo-maxtext-tunix','--wandb-run-name',JOB,'--','bash',str(R/entry.name)]
    t.remote(n,aliases,w,'mkdir '+shlex.quote(marker)+' && '+shlex.join(cmd),45)
   with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(dispatch,range(8)))
   state['phase']='DISPATCHED';state['production_dispatched']=False;save(state);detail['phase']='runtime-and-checkpoint-preparation';store.observe(run['claim_token'],'RUNNING',detail=json.dumps(detail))
  print('Tracked setup dispatched on all eight workers; no training yet.',flush=True)
if __name__=='__main__':main()
