from ops import *
import sys,fcntl,yaml
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_assignments import request_lock,read_requests
from jobman.board import BoardRegistry
D=Database();S=ExternalRuns(D)
e=rpc("import pathlib,json,subprocess,time;ds=[f'/dev/vfio/{i}' for i in range(8)];assert all(pathlib.Path(d).is_char_device() for d in ds);p=subprocess.run(['sudo','-n','fuser',*ds],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip();print(json.dumps({'at':time.time(),'boot_id':pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))")
with (D.root/'external-inference-controller.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with request_lock(D.root):
  i=D.resource_observation_identity(RID);assert i['tpu_name']==TPU
  assert not any(x['resource_id']==RID and x['state'] in ['RUNNING','LAUNCHING','UNKNOWN'] for x in S.rows())
  assert not any(x['status']=='PENDING' and any(a['resource_id']==RID for a in x['assignments']) for x in read_requests(D.root)['requests'])
  with D.connect() as db:assert not db.execute("SELECT id FROM jobs WHERE current_resource=? AND status NOT IN ('SUCCEEDED','FAILED','CANCELLED','BLOCKED','ARCHIVED')",(RID,)).fetchone()
  bpath=D.root/'control-board.yaml';b=yaml.safe_load(bpath.read_text());save(R/'prior-board.json',b)
  for x in b['experiments']:
   if RID in x.get('assigned_resource_ids',[]):
    x['assigned_resource_ids'].remove(RID)
  # A re-claim after a lost host reuses the board entry and points it at the new resource.
  b['experiments']=[x for x in b['experiments'] if x['id']!=EXP]
  b['experiments'].append({'id':EXP,'title':'Qwen3 4B DeepScaleR GRPO step 35 · AIME 2025','task_kind':'inference','compatible_accelerators':['v6e-8'],'allowed_regions':['europe-west4'],'assigned_resource_ids':[RID],'priority':'high'})
  BoardRegistry.model_validate(b);tmp=bpath.with_suffix('.aime-tmp');tmp.write_text(yaml.safe_dump(b,sort_keys=False));tmp.replace(bpath)
  mpath=D.root/'board-resource-assignments.json';m=json.loads(mpath.read_text());save(R/'prior-routing.json',m.get(RID));m[RID]={'experiment_id':EXP,'identity':i,'observed_at':time.time(),'request_id':'user-grpo-eval-20260922','reason':'User-requested AIME eval of latest DeepScaleR GRPO checkpoint (step 35)'};save(mpath,m)
  D.register_experiment_shards(EXP,['aime2025-64']);D.set_experiment_lifecycle(EXP,'ACTIVE',note='User-requested AIME 2025 eval of DeepScaleR GRPO step 35 with the base-eval protocol; weights from public HF full-state archive')
  c=S.claim(EXP,'aime2025-64',RID,expected_tpu_name=TPU);save(R/'claim.json',{**c,'identity':i,'boot_id':e['boot_id']});D.update_resource(RID,'BUSY')
  S.observe(c['claim_token'],'RUNNING',detail=json.dumps({'phase':'STAGING','root':str(R),'progress':{'completed':0,'total':1920},'status_path':str(R/'worker-status.json')}))
print('Exclusive AIME claim acquired')
