import json,fcntl,os,subprocess,time,shlex,sys
from pathlib import Path
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry
from jobman.board_assignments import request_lock
import yaml
R=Path('/home/rebecca/math-transfer-20260915/europe-sft');R.mkdir(exist_ok=True)
EXP='qwen35-sft934-math500-transfer-europe-20260915';RID='europe-west4-a-v6e8-extra2-20260913:1';TPU='rebecca-europe-west4-a-v6e8-machine-2-r0914-cd6a6f';db=Database();store=ExternalRuns(db)
def atomic(p,x,y=False):
 t=p.with_suffix('.tmp-claim');t.write_text(yaml.safe_dump(x,sort_keys=False) if y else json.dumps(x,indent=2)+'\n');os.chmod(t,0o600);os.replace(t,p)
with (db.root/'external-inference-controller.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);assert not (R/'.claim.json').exists();identity=db.resource_observation_identity(RID);assert identity['tpu_name']==TPU and identity['zone']=='europe-west4-a' and identity['accelerator']=='v6e-8'
 assert not [x for x in store.rows() if x['resource_id']==RID and x['state'] in ['RUNNING','LAUNCHING','UNKNOWN']]
 with db.connect() as c:assert not c.execute("SELECT id FROM jobs WHERE current_resource=? AND status IN ('RUNNING','STARTING')",(RID,)).fetchall()
 bp=db.root/'control-board.yaml';board=yaml.safe_load(bp.read_text());assert not any(RID in e.get('assigned_resource_ids',[]) for e in board['experiments'])
 cloud=json.loads(subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',TPU,'--zone=europe-west4-a','--project=vision-mix','--format=json'],capture_output=True,text=True,check=True,timeout=90).stdout);assert cloud['state']=='READY' and cloud['acceleratorType']=='v6e-8' and len(cloud['networkEndpoints'])==1
 code="import pathlib,subprocess,json;d=[str(p) for p in pathlib.Path('/dev/vfio').iterdir() if p.name.isdigit()];assert len(d)==8;r=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True);assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip();print(json.dumps({'boot_id':pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))"
 result=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU,'--zone=europe-west4-a','--project=vision-mix','--worker=0','--command=python3 -c '+shlex.quote(code)],capture_output=True,text=True,check=True,timeout=150);boot=json.loads(result.stdout.strip().splitlines()[-1])['boot_id']
 db.register_experiment_shards(EXP,['sft500']);db.set_experiment_lifecycle(EXP,'ACTIVE',note='User authorized full v6e utilization for Qwen MATH transfer pair; direct verified HF native checkpoint download.')
 board['experiments'].append({'id':EXP,'title':'Qwen3.5 GSM8K SFT step934 · MATH500 Europe parallel evaluation','task_kind':'inference','portable_task':str(R/'eval_qwen.py'),'compatible_accelerators':['v6e-8'],'allowed_regions':['europe-west4'],'assigned_resource_ids':[RID],'checkpoint_id':'dureduck/qwen3.5-35b-a3b-gsm8k-sft-step934@549b74c9a5e67dd7d864bffd33d579278ffb19fe','priority':'normal'});BoardRegistry.model_validate(board);atomic(bp,board,True)
 with request_lock(db.root):
  p=db.root/'board-resource-assignments.json';m=json.loads(p.read_text());assert RID not in m;m[RID]={'experiment_id':EXP,'identity':identity,'observed_at':time.time(),'request_id':'math-transfer-europe-sft-20260915','reason':'Verified idle; user-authorized parallel SFT evaluation via private HF checkpoint'};atomic(p,m)
 db.update_resource(RID,'BUSY');run=store.claim(EXP,'sft500',RID,expected_tpu_name=TPU);atomic(R/'.claim.json',{'run_id':run['run_id'],'claim_token':run['claim_token'],'experiment_id':EXP,'resource_id':RID,'identity':identity,'created_at':time.time()});atomic(R/'run-identity.json',{'run_id':run['run_id'],'experiment':EXP,'tpu_name':TPU,'boot_id':boot});print(json.dumps({'experiment':EXP,'resource':RID,'phase':'CLAIMED_FOR_STAGING'}))
