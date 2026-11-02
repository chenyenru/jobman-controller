import fcntl,json,os,time,sys,subprocess,shlex
from pathlib import Path
sys.path.insert(0,'/home/rebecca/repo/jobman')
import yaml
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_assignments import request_lock
R=Path(__file__).parent;OLDROOT=Path('/home/rebecca/gsm8k-zero-shot-matched-20260915')
EXP='qwen35-base-sft-math500-transfer-20260915';old=json.loads((OLDROOT/'.claim.json').read_text());RID=old['resource_id'];TPU=old['identity']['tpu_name']
def atomic(p,x,y=False):
 t=p.with_suffix('.tmp-claim');t.write_text(yaml.safe_dump(x,sort_keys=False) if y else json.dumps(x,indent=2)+'\n');os.chmod(t,0o600);os.replace(t,p)
db=Database();store=ExternalRuns(db)
with (db.root/'external-inference-controller.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 assert not (R/'.claim.json').exists(),'Existing claim; inspect it'
 assert json.loads((OLDROOT/'qwen-monitor-status.json').read_text())['phase']=='COMPLETE','GSM8K finalization not complete'
 assert next(x for x in store.rows(old['experiment_id']) if x['run_id']==old['run_id'])['state']=='SUCCEEDED'
 assert not [x for x in store.rows() if x['resource_id']==RID and x['state'] in ['LAUNCHING','RUNNING','UNKNOWN']]
 assert db.resource_observation_identity(RID)==old['identity']
 with db.connect() as c:assert not c.execute("SELECT id FROM jobs WHERE current_resource=? AND status IN ('RUNNING','STARTING')",(RID,)).fetchall()
 code="""import json,pathlib,subprocess
r=pathlib.Path('/home/rebecca/gsm8k-zero-shot-matched-20260915');s=json.loads((r/'wrapper-status.json').read_text());assert s['phase']=='COMPLETE' and s['exit_code']==0 and s['child_pid'] is None
f=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True);assert f.returncode==1 and not f.stdout.strip() and not f.stderr.strip()
print(json.dumps({'boot_id':pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))"""
 probe=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU,'--zone=us-east5-b','--project=vision-mix','--worker=0','--command=python3 -c '+shlex.quote(code)],check=True,capture_output=True,text=True,timeout=150)
 boot=json.loads(probe.stdout.strip().splitlines()[-1])['boot_id']
 db.register_experiment_shards(EXP,['qwen-base-and-sft']);db.set_experiment_lifecycle(EXP,'ACTIVE',note='User authorized Qwen Base/SFT transfer evaluation, frozen stratified MATH test500, seed42, zero-shot 2048 new tokens.')
 bp=db.root/'control-board.yaml';board=yaml.safe_load(bp.read_text());assert not any(e['id']==EXP for e in board['experiments'])
 board['experiments'].append({'id':EXP,'title':'Qwen3.5 Base vs GSM8K SFT · MATH test500 transfer','task_kind':'inference','portable_task':str(R/'eval_qwen.py'),'compatible_accelerators':['v6e-8'],'allowed_regions':['us-east5'],'assigned_resource_ids':[RID],'checkpoint_id':'qwen35-base-step0+sft-step934','priority':'normal','worker_status_path':str(R/'wrapper-status.json'),'worker_log_path':str(R/'worker.log'),'protocol_manifest_paths':[str(R/'qwen-base/protocol.json'),str(R/'qwen-sft/protocol.json')]});atomic(bp,board,True)
 with request_lock(db.root):
  p=db.root/'board-resource-assignments.json';m=json.loads(p.read_text());assert RID not in m
  m[RID]={'experiment_id':EXP,'identity':old['identity'],'observed_at':time.time(),'reason':'Authorized MATH transfer evaluation after verified GSM8K completion','request_id':'math-transfer-20260915'};atomic(p,m)
 db.update_resource(RID,'BUSY');run=store.claim(EXP,'qwen-base-and-sft',RID,expected_tpu_name=TPU)
 atomic(R/'.claim.json',{'run_id':run['run_id'],'claim_token':run['claim_token'],'experiment_id':EXP,'resource_id':RID,'identity':old['identity'],'created_at':time.time()})
 atomic(R/'run-identity.json',{'run_id':run['run_id'],'experiment':EXP,'tpu_name':TPU,'boot_id':boot})
 print(json.dumps({'experiment':EXP,'state':run['state'],'resource':RID}))
