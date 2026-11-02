import sys,json
from pathlib import Path
from jobman.database import Database
from jobman.external import ExternalRuns
R=Path(__file__).parent;sys.path.insert(0,str(R));from transport import for_claim,EXPERIMENT
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905');from board_activity_observer import adapter_request
c=json.loads((R/'claim.json').read_text());t=for_claim(c['run_id']);store=ExternalRuns(Database());row=next(x for x in store.rows(EXPERIMENT) if x['run_id']==c['run_id'])
tracking=dict(schema_version=1,identity=c['identity'],resource_id=c['resource_id'],root=str(R),workers=1,total_steps=233,job_id='gemma4-cot6144-europe-v6e8-restore1')
detail=json.dumps(dict(tracking=tracking,phase='PREPARING'))
assert adapter_request(dict(row,detail=detail),c['identity'])['root']==str(R)
try:adapter_request(dict(row,detail=detail),dict(c['identity'],tpu_name='wrong'));raise AssertionError('wrong identity accepted')
except ValueError:pass
store.observe(row['claim_token'],'UNKNOWN',detail=detail)
(R/'observer-registration.json').write_text(json.dumps(tracking,indent=2)+'\n');print('TRACKING_REGISTERED')
