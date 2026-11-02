import sys,json,subprocess,time
from pathlib import Path
C=Path(__file__).resolve().parent
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_activity_observer import adapter_request
from jobman.database import Database
from jobman.external import ExternalRuns
a=json.loads((C/'claim.json').read_text());store=ExternalRuns(Database());row=next(x for x in store.rows() if x['run_id']==a['run_id'])
assert not (C/'restore2-r2-dispatch-started.json').exists(),'Inspect existing retry before dispatch'
tracking=dict(schema_version=1,identity=a['identity'],resource_id=row['resource_id'],root=str(C),workers=8,total_steps=233,job_id='gemma4-cot6144-central-v6e32-restore2-smoke-r2')
detail=json.dumps(dict(tracking=tracking,phase='REPAIRED_SMOKE_PREPARING'))
assert adapter_request(dict(row,detail=detail),a['identity'])['root']==str(C)
store.observe(row['claim_token'],'RUNNING',detail=detail)
for script,bound in [('preflight_restore_step2_split.py',650),('dispatch_restore_step2_split.py',240)]:
 result=subprocess.run([sys.executable,str(C/script)],timeout=bound)
 if result.returncode:raise SystemExit(result.returncode)
