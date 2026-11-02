import sys,json,time,pathlib,fcntl
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.board import build_snapshot,load_registry,default_registry_path
from jobman.board_probe import probe_resource
R=pathlib.Path(__file__).parent
lock=(R/'verify.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
d=Database();s=build_snapshot(d,load_registry(default_registry_path(d)))
state=json.loads((R/'verification.json').read_text()) if (R/'verification.json').exists() else {}
# Every ready, assigned resource is eligible, including newly registered future runs.
for r in s['resources']:
 if r.get('cloud_state')!='READY' or not r.get('assigned_experiment_id'):continue
 identity=r.get('assignment_identity');old=state.get(r['resource_id'],{})
 if old.get('identity')==identity and time.time()-old.get('at',0)<300:continue
 try:result=probe_resource(d,r)
 except Exception as e:result={'error':str(e)}
 state[r['resource_id']]={'identity':identity,'at':time.time(),'result':result}
 p=R/'verification.tmp';p.write_text(json.dumps(state,indent=2));p.replace(R/'verification.json')
 print(r['resource_id'],json.dumps(result),flush=True)
