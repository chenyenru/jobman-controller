"""Inspect every current claimed SFT setup worker without dispatching."""
import sys,json,shlex,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C.parent))
from central16_transport import for_claim

def main():
 a=json.loads((C/'claim.json').read_text());code="import pathlib,json; p=pathlib.Path('/home/rebecca/gemma4-cot6144-central-v6e16-runtime/bootstrap-status.json'); print(p.read_text() if p.exists() else json.dumps({'phase':'STATUS_NOT_FOUND'}))"
 def one(w):
  try:
   status=json.loads(for_claim(a['run_id'],w).ssh('python3 -c '+shlex.quote(code),timeout=60))
   if status.get('run_id')!=a['run_id']:raise ValueError('Setup status is not bound to current claim')
   return {'worker':w,'status':status}
  except Exception as e:return {'worker':w,'error':str(e)}
 with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(one,range(4)))
 r={'at':time.time(),'node_id':a['node_id'],'run_id':a['run_id'],'workers':rows};(C/'replacement-runtime-current.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
if __name__=='__main__':main()
