"""Bounded status and log inspection for a named tracked central SFT phase."""
import sys,json,shlex,time,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C.parent));from transport import for_claim

def main():
 p=argparse.ArgumentParser();p.add_argument('--job',choices=['gemma4-cot6144-east5-v6e32-fresh-smoke-r2','gemma4-cot6144-east5-v6e32-fresh-smoke-r1','gemma4-cot6144-east5-v6e32-config-fresh-r1','gemma4-cot6144-east5-v6e32-restore2-smoke-r2','gemma4-cot6144-east5-v6e32-config-restore2-r2','gemma4-cot6144-east5-v6e32-restore2-smoke', 'gemma4-cot6144-east5-v6e32-config-restore2-r1'],required=True);args=p.parse_args();a=json.loads((C/'claim.json').read_text())
 def one(w):
  prefix=str(C/(args.job+'.worker-'+str(w)));code="import json;from pathlib import Path;p=Path("+repr(prefix+'.status.json')+");l=Path("+repr(prefix+'.log')+");print(json.dumps({'status':json.loads(p.read_text()) if p.exists() else None,'log_tail':l.read_text()[-4500:] if l.exists() else None}))"
  try:return dict(worker=w,**json.loads(for_claim(a['run_id'],w).ssh('python3 -c '+shlex.quote(code),timeout=60)))
  except Exception as e:return dict(worker=w,error=str(e))
 with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(one,range(8)))
 r={'at':time.time(),'run_id':a['run_id'],'node_id':a['node_id'],'job':args.job,'workers':rows};(C/(args.job+'-current.json')).write_text(json.dumps(r,indent=2));print(json.dumps(r))
if __name__=='__main__':main()
