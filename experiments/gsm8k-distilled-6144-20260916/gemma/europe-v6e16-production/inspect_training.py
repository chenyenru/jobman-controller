import json,shlex,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from transport import for_claim
C=Path(__file__).parent;c=json.loads((C/'claim.json').read_text());job='gemma4-cot6144-europe-v6e16-production-20260918-r1'
def one(w):
 prefix=str(C/(job+'.worker-'+str(w)))
 code='import pathlib,json; s=pathlib.Path('+repr(prefix+'.status.json')+');l=pathlib.Path('+repr(prefix+'.log')+');print(json.dumps({"status":json.loads(s.read_text()) if s.exists() else None,"tail":l.read_text()[-2400:] if l.exists() else None}))'
 try:return dict(worker=w,**json.loads(for_claim(c['run_id'],w).ssh('python3 -c '+shlex.quote(code),timeout=60)))
 except Exception as e:return dict(worker=w,error=str(e))
with ThreadPoolExecutor(max_workers=4) as p:r=list(p.map(one,range(4)))
result=dict(at=time.time(),run_id=c['run_id'],workers=r);(C/'training-current.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
