import json,shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from transport import for_claim
C=Path(__file__).parent;c=json.loads((C/'claim.json').read_text())
code="import pathlib,json;p=pathlib.Path('/home/rebecca/gemma4-cot6144-central-runtime');s=p/'bootstrap-status.json';l=p/'bootstrap.log';print(json.dumps({'status':json.loads(s.read_text()) if s.exists() else None,'tail':l.read_text()[-1000:] if l.exists() else None}))"
def one(w):
 try:return dict(worker=w,**json.loads(for_claim(c['run_id'],w).ssh('python3 -c '+shlex.quote(code),timeout=60)))
 except Exception as e:return dict(worker=w,error=str(e))
with ThreadPoolExecutor(max_workers=4) as p:r=list(p.map(one,range(4)))
(C/'runtime-current.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
