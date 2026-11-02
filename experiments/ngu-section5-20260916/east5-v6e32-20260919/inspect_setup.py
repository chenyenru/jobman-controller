from ops import *
from concurrent.futures import ThreadPoolExecutor

def one(w):
 root=ROOT/('installer-worker-'+str(w));code="import pathlib,json;r=pathlib.Path("+repr(str(root))+");p=r/'setup-status.json';l=r/'setup.log';print(json.dumps({'status':json.loads(p.read_text()) if p.exists() else None,'tail':l.read_text()[-1800:] if l.exists() else ''}))"
 try:return dict(worker=w,**json.loads(ssh('python3 -c '+shlex.quote(code),worker=w,timeout=35)))
 except Exception as e:return dict(worker=w,error=str(e))
with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(one,range(8)))
(ROOT/'setup-inspection.json').write_text(json.dumps({'at':time.time(),'workers':rows},indent=2))
for row in rows:print(json.dumps(row))
