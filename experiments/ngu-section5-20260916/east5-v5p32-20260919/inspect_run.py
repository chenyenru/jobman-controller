from ops import *
from concurrent.futures import ThreadPoolExecutor

def one(w):
 code="import pathlib,json; r=pathlib.Path("+repr(str(ROOT))+"); names=['worker-status.json','coordinator-status.json','wandb.json']; v={n:json.loads((r/n).read_text()) for n in names if (r/n).exists()}; v['logs']={n:(r/n).read_text()[-4500:] for n in ['worker.log','coordinator.log','agent.log'] if (r/n).exists()};print(json.dumps(v))"
 try:return dict(worker=w,**json.loads(ssh('python3 -c '+shlex.quote(code),worker=w,timeout=45)))
 except Exception as e:return dict(worker=w,error=str(e))
with ThreadPoolExecutor(max_workers=4) as p:rows=list(p.map(one,range(4)))
(ROOT/'current-inspection.json').write_text(json.dumps(dict(at=time.time(),workers=rows),indent=2))
for row in rows:
 print(json.dumps(dict(worker=row['worker'],error=row.get('error'),status=row.get('worker-status.json'),coordinator={k:v for k,v in row.get('coordinator-status.json',{}).items() if k in ['phase','step','optimizer_step','error','at','workers_ready']},wandb=row.get('wandb.json'),logs={k:v[-1800:] for k,v in row.get('logs',{}).items()})))
