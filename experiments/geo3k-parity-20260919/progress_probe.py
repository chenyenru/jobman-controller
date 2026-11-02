from control import *
import time
code=r'''
from pathlib import Path
import json,os,re,time
R=Path('/home/rebecca/geo3k-parity-20260919');i=int(os.environ['PARITY_WORKER'])
s=json.loads((R/'status'/f'worker-{i}.json').read_text())
p=R/'logs'/f'worker-{i}.log'
with p.open('rb') as f:f.seek(max(0,p.stat().st_size-300000));text=f.read().decode(errors='replace')
lines=text.splitlines()
chunks=[x for x in lines if re.search(r'^INFO:qwen3vl.grpo.runtime:\[step -?\d+\] rollout chunk \d+/\d+ done',x)]
updates=[x for x in lines if re.search(r'^INFO:qwen3vl.grpo.runner:\[step \d+\] optimizer_step=\d+',x)]
errors=[x for x in lines if x.startswith(('RuntimeError:','ValueError:','TypeError:','RESOURCE_EXHAUSTED:'))]
print(json.dumps(dict(worker=i,phase=s['phase'],state=s['state'],optimizer_step=s['optimizer_step'],heartbeat_at=s['heartbeat_at'],chunk=chunks[-1] if chunks else None,update=updates[-1] if updates else None,error=errors[-1] if errors and s['state']=='FAILED' else None)))
'''
if __name__=='__main__':
 rows=[]
 for i,r in enumerate(parallel(lambda i:f'PARITY_WORKER={i} python3 -c '+shlex.quote(code),45)):
  try:rows.append(json.loads(r.stdout))
  except ValueError:rows.append({'worker':i,'error':r.stderr[-400:]})
 print(json.dumps({'at':time.time(),'workers':rows},indent=2))
