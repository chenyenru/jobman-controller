from control import *
import time
claim=json.loads((ROOT/'claim.json').read_text())
resume_step=json.loads((ROOT/'controller-state.json').read_text()).get('resume_step',16)
for tick in range(60):
 code=r"""
from pathlib import Path
import json,os,re
r=Path(ROOT_PATH);i=int(os.environ['PARITY_WORKER']);s=json.loads((r/'status'/f'worker-{i}.json').read_text());p=r/'logs'/f'worker-{i}.log'
with p.open() as f:
 f.seek(max(0,p.stat().st_size-1000000));t=f.read()
t=t.rsplit('PARITY_ATTEMPT_START '+CURRENT_CLAIM,1)[-1]
chunks=re.findall(r'rollout chunk (\d+)/80 done',t)
updates=re.findall(r'optimizer_step=(\d+)',t)
restored=re.findall(r'\[resume\] restored total_updates=(\d+) rollout_step=(\d+)',t)
print(json.dumps(dict(worker=i,state=s['state'],step=s.get('optimizer_step'),chunk=int(chunks[-1]) if chunks else None,update=int(updates[-1]) if updates else None,restored=restored[-1] if restored else None,tail=t.splitlines()[-2:] if s['state']=='FAILED' else None,identity=s['attempt_id']==CURRENT_CLAIM)))
""".replace('ROOT_PATH',repr(str(ROOT))).replace('CURRENT_CLAIM',repr(claim['run_id']))
 results=parallel(lambda i:f'PARITY_WORKER={i} python3 -c '+shlex.quote(code),30)
 rows=[]
 for i,r in enumerate(results):
  try:rows.append(json.loads(r.stdout))
  except ValueError:rows.append(dict(worker=i,error=r.stderr[-160:]))
 print(json.dumps(dict(at=time.time(),workers=rows)),flush=True)
 if all(r.get('identity') and isinstance(r.get('step'),int) and r['step']>resume_step for r in rows):break
 if any(r.get('state')=='FAILED' for r in rows):break
 time.sleep(45)
