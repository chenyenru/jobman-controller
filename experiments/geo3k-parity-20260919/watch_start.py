from control import *
import time,re
for _ in range(35):
 state=json.loads((ROOT/'controller-state.json').read_text())
 code=r'''from pathlib import Path
import re,json
p=Path('/home/rebecca/geo3k-parity-20260919/logs/worker-2.log')
with p.open('rb') as f:f.seek(max(0,p.stat().st_size-100000));s=f.read().decode(errors='replace')
lines=s.splitlines()
chunks=[x for x in lines if re.search(r'^INFO:qwen3vl.grpo.runtime:\[step -?\d+\] rollout chunk \d+/\d+ done',x)]
updates=[x for x in lines if re.search(r'^INFO:qwen3vl.grpo.runner:\[step \d+\] optimizer_step=',x)]
print(json.dumps(dict(chunk=chunks[-1] if chunks else None,update=updates[-1] if updates else None,tail=lines[-2:])))'''
 r=ssh(2,'python3 -c '+shlex.quote(code),30)
 print(json.dumps(dict(at=time.time(),phase=state.get('phase'),optimizer_step=state.get('optimizer_step'),failures=state.get('failures_without_progress'),worker_states=[x.get('state') for x in state.get('workers',[])],primary=json.loads(r.stdout) if r.returncode==0 else {'error':r.stderr[-200:]})),flush=True)
 if state.get('optimizer_step') or state.get('phase')=='pending-recovery':break
 time.sleep(45)
