from control import *
import time,sys
deadline=time.time()+5400
while time.time()<deadline:
 rs=parallel(f'cat {ROOT}/status/diag-worker-*.json 2>/dev/null || echo "{{}}"; echo; grep -E "Traceback|Error|BASELINE_EVAL_WRITTEN|rollout chunk [0-9]+/7 done" {ROOT}/logs/diag-worker-*.log 2>/dev/null | tail -n 1 | tr -cd "[:print:] " | tail -c 250',timeout=45)
 out=[]
 for i,r in enumerate(rs):
  try:s=json.loads(r.stdout.split('\n')[0] or '{}')
  except Exception:s={}
  out.append((i,s.get('state'),s.get('phase'),s.get('jax_rank'),s.get('eval_chunks_done')))
 print(time.strftime('%H:%M:%S'),out,flush=True)
 states=[o[1] for o in out]
 if all(s in ('SUCCEEDED','FAILED') for s in states) and states:
  print('DONE',states);[print(i,r.stdout[-400:]) for i,r in enumerate(rs) if 'FAILED' in r.stdout];sys.exit(0 if all(s=='SUCCEEDED' for s in states) else 1)
 if any(s=='FAILED' for s in states):
  time.sleep(60);continue
 time.sleep(45)
print('TIMEOUT');sys.exit(2)
