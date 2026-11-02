"""Wait for the concrete HF seed, then enter the production launch/recovery adapter."""
import json,os,time
from pathlib import Path
import controller as c
P=Path(__file__).parent
old=P.parent/'v6e16-production-20260919'
node=json.loads((old/'controller-state.json').read_text())['attempt']['node']
while True:
 s=json.loads((P/'controller-state.json').read_text())
 if s.get('attempt'):break
 code="import json,pathlib,sys;q=json.load(sys.stdin);p=pathlib.Path(q['root'])/'seed-status.json';print(json.dumps(json.loads(p.read_text()) if p.exists() else {'phase':'WAITING_FOR_SEED'}))"
 receipt=P/'seed-status.json'
 seed=json.loads(receipt.read_text()) if receipt.exists() else {}
 if seed.get('phase')!='COMPLETE':seed=c.remote(node,0,code,dict(root=str(P)))
 c.atomic(P/'seed-status.json',seed)
 if seed['phase']=='COMPLETE':
  assert seed['step']==2 and seed['revision']==c.PLAN['resume_request']['revision']
  assert seed['checkpoint_uri']==c.PLAN['resume_request']['target_actor_root']+'/2'
  break
 if seed['phase']=='FAILED':
  s.update(phase='SEED_FAILED',reason=seed.get('error'),observed_at=time.time());c.atomic(P/'controller-state.json',s);raise RuntimeError(seed.get('error'))
 s.update(phase='STAGING_HF_CHECKPOINT',seed=seed,observed_at=time.time());c.atomic(P/'controller-state.json',s)
 time.sleep(45)
c.PLAN=json.loads((P/'plan.json').read_text())
c.main()
