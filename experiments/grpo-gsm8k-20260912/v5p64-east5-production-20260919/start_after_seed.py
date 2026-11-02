import json,time
from pathlib import Path
import controller
P=Path(__file__).parent
while True:
 p=P/'seed-status.json';s=json.loads(p.read_text()) if p.exists() else {}
 if s.get('phase')=='COMPLETE':
  assert s['step']==2 and s['revision']==controller.PLAN['resume_request']['revision']
  assert s['checkpoint_uri']==controller.PLAN['resume_request']['target_actor_root']+'/2'
  break
 if s.get('phase')=='FAILED':raise RuntimeError('Full-state seed failed: '+str(s.get('error')))
 time.sleep(15)
controller.main()
