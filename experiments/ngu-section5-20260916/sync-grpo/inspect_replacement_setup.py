import json,shlex,time
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;t=for_claim(json.loads((R/'replacement-attempt.json').read_text())['run_id'])
s="""import json,pathlib
R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/installer3')
p=R/'setup-status.json';log=R/'setup.log'
print(json.dumps({'status':json.loads(p.read_text()) if p.exists() else None,'log_tail':log.read_bytes()[-2500:].decode(errors='replace') if log.exists() else None}))"""
result=json.loads(t.ssh('python3 -c '+shlex.quote(s),timeout=60));result['checked_at']=time.time()
(R/'replacement-staging/setup-inspection.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
