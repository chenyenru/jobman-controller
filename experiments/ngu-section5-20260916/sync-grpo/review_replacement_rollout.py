import json,shlex,time
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;t=for_claim(json.loads((R/'replacement-attempt.json').read_text())['run_id'])
code=r'''
import json,pathlib,hashlib
p=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo/step-00012/batch.json');raw=p.read_bytes();b=json.loads(raw)
s=[]
for g in b['groups']:
 cs=g['completions'];s.append({'row':g['row_index'],'label':g['label'],'correct':sum(c['correct'] for c in cs),'samples':[{'correct':c['correct'],'tokens':len(c['tokens']),'finish':c['finish_reason'],'head':c['text'][:300],'tail':c['text'][-650:]} for c in [next(c for c in cs if c['correct']),next(c for c in cs if not c['correct'])]]})
print(json.dumps({'batch_sha256':hashlib.sha256(raw).hexdigest(),'generation_policy_step':b['generation_policy_step'],'groups':s}))
'''
x=json.loads(t.ssh('python3 -c '+shlex.quote(code),timeout=60));x['checked_at']=time.time();(R/'replacement-monitor/rollout-review-evidence.json').write_text(json.dumps(x,indent=2));print(json.dumps(x))
