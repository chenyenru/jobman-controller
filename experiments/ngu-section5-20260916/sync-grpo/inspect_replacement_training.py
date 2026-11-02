import json,shlex,time
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;a=json.loads((R/'replacement-attempt.json').read_text());t=for_claim(a['run_id'])
code=r'''
import json,pathlib,subprocess
R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo')
snap={n:json.loads((R/n).read_text()) for n in ['worker-status.json','progress.json','replacement-restore-verified.json','replacement-smoke.json','latest-durable.json'] if (R/n).exists()}
log=R/'worker.log'
if log.exists():
 with log.open('rb') as f:f.seek(max(0,log.stat().st_size-4000));snap['log_tail']=f.read().decode(errors='replace')
dispatch=R/'replacement-production-dispatch.json'
if not dispatch.exists():dispatch=R/'replacement-dispatch.json'
unit=json.loads(dispatch.read_text())['unit']
snap['unit_state']=subprocess.check_output(['sudo','-n','systemctl','show',unit,'--property=ActiveState,SubState,Result,ExecMainStatus'],text=True)
print(json.dumps(snap))
'''
x=json.loads(t.ssh('python3 -c '+shlex.quote(code),timeout=60));x['checked_at']=time.time();(R/'replacement-monitor/direct-inspection.json').write_text(json.dumps(x,indent=2));print(json.dumps(x))
