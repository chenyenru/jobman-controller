import json,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v5p64-20261009')
from control import *
deadline=time.time()+3600;seen=0;was_alive=False
while time.time()<deadline:
    r=ssh(1,f'grep -h "^PROFILE " {ROOT}/logs/profile-1.log; grep -c -E "Traceback|RESOURCE_EXHAUSTED" {ROOT}/logs/profile-1.log; pgrep -u rebecca -f "[p]rofile_rollout.py" >/dev/null && echo ALIVE || echo EXITED',60)
    lines=r.stdout.splitlines() if r.returncode==0 else []
    ev=[json.loads(l[8:]) for l in lines if l.startswith('PROFILE ')]
    for e in ev[seen:]:print(json.dumps(e),flush=True)
    seen=len(ev)
    was_alive=was_alive or 'ALIVE' in lines
    if any(e.get('event') in ('done','failed') for e in ev) or ('EXITED' in lines and was_alive):
        print('FINISHED' if any(e.get('event')=='done' for e in ev) else 'STOPPED',lines[-2:] ,flush=True);sys.exit(0)
    time.sleep(45)
print('TIMEOUT');sys.exit(2)
