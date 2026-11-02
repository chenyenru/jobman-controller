"""Wait for the next start-up milestone (or a failure) and exit so the session is notified."""
import json,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v4-v5p64-20261013')
from control import *
seen=json.loads((ROOT/'watch-start-seen.json').read_text()) if (ROOT/'watch-start-seen.json').exists() else {}
deadline=time.time()+float(sys.argv[1] if len(sys.argv)>1 else 7200)
def found(key,value):
    seen[key]=value;(ROOT/'watch-start-seen.json').write_text(json.dumps(seen));print(json.dumps({key:value}),flush=True);sys.exit(0)
while time.time()<deadline:
    st=json.loads((ROOT/'supervisor-status.json').read_text())
    ev=st.get('last_event') or {}
    if st.get('controller_error'):found('controller_error',st['controller_error'])
    if ev.get('event') in {'attempt-failed','stalled','partial-exit','tpu-missing','tpu-preempted','launch-never-started'} and seen.get('last_bad')!=ev.get('at'):found('last_bad',ev.get('at')) if False else found('event_'+str(ev.get('at')),ev)
    r=ssh(1,f'f={ROOT}/logs/train-worker-1.log; n=$(grep -n TRAIN_ATTEMPT_START $f | tail -n 1 | cut -d: -f1); tail -n +${{n:-1}} $f | grep -h -o -E "https://wandb.ai/[^ ]+/runs/[A-Za-z0-9_-]+|TRAIN_EVAL_START rollout=0|TRAIN_EVAL_RESULT=.*|optimizer_step=[0-9]+ loss=[-0-9.e]+|Traceback|RESOURCE_EXHAUSTED" | tail -n 40',60)
    text=r.stdout if r.returncode==0 else ''
    if 'wandb' not in seen and 'https://wandb.ai/' in text:found('wandb',[l for l in text.splitlines() if l.startswith('https://wandb.ai/')][-1])
    if 'eval0_result' not in seen and 'TRAIN_EVAL_RESULT=' in text:found('eval0_result',json.loads([l for l in text.splitlines() if l.startswith('TRAIN_EVAL_RESULT=')][0].split('=',1)[1]))
    if 'first_step' not in seen and 'optimizer_step=' in text:found('first_step',[l for l in text.splitlines() if l.startswith('optimizer_step=')][-1])
    if ('Traceback' in text or 'RESOURCE_EXHAUSTED' in text) and 'traceback' not in seen:found('traceback','rank-0 worker log shows Traceback/RESOURCE_EXHAUSTED')
    time.sleep(60)
print(json.dumps({'timeout':True,'phase':st.get('phase')}));sys.exit(2)
