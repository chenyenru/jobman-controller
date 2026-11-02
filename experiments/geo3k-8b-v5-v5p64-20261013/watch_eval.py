"""Wait until the held-out result for a given optimizer step appears (or the supervisor reports a problem)."""
import json,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v5-v5p64-20261013')
from control import *
step=int(sys.argv[1]);deadline=time.time()+float(sys.argv[2] if len(sys.argv)>2 else 3600)
bad={'attempt-failed','stalled','partial-exit','tpu-missing','tpu-preempted','launch-never-started'}
start=time.time()
while time.time()<deadline:
    st=json.loads((ROOT/'supervisor-status.json').read_text());ev=st.get('last_event') or {}
    if st.get('controller_error'):print(json.dumps({'controller_error':st['controller_error']}));sys.exit(1)
    if ev.get('event') in bad and ev.get('at',0)>start:print(json.dumps({'event':ev}));sys.exit(1)
    r=ssh(1,f'f={ROOT}/logs/train-worker-1.log; n=$(grep -n TRAIN_ATTEMPT_START $f | tail -n 1 | cut -d: -f1); tail -n +${{n:-1}} $f | grep -a -h -o -E "TRAIN_EVAL_(RESULT=|ALREADY_DONE ).*"',60)
    for line in (r.stdout.splitlines() if r.returncode==0 else []):
        res=json.loads(line[line.index('{'):])  # TRAIN_EVAL_RESULT=<json> or, on resume, TRAIN_EVAL_ALREADY_DONE <json>
        if res.get('optimizer_step')==step:print(json.dumps(res));sys.exit(0)
    time.sleep(60)
print(json.dumps({'timeout':True}));sys.exit(2)
