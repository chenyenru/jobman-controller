import sys,time,json
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
D=ROOT/'analysis/micro-timing-gc'
def note(**kw):print(json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw)),flush=True)
assert (ROOT/'PAUSE').exists(),'v3 must stay paused'
idle();note(event='tpu-idle')
import hashlib
RUNNER=ROOT/'dev-opt2/source/qwen3vl/grpo/runner.py';want=hashlib.sha256(RUNNER.read_bytes()).hexdigest()
for i in range(8):
    ssh(i,f'mkdir -p {D}',30)
    for f in ['gc_timing_entry.py','launch.sh']:scp_to(i,D/f,f'{D}/{f}').check_returncode()
    scp_to(i,RUNNER,str(RUNNER)).check_returncode()
got=[r.stdout.split()[0] for r in parallel(f'sha256sum {RUNNER}',30)]
assert all(g==want for g in got),got
note(event='staged',runner_sha=want[:12])
server=cloud()['networkEndpoints'][0]['ipAddress']
note(event='launched',hosts=[r.stdout.strip() for r in parallel(lambda i:f'rm -rf {ROOT}/logs/micro-timing-gc-run-{i}.log {ROOT}/logs/gc-train-events-{i}.log {ROOT}/logs/micro-timing-gc; nohup bash {D}/launch.sh {i} {server} >/dev/null 2>&1 </dev/null & echo started',45)])
t0=time.time();outcome='timeout';last=None
while time.time()-t0<75*60:
    time.sleep(30)
    rs=parallel(lambda i:f'c=$(grep -a -c PROFILE_DONE {ROOT}/logs/gc-train-events-{i}.log 2>/dev/null); echo ${{c:-0}}; pgrep -u rebecca -f "[g]c_timing_entry.py" >/dev/null && echo alive || echo dead; tail -n 1 {ROOT}/logs/gc-train-events-{i}.log 2>/dev/null | cut -c1-120',45)
    st=[r.stdout.split('\n') for r in rs]
    done=[s[0].strip()=='1' for s in st];alive=[len(s)>1 and s[1].strip()=='alive' for s in st]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited';break
    if not all(alive) and any(alive):
        note(event='some-hosts-dead',alive=alive);time.sleep(60)
        rs2=parallel(lambda i:f'pgrep -u rebecca -f "[g]c_timing_entry.py" >/dev/null && echo alive || echo dead',45)
        if not all(r.stdout.strip()=='alive' for r in rs2) and not all(done):outcome='partial-exit';break
    cur=st[1][2] if len(st[1])>2 else ''
    if cur!=last:last=cur;note(event='progress',rank0_host1=cur)
note(event='finished',outcome=outcome)
parallel('pkill -KILL -u rebecca -f "[g]c_timing_entry.py"; echo ok',45)
for i in range(8):
    scp_from(i,f'{ROOT}/logs/micro-timing-gc-run-{i}.log',D/f'run-{i}.log',120)
    scp_from(i,f'{ROOT}/logs/gc-train-events-{i}.log',D/f'events-{i}.log',60)
    for p in range(8):scp_from(i,f'{ROOT}/logs/micro-timing-gc/micro-timing-{p}.jsonl',D/f'micro-timing-{p}.jsonl',60)
note(event='fetched')
