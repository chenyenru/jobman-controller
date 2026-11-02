import sys,time,json
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
D=ROOT/'analysis/integ-p384'
def note(**kw):print(json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw)),flush=True)
assert (ROOT/'PAUSE').exists(),'v3 must stay paused'
import subprocess
while subprocess.run(['systemctl','--user','is-active','--quiet','geo3k-v3-c4cb-20261012.service']).returncode==0:time.sleep(30)
idle();note(event='tpu-idle')
import hashlib
SRC=[ROOT/'dev-opt4/source'/f for f in ('qwen3vl/model.py','qwen3vl/sampler.py','qwen3vl/vision.py','qwen3vl/grpo/runtime.py','qwen3vl/grpo/runner.py','qwen3vl/grpo/training.py','qwen3vl/grpo/tracking.py','qwen3vl/rollout/qwen3vl_vanilla_rollout.py')]
for i in range(8):
    ssh(i,f'mkdir -p {D}',30)
    for f in ['integ_timing_entry.py','launch.sh','extra.env']:scp_to(i,D/f,f'{D}/{f}').check_returncode()
    for p in SRC:scp_to(i,p,p).check_returncode()
for p in SRC:
    want=hashlib.sha256(p.read_bytes()).hexdigest();got=[r.stdout.split()[0] for r in parallel(f'sha256sum {p}',30)]
    assert all(g==want for g in got),(p,got)
note(event='staged',files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in SRC},extra=(D/'extra.env').read_text())
server=cloud()['networkEndpoints'][0]['ipAddress']
note(event='launched',hosts=[r.stdout.strip() for r in parallel(lambda i:f'rm -rf {ROOT}/logs/integ-p384-run-{i}.log {ROOT}/logs/integ-events-{i}.log {ROOT}/logs/integ-p384; nohup bash {D}/launch.sh {i} {server} >/dev/null 2>&1 </dev/null & echo started',45)])
t0=time.time();outcome='timeout';last=None
while time.time()-t0<75*60:
    time.sleep(30)
    rs=parallel(lambda i:f'c=$(grep -a -c PROFILE_DONE {ROOT}/logs/integ-events-{i}.log 2>/dev/null); echo ${{c:-0}}; pgrep -u rebecca -f "[i]nteg_timing_entry.py" >/dev/null && echo alive || echo dead; tail -n 1 {ROOT}/logs/integ-events-{i}.log 2>/dev/null | cut -c1-120',45)
    st=[r.stdout.split('\n') for r in rs]
    done=[s[0].strip()=='1' for s in st];alive=[len(s)>1 and s[1].strip()=='alive' for s in st]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited';break
    if not all(alive) and any(alive):
        note(event='some-hosts-dead',alive=alive);time.sleep(60)
        rs2=parallel(lambda i:f'pgrep -u rebecca -f "[i]nteg_timing_entry.py" >/dev/null && echo alive || echo dead',45)
        if not all(r.stdout.strip()=='alive' for r in rs2) and not all(done):outcome='partial-exit';break
    cur=st[1][2] if len(st[1])>2 else ''
    if cur!=last:last=cur;note(event='progress',rank0_host1=cur)
note(event='finished',outcome=outcome)
parallel('pkill -KILL -u rebecca -f "[i]nteg_timing_entry.py"; echo ok',45)
for i in range(8):
    scp_from(i,f'{ROOT}/logs/integ-p384-run-{i}.log',D/f'run-{i}.log',120)
    scp_from(i,f'{ROOT}/logs/integ-events-{i}.log',D/f'events-{i}.log',60)
    for p in range(8):scp_from(i,f'{ROOT}/logs/integ-p384/micro-timing-{p}.jsonl',D/f'micro-timing-{p}.jsonl',60)
note(event='fetched')
