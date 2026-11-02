import sys,time,json
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
D=ROOT/'analysis/train-bench'
def note(**kw):print(json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw)),flush=True)
assert (ROOT/'PAUSE').exists(),'v3 must stay paused'
idle();note(event='tpu-idle')
for i in range(8):
    ssh(i,f'mkdir -p {D}',30)
    for f in ['bench_stall.py','launch.sh','sampler.sh']:scp_to(i,D/f,f'{D}/{f}').check_returncode()
server=cloud()['networkEndpoints'][0]['ipAddress']
note(event='launched',hosts=[r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/bench-train-{i}.log {ROOT}/logs/bench-train-{i}.log; rm -f {ROOT}/logs/sampler-{i}.log; (setsid nohup bash {D}/sampler.sh {ROOT}/logs/sampler-{i}.log >/dev/null 2>&1 </dev/null &); nohup bash {D}/launch.sh {i} {server} >/dev/null 2>&1 </dev/null & echo started',45)])
t0=time.time();outcome='timeout';last=None
while time.time()-t0<75*60:
    time.sleep(30)
    rs=parallel(lambda i:f'c=$(grep -a -c "BENCH.*event.: .done" {ROOT}/logs/bench-train-{i}.log 2>/dev/null); echo ${{c:-0}}; pgrep -u rebecca -f "[b]ench_stall.py" >/dev/null && echo alive || echo dead; grep -a ^BENCH {ROOT}/logs/bench-train-{i}.log 2>/dev/null | tail -n 1 | cut -c1-160',45)
    st=[r.stdout.split('\n') for r in rs]
    done=[s[0].strip()=='1' for s in st];alive=[len(s)>1 and s[1].strip()=='alive' for s in st]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited';break
    if not all(alive) and any(alive):
        note(event='some-hosts-dead',alive=alive);time.sleep(60)
        rs2=parallel(lambda i:f'pgrep -u rebecca -f "[b]ench_stall.py" >/dev/null && echo alive || echo dead',45)
        if not all(r.stdout.strip()=='alive' for r in rs2) and not all(done):outcome='partial-exit';break
    cur=st[1][2] if len(st[1])>2 else ''
    if cur!=last:last=cur;note(event='progress',rank0_host1=cur)
note(event='finished',outcome=outcome)
parallel('pkill -KILL -u rebecca -f "[b]ench_stall.py"; echo ok',45)
for i in range(8):
    scp_from(i,f'{ROOT}/logs/bench-train-{i}.log',D/f'bench-train-{i}.log',120)
    scp_from(i,f'{ROOT}/logs/sampler-{i}.log',D/f'sampler-{i}.log',120)
note(event='fetched')
