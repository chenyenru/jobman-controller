"""Run bench_correctness2.py on all eight hosts once the TPU is idle (waits for the integ-timing unit); fetch logs."""
import json,shlex,subprocess,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
D=ROOT/'analysis/correctness2'
def note(**kw):print(json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw)),flush=True)
assert (ROOT/'PAUSE').exists(),'v3 must stay paused'
while subprocess.run(['systemctl','--user','is-active','--quiet','geo3k-v3-nonfinite-off-20261012.service']).returncode==0:time.sleep(30)
note(event='integ-unit-finished')
idle();note(event='tpu-idle')
import hashlib
SRC=[ROOT/'dev-opt3/source'/f for f in ('qwen3vl/model.py','qwen3vl/sampler.py','qwen3vl/vision.py','qwen3vl/grpo/runtime.py','qwen3vl/grpo/runner.py','qwen3vl/grpo/training.py','qwen3vl/grpo/tracking.py','qwen3vl/rollout/qwen3vl_vanilla_rollout.py')]
for i in range(8):
    ssh(i,f'mkdir -p {D}',30)
    for f in ['bench_correctness2.py','launch.sh']:scp_to(i,D/f,D/f).check_returncode()
    for p in SRC:scp_to(i,p,p).check_returncode()
for p in SRC:
    want=hashlib.sha256(p.read_bytes()).hexdigest();got=[r.stdout.split()[0] for r in parallel(f'sha256sum {p}',30)]
    assert all(g==want for g in got),(p,got)
note(event='staged',files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in SRC})
server=cloud()['networkEndpoints'][0]['ipAddress']
note(event='launched',hosts=[r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/bench-correctness2-{i}.log; nohup bash {D}/launch.sh {i} {server} >/dev/null 2>&1 </dev/null & echo started',45)])
deadline=time.time()+75*60;outcome='timeout';STALL_S=15*60;last=None;changed=time.time()
while time.time()<deadline:
    time.sleep(45)
    rows=parallel(lambda i:f'f={ROOT}/logs/bench-correctness2-{i}.log; grep -a -c \'"event": "done"\' $f; pgrep -u rebecca -f "[b]ench_correctness2.py" >/dev/null && echo alive || echo dead; grep -a -c \'^BENCH \' $f',45)
    lines=[r.stdout.split('\n') for r in rows]
    done=[x[0].strip()=='1' for x in lines];alive=[len(x)>1 and x[1].strip()=='alive' for x in lines];events=[x[2].strip() if len(x)>2 else '' for x in lines]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited-without-done';break
    if events!=last:last=events;changed=time.time();note(event='progress',events_per_host=events)
    elif time.time()-changed>STALL_S:outcome='stalled';break
parallel('pkill -KILL -u rebecca -f "[b]ench_correctness2.py"; echo ok',45)
for i in range(8):
    scp_from(i,f'{ROOT}/logs/bench-correctness2-{i}.log',D/f'bench-{i}.log',120)
    scp_from(i,f'{D}/rows-rank*.json',D,120);scp_from(i,f'{D}/image-rank*.png',D,120)  # JAX rank != worker index
note(event='finished',outcome=outcome)
