"""Run bench_cb_batch.py on all eight hosts (TPU must be idle; v3 stays paused); stage with sha256 check; fetch logs.
usage: run.py <batches> [N]"""
import json,hashlib,shlex,subprocess,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
ARGS=' '.join(shlex.quote(a) for a in sys.argv[1:]);D=ROOT/'analysis/cb-bench'
def note(**kw):print(json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw)),flush=True)
assert (ROOT/'PAUSE').exists(),'v3 must stay paused'
cloud();idle();note(event='tpu-idle')
files=['bench_cb_batch.py','launch.sh'];want={f:hashlib.sha256((D/f).read_bytes()).hexdigest() for f in files}
for i in range(8):
    ssh(i,f'mkdir -p {D}',30)
    for f in files:scp_to(i,D/f,D/f).check_returncode()
got=parallel(f'cd {D} && sha256sum '+' '.join(files),60)
for r in got:
    h={l.split()[1]:l.split()[0] for l in r.stdout.strip().split('\n')};assert h==want,(h,want)
note(event='staged',sha={f:v[:12] for f,v in want.items()})
server=cloud()['networkEndpoints'][0]['ipAddress']
note(event='launched',hosts=[r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/bench-cb-batch-{i}.log; nohup bash {D}/launch.sh {i} {server} {ARGS} >/dev/null 2>&1 </dev/null & echo started',45)])
deadline=time.time()+75*60;outcome='timeout';STALL_S=20*60;last=None;changed=time.time()
while time.time()<deadline:
    time.sleep(45)
    rows=parallel(lambda i:f'f={ROOT}/logs/bench-cb-batch-{i}.log; grep -a -c \'"event": "done"\' $f; pgrep -u rebecca -f "[b]ench_cb_batch.py" >/dev/null && echo alive || echo dead; grep -a -c \'^BENCH \' $f',45)
    lines=[r.stdout.split('\n') for r in rows]
    done=[x[0].strip()=='1' for x in lines];alive=[len(x)>1 and x[1].strip()=='alive' for x in lines];events=[x[2].strip() if len(x)>2 else '' for x in lines]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited-without-done';break
    if events!=last:last=events;changed=time.time();note(event='progress',events_per_host=events)
    elif time.time()-changed>STALL_S:outcome='stalled';break
parallel('pkill -KILL -u rebecca -f "[b]ench_cb_batch.py"; echo ok',45)
for i in range(8):scp_from(i,f'{ROOT}/logs/bench-cb-batch-{i}.log',D/f'bench-{i}.log',120)
note(event='finished',outcome=outcome)
