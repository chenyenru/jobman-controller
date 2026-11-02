"""Run bench_decode_batch.py on all eight hosts once the TPU is idle (waits for the GC timing unit); fetch logs.

usage: run.py <batches, e.g. 128,64,32,16,8>
"""
import json,shlex,subprocess,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
VARIANTS=sys.argv[1];D=ROOT/'analysis/decode-batch'
def note(**kw):print(json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw)),flush=True)
assert (ROOT/'PAUSE').exists(),'v3 must stay paused'
while subprocess.run(['systemctl','--user','is-active','--quiet','geo3k-v3-gc-timing-20261012.service']).returncode==0:time.sleep(30)
note(event='gc-timing-unit-finished')
idle();note(event='tpu-idle')
# Stage dev-opt3/source on every worker (tarball, then a whole-tree sha256 manifest must match the controller's).
SRC=ROOT/'dev-opt3/source';TGZ=D/'dev-opt3-source.tgz'
subprocess.run(['tar','--exclude=__pycache__','--exclude=*.egg-info','--exclude=.git','-czf',str(TGZ),'-C',str(ROOT/'dev-opt3'),'source'],check=True)
MAN="find . -type f -not -path '*/__pycache__/*' -not -path '*.egg-info*' -print0 | sort -z | xargs -0 sha256sum | sha256sum"
want=subprocess.run(f'cd {SRC} && {MAN}',shell=True,capture_output=True,text=True,check=True).stdout.split()[0]
for i in range(8):
    ssh(i,f'mkdir -p {D}',30)
    for f in ['bench_decode_batch.py','launch.sh']:scp_to(i,D/f,D/f).check_returncode()
    scp_to(i,TGZ,TGZ).check_returncode()
got=[r.stdout.split()[0] if r.stdout.strip() else r.stderr for r in parallel(f'rm -rf {SRC} && mkdir -p {ROOT}/dev-opt3 && tar xzf {TGZ} -C {ROOT}/dev-opt3 && cd {SRC} && {MAN}',120)]
assert all(g==want for g in got),(want,got)
note(event='staged',tree_sha=want[:12])
server=cloud()['networkEndpoints'][0]['ipAddress']
note(event='launched',hosts=[r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/bench-decode-batch-{i}.log; nohup bash {D}/launch.sh {i} {server} {shlex.quote(VARIANTS)} >/dev/null 2>&1 </dev/null & echo started',45)],variants=VARIANTS)
deadline=time.time()+75*60;outcome='timeout';STALL_S=15*60;last=None;changed=time.time()
while time.time()<deadline:
    time.sleep(45)
    rows=parallel(lambda i:f'f={ROOT}/logs/bench-decode-batch-{i}.log; grep -a -c \'"event": "done"\' $f; pgrep -u rebecca -f "[b]ench_decode_batch.py" >/dev/null && echo alive || echo dead; grep -a -c \'^BENCH \' $f',45)
    lines=[r.stdout.split('\n') for r in rows]
    done=[x[0].strip()=='1' for x in lines];alive=[len(x)>1 and x[1].strip()=='alive' for x in lines];events=[x[2].strip() if len(x)>2 else '' for x in lines]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited-without-done';break
    if events!=last:last=events;changed=time.time();note(event='progress',events_per_host=events)
    elif time.time()-changed>STALL_S:outcome='stalled';break
parallel('pkill -KILL -u rebecca -f "[b]ench_decode_batch.py"; echo ok',45)
for i in range(8):scp_from(i,f'{ROOT}/logs/bench-decode-batch-{i}.log',D/f'bench-{i}.log',120)
note(event='finished',outcome=outcome)
