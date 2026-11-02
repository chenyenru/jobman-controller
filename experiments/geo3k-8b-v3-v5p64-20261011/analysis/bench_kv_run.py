"""Run bench_paged.py on all eight hosts (TPU must be idle) with a no-progress cutoff; save logs locally.

usage: bench_run.py <variants> <key_base> <log_subdir>
"""
import json,shlex,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
VARIANTS,KEY,SUB=sys.argv[1],int(sys.argv[2]),sys.argv[3]
LOG=ROOT/'analysis/kv-bench.log'
def note(**kw):
    line=json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw));print(line,flush=True)
    with LOG.open('a') as f:f.write(line+'\n')
idle();note(event='tpu-idle')
for i in range(8):
    for f in ['analysis/bench_kv.py','analysis/launch_bench_kv.sh']:scp_to(i,ROOT/f,ROOT/f).check_returncode()
info=cloud();server=info['networkEndpoints'][0]['ipAddress']
res=[r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/bench-kv-{i}.log; BENCH_KEY_BASE={KEY} nohup bash {ROOT}/analysis/launch_bench_kv.sh {i} {server} {shlex.quote(VARIANTS)} >/dev/null 2>&1 </dev/null & echo started',45)]
note(event='bench-launched',hosts=res,variants=VARIANTS,key_base=KEY)
deadline=time.time()+90*60;outcome='timeout';STALL_S=20*60;last=None;changed=time.time()
while time.time()<deadline:
    time.sleep(60)
    rows=parallel(lambda i:f'f={ROOT}/logs/bench-kv-{i}.log; grep -a -c \'"event": "done"\' $f; pgrep -u rebecca -f "[b]ench_kv.py" >/dev/null && echo alive || echo dead; grep -a -c \'^BENCH \' $f',45)
    lines=[r.stdout.split('\n') for r in rows]
    done=[x[0].strip()=='1' for x in lines];alive=[len(x)>1 and x[1].strip()=='alive' for x in lines];events=[x[2].strip() if len(x)>2 else '' for x in lines]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited-without-done';break
    if events!=last:last=events;changed=time.time();note(event='bench-progress',events_per_host=events)
    elif time.time()-changed>STALL_S:outcome='stalled';break
if outcome!='done':parallel('pkill -KILL -u rebecca -f "[b]ench_kv.py"; echo ok',45)
d=ROOT/'analysis/kv-bench'/SUB;d.mkdir(parents=True,exist_ok=True)
for i in range(8):scp_from(i,f'{ROOT}/logs/bench-kv-{i}.log',d/f'bench-paged-{i}.log',120)
for i in range(8):
    names=ssh(i,f'cd {ROOT}/analysis/kv-bench && ls greedy-*.json',60).stdout.split()
    for n in names:scp_from(i,f'{ROOT}/analysis/kv-bench/{n}',ROOT/'analysis/kv-bench'/n,120)
note(event='bench-finished',outcome=outcome,logs=str(d))
