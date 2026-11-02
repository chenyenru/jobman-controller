import sys,time,json
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
idle();print('tpu idle',flush=True)
for i in range(8):
    ssh(i,f'mkdir -p {ROOT}/analysis/gelu-bench',30)
    for f in ['bench_gelu.py','launch.sh']:scp_to(i,ROOT/'analysis/gelu-bench'/f,f'{ROOT}/analysis/gelu-bench/{f}').check_returncode()
print([r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/bench-gelu-{i}.log; nohup bash {ROOT}/analysis/gelu-bench/launch.sh {i} >/dev/null 2>&1 </dev/null & echo started',45)],flush=True)
t0=time.time()
while time.time()-t0<20*60:
    time.sleep(20)
    rs=parallel(lambda i:f'grep -a -c GELU_BENCH_DONE {ROOT}/logs/bench-gelu-{i}.log; pgrep -u rebecca -f "[b]ench_gelu.py" >/dev/null && echo alive || echo dead',45)
    st=[r.stdout.split() for r in rs]
    if all(s and s[0]=='1' for s in st):break
    if not any(len(s)>1 and s[1]=='alive' for s in st):print('exited early',st);break
else:
    parallel('pkill -KILL -u rebecca -f "[b]ench_gelu.py"; echo ok',45);print('timeout')
for i in range(8):scp_from(i,f'{ROOT}/logs/bench-gelu-{i}.log',ROOT/f'analysis/gelu-bench/bench-gelu-{i}.log',60)
print('fetched',flush=True)
