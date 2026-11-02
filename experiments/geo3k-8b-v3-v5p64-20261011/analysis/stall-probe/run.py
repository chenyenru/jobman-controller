import sys,time,json;sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
D=ROOT/'analysis/stall-probe'
idle();print('idle',flush=True)
for i in range(8):
    ssh(i,f'mkdir -p {D}',30)
    for f in ['probe.py','launch.sh']:scp_to(i,D/f,f'{D}/{f}').check_returncode()
server=cloud()['networkEndpoints'][0]['ipAddress']
print([r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/stall-probe-{i}.log; nohup bash {D}/launch.sh {i} {server} >/dev/null 2>&1 </dev/null & echo started',45)],flush=True)
time.sleep(150)   # 2x60 s + startup; no polling during the probe so the monitor itself is not a disturbance
t0=time.time()
while time.time()-t0<300:
    rs=parallel(lambda i:f'grep -a -c "phase.: .done" {ROOT}/logs/stall-probe-{i}.log; pgrep -u rebecca -f "[p]robe.py" >/dev/null && echo alive || echo dead',45)
    st=[r.stdout.split() for r in rs]
    if all(s and s[0]=='1' for s in st) or not any(len(s)>1 and s[-1]=='alive' for s in st):break
    time.sleep(20)
for i in range(8):scp_from(i,f'{ROOT}/logs/stall-probe-{i}.log',D/f'stall-probe-{i}.log',60)
print('fetched',st,flush=True)
