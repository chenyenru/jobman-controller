import sys,time,json;sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
D=ROOT/'analysis/train-bench'
t0=time.time()
while time.time()-t0<60*60:
    rs=parallel(lambda i:f'c=$(grep -a -c "BENCH.*event.: .done" {ROOT}/logs/bench-train-{i}.log 2>/dev/null); echo ${{c:-0}}; pgrep -u rebecca -f "[b]ench_stall.py" >/dev/null && echo alive || echo dead',45)
    st=[r.stdout.split() for r in rs]
    if all(s and s[0]=='1' for s in st) or not any(len(s)>1 and s[1]=='alive' for s in st):break
    time.sleep(30)
time.sleep(5)
for i in range(8):scp_from(i,f'{ROOT}/logs/bench-train-{i}.log',D/f'bench-train-{i}.log',120)
print('fetched',[s for s in st])
