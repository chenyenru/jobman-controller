import json,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v5p64-20261009')
from control import *
time.sleep(30);deadline=time.time()+1500
while time.time()<deadline:
    r=ssh(1,'pgrep -u rebecca -f "[v]ision_check.py" >/dev/null && echo ALIVE || echo EXITED',30)
    if 'EXITED' in r.stdout:break
    time.sleep(20)
for i in range(8):
    r=ssh(i,f'grep -h VISION_CHECK2 {ROOT}/logs/vcheck-{i}.log',30)
    if not r.stdout.strip():
        print(i,'NO RESULT',ssh(i,f'grep -A8 Traceback {ROOT}/logs/vcheck-{i}.log | tail -n 4',30).stdout[-600:]);continue
    d=json.loads(r.stdout.split(' ',1)[1]);f=d['full_vs_padded'];w=d['windowed_vs_full'];wp=d['windowed_vs_padded']
    print(f"rank {d['rank']}: full-vs-padded rel {f['rel_tokens']:.3f} cos_min {f['cos_min']:.2f} ds {[round(x,3) for x in f['rel_deepstack']]} | windowed-vs-full rel {w['rel_tokens']:.3f} cos_min {w['cos_min']:.2f} ds {[round(x,3) for x in w['rel_deepstack']]} | windowed-vs-padded rel {wp['rel_tokens']:.3f}",flush=True)
