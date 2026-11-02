"""Deadline stop for v3 (user: TPU work ends 11:59pm PDT = 06:59 UTC 2026-10-12).

At 06:45 UTC: if a checkpoint save is in flight (latest optimizer step is a multiple of 40 without its
DURABLE_CHECKPOINT_STEP yet), wait for it until 06:57 UTC; then create PAUSE and SIGKILL training.
"""
import datetime as dt,json,re,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
UTC=dt.timezone.utc
STOP=dt.datetime(2026,10,12,6,45,tzinfo=UTC);HARD=dt.datetime(2026,10,12,6,57,tzinfo=UTC)
while dt.datetime.now(UTC)<STOP:time.sleep(60)
def state():
    r=ssh(1,'f='+str(ROOT)+'/logs/train-worker-1.log; n=$(grep -n TRAIN_ATTEMPT_START $f | tail -n 1 | cut -d: -f1); tail -n +${n:-1} $f | grep -a -o "optimizer_step=[0-9]* loss\\|DURABLE_CHECKPOINT_STEP=[0-9]*"',60)
    steps=[int(x) for x in re.findall(r'optimizer_step=(\d+) loss',r.stdout)];dur=[int(x) for x in re.findall(r'DURABLE_CHECKPOINT_STEP=(\d+)',r.stdout)]
    return (max(steps) if steps else 0),(max(dur) if dur else 0)
while dt.datetime.now(UTC)<HARD:
    step,durable=state()
    if not(step and step%40==0 and durable<step):break
    print(json.dumps(dict(event='waiting-for-save',step=step,durable=durable,at=time.strftime('%H:%M:%S',time.gmtime()))),flush=True);time.sleep(30)
step,durable=state()
st=json.loads((ROOT/'supervisor-status.json').read_text())
if st.get('phase')=='completed':print('already completed');sys.exit(0)
(ROOT/'PAUSE').write_text(f'deadline stop (user: work ends 11:59pm PDT = 06:59 UTC); optimizer step {step}, durable {durable}\n')
res=[r.stdout.strip() for r in parallel('pkill -KILL -u rebecca -f "geo3k-8b-v3-v5p64-20261011/[t]rain_(worker|entry)[.]py"; echo done',60)]
print(json.dumps(dict(event='deadline-stop',step=step,durable=durable,at=time.strftime('%H:%M:%S',time.gmtime()),hosts=res)),flush=True)
