"""Stop attempt 2 right after a durable checkpoint + its held-out eval, then run the paged-decode benchmark.

1. Wait until rank 0 (worker 1) of the current attempt logs DURABLE_CHECKPOINT_STEP=<step>.
2. Create PAUSE (the supervisor stops relaunching), SIGKILL the training wrapper/entry on all hosts
   (the checkpoint is committed; saves happen only every 80 steps), wait until every host's TPU is idle.
3. Launch bench_paged.py on all eight hosts and wait for completion (or failure/timeout).
4. Keep PAUSE: the baseline stays stopped (user decision, matched-step comparison).

usage: pause_bench_resume.py <checkpoint_step> <variants>
"""
import json,shlex,sys,time
sys.path.insert(0,'/home/rebecca/geo3k-8b-v5p64-20261009')
from control import *
STEP=int(sys.argv[1]);VARIANTS=sys.argv[2]
LOG=ROOT/'pause-bench.log'
def note(**kw):
    line=json.dumps(dict(at=time.strftime('%H:%M:%S',time.gmtime()),**kw));print(line,flush=True)
    with LOG.open('a') as f:f.write(line+'\n')

# 1. wait for the durable checkpoint
deadline=time.time()+4*3600
while True:
    st=json.loads((ROOT/'supervisor-status.json').read_text())
    if st.get('phase')!='training' or st.get('controller_error'):note(event='abort',reason='supervisor not training',status=st.get('phase'));sys.exit(1)
    # The held-out eval runs after the save; wait for both so the stop point has its eval.
    r=ssh(1,f'f={ROOT}/logs/train-worker-1.log; n=$(grep -n TRAIN_ATTEMPT_START $f | tail -n 1 | cut -d: -f1); tail -n +${{n:-1}} $f > /tmp/pbr-attempt.log; grep -a -c "DURABLE_CHECKPOINT_STEP={STEP}\\b" /tmp/pbr-attempt.log; grep -a "TRAIN_EVAL_RESULT=" /tmp/pbr-attempt.log | grep -a -c \'"optimizer_step": {STEP},\'',60)
    counts=r.stdout.split()
    if r.returncode in (0,1) and len(counts)==2 and counts[0]!='0' and counts[1]!='0':note(event='durable-and-evaluated',step=STEP);break
    if time.time()>deadline:note(event='abort',reason='timeout waiting for checkpoint');sys.exit(1)
    time.sleep(30)

# 2. pause and stop training
(ROOT/'PAUSE').write_text(f'paused for paged-decode benchmark after durable step {STEP}\n')
note(event='pause-file-created')
kill='pkill -KILL -u rebecca -f "geo3k-8b-v5p64-20261009/[t]rain_(worker|entry)[.]py"; sleep 2; pgrep -u rebecca -f "geo3k-8b-v5p64-20261009/[t]rain_(worker|entry)[.]py" >/dev/null && echo ALIVE || echo gone'
for attempt in range(10):
    res=[r.stdout.strip() for r in parallel(kill,60)]
    if all(x=='gone' for x in res):break
    time.sleep(10)
note(event='training-killed',hosts=res)
for attempt in range(30):
    try:idle();break
    except Exception as exc:last=str(exc)[:200];time.sleep(10)
else:note(event='abort',reason='TPU not idle after kill',detail=last);sys.exit(1)
note(event='tpu-idle')

# 3. benchmark
info=cloud();server=info['networkEndpoints'][0]['ipAddress']
res=[r.stdout.strip() for r in parallel(lambda i:f'rm -f {ROOT}/logs/bench-paged-{i}.log; nohup bash {ROOT}/launch_bench.sh {i} {server} {shlex.quote(VARIANTS)} >/dev/null 2>&1 </dev/null & echo started',45)]
note(event='bench-launched',hosts=res,variants=VARIANTS)
deadline=time.time()+100*60;outcome='timeout'
# A variant that hangs (e.g. a kernel mode) must not hold the TPU: stop after STALL_S without a new event.
STALL_S=20*60;last_events=None;last_change=time.time()
while time.time()<deadline:
    time.sleep(60)
    rows=parallel(lambda i:f'f={ROOT}/logs/bench-paged-{i}.log; grep -a -c \'"event": "done"\' $f; pgrep -u rebecca -f "[b]ench_paged.py" >/dev/null && echo alive || echo dead; grep -a -c \'^BENCH \' $f',45)
    lines=[r.stdout.split('\n') for r in rows]
    done=[x[0].strip()=='1' for x in lines];alive=[len(x)>1 and x[1].strip()=='alive' for x in lines]
    events=[x[2].strip() if len(x)>2 else '' for x in lines]
    if all(done):outcome='done';break
    if not any(alive):outcome='exited-without-done';break
    if events!=last_events:last_events=events;last_change=time.time();note(event='bench-progress',events_per_host=events)
    elif time.time()-last_change>STALL_S:outcome='stalled';break
if outcome!='done':
    parallel('pkill -KILL -u rebecca -f "[b]ench_paged.py"; echo ok',45)
note(event='bench-finished',outcome=outcome)
for attempt in range(30):
    try:idle();break
    except Exception:time.sleep(10)

# 4. keep the baseline stopped (user decision 2026-10-10: compare against dynamic sampling at matched steps).
(ROOT/'PAUSE').write_text(f'baseline stopped at durable step {STEP} by user decision (2026-10-10); compared against the dynamic-sampling run at matched steps. Do not resume.\n')
note(event='baseline-stopped',step=STEP)
