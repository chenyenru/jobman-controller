"""Stop-and-report guard for v3 (user-approved rule, 2026-10-11).

Every 2 minutes: read held-out results from rank 0's log and the latest W&B policy/logp_mean.
Trigger (after step 0): extraction_failures > 60 on a held-out eval, or sampled-token logp_mean < -0.92
(about twice v2's starting -0.46; a proxy for an entropy blow-up). On trigger: create PAUSE (supervisor
stops relaunching), SIGKILL the training processes (checkpoints are kept), print the reason and exit.
Exits quietly when the supervisor reports completion.
"""
import json,os,subprocess,sys,time
# Held-out extraction-failure threshold. Default 60 (2026-10-11 rule). User 2026-10-13: v3 step-0 baseline is 137
# (truncated answers count as failures), so the run uses baseline + 60 = 197 (GUARD_EXTRACTION_MAX=197).
EXTRACTION_MAX=int(os.environ.get('GUARD_EXTRACTION_MAX','60'))
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
WB='/home/rebecca/.venvs/wandb-guard/bin/python'  # durable venv (wandb 0.21.0, 2026-10-13); the old scratchpad venv was gone
def evals():
    r=ssh(1,'f='+str(ROOT)+'/logs/train-worker-1.log; n=$(grep -n TRAIN_ATTEMPT_START $f | tail -n 1 | cut -d: -f1); tail -n +${n:-1} $f | grep -a -o -E "TRAIN_EVAL_(RESULT=|ALREADY_DONE ).*"',60)
    # TRAIN_EVAL_RESULT=<json>, or on resume TRAIN_EVAL_ALREADY_DONE <json> (same summary)
    return [json.loads(l[l.index('{'):]) for l in r.stdout.splitlines()] if r.returncode==0 else []
def logp():
    st=json.loads((ROOT/'supervisor-status.json').read_text());run=(st.get('observation') or {}).get('wandb')
    if not run:return None
    code=f"import wandb;r=wandb.Api(timeout=60).run('{run.split('wandb.ai/')[1].replace('/runs/','/')}');h=[x for x in r.scan_history(keys=['policy/logp_mean','_step'],page_size=1000)];print(h[-1]['_step'],h[-1]['policy/logp_mean']) if h else print('none')"
    out=subprocess.run([WB,'-c',code],capture_output=True,text=True,timeout=120).stdout.split()
    return (int(out[0]),float(out[1])) if len(out)==2 else None
def stop(reason):
    (ROOT/'PAUSE').write_text('guard_v3 stop: '+reason+'\n')
    res=[r.stdout.strip() for r in parallel('pkill -KILL -u rebecca -f "geo3k-8b-v3-v5p64-20261011/[t]rain_(worker|entry)[.]py"; echo done',60)]
    print(json.dumps(dict(event='guard-stop',reason=reason,at=time.strftime('%H:%M:%S',time.gmtime()),hosts=res)),flush=True);sys.exit(0)
while True:
    st=json.loads((ROOT/'supervisor-status.json').read_text())
    if st.get('phase')=='completed':print('completed');sys.exit(0)
    for e in evals():
        if e['optimizer_step']>0 and e['extraction_failures']>EXTRACTION_MAX:stop(f"held-out step {e['optimizer_step']}: {e['extraction_failures']} extraction failures ({e['correct']}/601 correct)")
    try:
        lp=logp()
        if lp and lp[1]<-0.92:stop(f'logp_mean {lp[1]:.3f} at step {lp[0]} (< -0.92)')
    except Exception as exc:print('logp check failed',repr(exc)[:200],flush=True)
    time.sleep(120)
