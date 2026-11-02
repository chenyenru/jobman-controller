"""Profile the v3 GRPO training update (no W&B, no checkpoints, no held-out eval, no Jobman).

Runs train_entry.py's setup unchanged, then before runner.main():
* parity_eval.evaluate -> no-op (skips the step-0 held-out eval);
* a logging handler timestamps runner/runtime events to logs/prof-train-events-<rank>.log;
* rank 0 traces the first 30 s of warm optimizer update 3 of rollout step 1 (python tracer off,
  host tracer level 2); every process exits when update 3 ends.
"""
import logging,os,re,sys,time
from pathlib import Path
ROOT=Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011');OUT=ROOT/'analysis/train-prof'
src=(ROOT/'train_entry.py').read_text()
tail="from qwen3vl.grpo.runner import main\nmain()\nprint('TRAINING_COMPLETE',flush=True)"
assert src.rstrip().endswith(tail),'unexpected train_entry tail'
code=src.rstrip()[:-len(tail)]
g={'__name__':'train_entry_profile','__file__':str(ROOT/'train_entry.py')}
exec(compile(code,str(ROOT/'train_entry.py'),'exec'),g)
import jax
from qwen3vl.grpo import parity_eval
parity_eval.evaluate=lambda *a,**k:None
WORKER=os.environ['JAX_PROCESS_ID']  # physical worker; JAX rank is read lazily (after runner initializes JAX)
ev=open(ROOT/f'logs/prof-train-events-{WORKER}.log','a',buffering=1)
state={'tracing':False,'rank':None}
TDIR=OUT/'xprof-update3'
WINDOW_S=30
import threading
def _stop():
    time.sleep(WINDOW_S)
    jax.profiler.stop_trace();state['tracing']=False;ev.write(f'{time.time():.3f} TRACE_STOP {TDIR}\n')
class H(logging.Handler):
    def emit(self,rec):
        msg=rec.getMessage()
        if not re.search(r'optimizer_step=|completed rollout|syncing rollout|draining|rollout chunk \d+/\d+ (start|done)|train_seq_buckets|loss=',msg):return
        ev.write(f'{time.time():.3f} {msg[:300]}\n')
        if state['rank'] is None:state['rank']=jax.process_index();ev.write(f'rank={state["rank"]}\n')
        if state['rank']==0 and '[step 1] optimizer_step=2 iteration' in msg:
            # Warm update 3: device + runtime host events only (no Python tracer), fixed window.
            o=jax.profiler.ProfileOptions();o.python_tracer_level=0;o.host_tracer_level=2
            jax.profiler.start_trace(str(TDIR),profiler_options=o);state['tracing']=True
            ev.write(f'{time.time():.3f} TRACE_START\n');threading.Thread(target=_stop,daemon=True).start()
        if '[step 1] optimizer_step=3 iteration' in msg:
            t=time.time()
            while state['tracing'] and time.time()-t<900:time.sleep(1)  # rank 0: let the trace finish writing
            ev.write(f'{time.time():.3f} PROFILE_DONE\n');ev.flush();os._exit(0)
h=H();h.setLevel(logging.INFO)
for name in ('qwen3vl.grpo.runner','qwen3vl.grpo.runtime'):logging.getLogger(name).addHandler(h)
ev.write(f'{time.time():.3f} PROFILE_ENTRY_START worker={WORKER}\n')
from qwen3vl.grpo.runner import main
main()
