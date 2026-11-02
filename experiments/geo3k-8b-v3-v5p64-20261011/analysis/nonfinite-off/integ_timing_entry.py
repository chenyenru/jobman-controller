"""Micro-step timing run of the v3 GRPO trainer with dev-opt2 + QWEN3VL_GC=update (no W&B, no checkpoints, no held-out eval, no Jobman).

Runs train_entry.py's setup unchanged, then before runner.main():
* parity_eval.evaluate -> no-op (skips the step-0 held-out eval);
* a logging handler timestamps runner/runtime events to logs/nonfinite-events-<worker>.log;
* a gc callback logs every gen-2 collection and any collection >= 20 ms (start time, duration, frozen count);
* host RSS is logged at every optimizer step;
* every process exits when rollout step 3 starts (2 cold + 6 warm updates, one frozen-heap rollout).
"""
import gc,logging,os,re,sys,time
from pathlib import Path
ROOT=Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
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
ev=open(ROOT/f'logs/nonfinite-events-{WORKER}.log','a',buffering=1)
state={'rank':None,'gc_t':0.0}
def rss_gib():
    for line in open('/proc/self/status'):
        if line.startswith('VmRSS:'):return round(int(line.split()[1])/2**20,2)
def _gc_cb(phase,info):
    if phase=='start':state['gc_t']=time.time();return
    dt=time.time()-state['gc_t']
    if info['generation']==2 or dt>=0.02:
        ev.write(f"{state['gc_t']:.3f} GC gen={info['generation']} sec={dt:.4f} collected={info['collected']} frozen={gc.get_freeze_count()}\n")
gc.callbacks.append(_gc_cb)
class H(logging.Handler):
    def emit(self,rec):
        msg=rec.getMessage()
        if not re.search(r'optimizer_step=|completed rollout|syncing rollout|draining|rollout chunk \d+/\d+ (start|done)|train_seq_buckets|loss=|\] gc:|hbm before|update_check',msg):return
        ev.write(f'{time.time():.3f} {msg[:300]}\n')
        if 'optimizer_step=' in msg:ev.write(f'{time.time():.3f} RSS_GIB {rss_gib()} gc_enabled={gc.isenabled()} frozen={gc.get_freeze_count()} counts={gc.get_count()}\n')
        if state['rank'] is None:state['rank']=jax.process_index();ev.write(f'rank={state["rank"]}\n')
        if '[step 3] rollout chunk 1/' in msg and msg.split(' proc=')[0].endswith('start'):
            ev.write(f'{time.time():.3f} PROFILE_DONE\n');ev.flush();time.sleep(3);os._exit(0)
h=H();h.setLevel(logging.INFO)
for name in ('qwen3vl.grpo.runner','qwen3vl.grpo.runtime'):logging.getLogger(name).addHandler(h)
ev.write(f'{time.time():.3f} PROFILE_ENTRY_START worker={WORKER} rss_gib={rss_gib()}\n')
from qwen3vl.grpo.runner import main
main()
