"""Bucket-only durable saves; worker-local snapshots are ephemeral handoffs."""
from pathlib import Path
import json, shutil
LOCAL_ROOT=Path(__file__).resolve().parent/"ram-handoff"
# 2026-09-25: 10 -> 5. Log analysis over Sep 19-25 showed 161 of 210 optimizer-step executions
# were re-doing work lost between 10-step bucket saves (steps 35-43 ran ~12x each; 69->60 lost 9
# steps). A bucket commit takes ~15s, so halving the interval costs <1% throughput.
BUCKET_INTERVAL = 5
TOTAL_STEPS = 1000

def bucket_due(step):
 return step > 0 and (step % BUCKET_INTERVAL == 0 or step == TOTAL_STEPS)

def next_bucket_step(step):
 return min((step // BUCKET_INTERVAL + 1) * BUCKET_INTERVAL, TOTAL_STEPS) if step < TOTAL_STEPS else None

def local_path(root,run_id,step):
 assert run_id.isalnum() and step > 0
 return Path(root)/'local-checkpoints'/run_id/f'step-{step:05d}'

def local_usable(root,run_id,record):
 try:
  p=local_path(root,run_id,int(record['step']))
  return (record['run_id']==run_id and record['weights']==str(p/'weights') and record['training']==str(p/'training') and p.resolve()==p and all((p/part/'_METADATA').is_file() for part in ['weights','training']) and (p/'COMMITTED.json').is_file())
 except (KeyError,ValueError,AssertionError):return False

def remove_local(root,run_id,path):
 p=Path(path);base=Path(root)/'local-checkpoints'/run_id
 if p.parent!=base or p.resolve()!=p or not p.name.startswith('step-') or not p.name[5:].isdigit():
  raise ValueError('Refusing to remove outside this placement checkpoint directory')
 if p.exists():shutil.rmtree(p)

# Bucket retention (2026-09-29): every durable commit is 47 GB and nothing pruned them, so a
# training day added ~1.5 TB (~$1/day, compounding) against a hard <$5/day budget. Keep the newest
# KEEP_LAST commits plus every KEEP_EVERY-th step; prune the rest of THIS run's prefix only.
KEEP_LAST = 2
KEEP_EVERY = 50

def prunable_steps(committed_steps, keep_last=KEEP_LAST, keep_every=KEEP_EVERY):
 """Committed steps of one run that may be deleted: not among the newest keep_last, not a
 keep_every multiple, never the final step. Input order does not matter."""
 steps=sorted(set(int(s) for s in committed_steps))
 newest=set(steps[-keep_last:]) if keep_last>0 else set()
 return [s for s in steps if s not in newest and s%keep_every!=0 and s!=TOTAL_STEPS]

def prune_bucket(bucket, run_prefix, log=print):
 """Delete prunable committed step directories under gs://<bucket>/<run_prefix>/step-XXXXX/.
 Only directories with a COMMITTED.json count as committed; returns the steps removed."""
 run_prefix=run_prefix.rstrip('/')
 it=bucket.list_blobs(prefix=run_prefix+'/step-',delimiter='/')
 list(it)  # populate prefixes
 steps={}
 for pfx in it.prefixes:
  name=pfx.rstrip('/').rsplit('/',1)[-1]
  if name.startswith('step-') and name[5:].isdigit():steps[int(name[5:])]=pfx
 committed=[s for s,pfx in steps.items() if bucket.blob(pfx+'COMMITTED.json').exists(timeout=30)]
 removed=[]
 for s in prunable_steps(committed):
  blobs=list(bucket.list_blobs(prefix=steps[s]))
  for chunk in range(0,len(blobs),100):
   with bucket.client.batch():
    for blob in blobs[chunk:chunk+100]:blob.delete()
  removed.append(s);log(f'BUCKET_RETENTION removed step {s} ({len(blobs)} objects) under {run_prefix}')
 return removed
