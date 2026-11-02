"""User-requested Europe v6e8 memory fitting; actual backward/update execution."""
import sys,os,json,fcntl,time
from pathlib import Path
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912')
import launch_europe_v6e8_guarded as x
x.RESOURCE='europe-west4-v6e8-extra-20260914:0';x.QUEUE=x.RESOURCE.rsplit(':',1)[0]
x.TPU=x.Database().resource_observation_identity(x.RESOURCE)['tpu_name']
x.EXPERIMENT='gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1'
x.JOB='gemma4-grpo-v6e8-west4-fit-20260918-r3'
x.OUTPUT='gs://rebecca_europe_west4/afterpretraining/grpo-gsm8k/'+x.JOB
x.RECEIPT=x.ROOT/(x.JOB+'-launch.json');x.STATUS=x.ROOT/(x.JOB+'-controller.json')
x.NAMES=(*x.NAMES,'gemma-staged-protocol.json','gemma_serial_residency.py')
os.environ['GEMMA_STAGED_SMOKE']='1'
os.environ['JAX_EXPLAIN_CACHE_MISSES']='1'
import fast_stage
fast_stage.install(x)
def main():
 db=x.Database();store=x.ExternalRuns(db)
 with (db.root/(x.JOB+'.controller.lock')).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if x.RECEIPT.exists():
   receipt=json.loads(x.RECEIPT.read_text())
   if receipt['phase'] in ('DISPATCHING','DISPATCHED'):raise RuntimeError('Inspect existing execution; do not duplicate')
  else:
   # Update supported compatibility before recording the exact requested placement.
   from jobman.board import BoardRegistry,default_registry_path
   import yaml
   with x.request_lock(db.root):
    p=default_registry_path(db);d=yaml.safe_load(p.read_text());e=next(e for e in d['experiments'] if e['id']==x.EXPERIMENT)
    e['compatible_accelerators']=sorted(set(e.get('compatible_accelerators',[]))|{'v6e-8'})
    BoardRegistry.model_validate(d);x.atomic_text(p,yaml.safe_dump(d,sort_keys=False))
   x.status('CHECKING_READY_AND_IDLE');proof=x.verify();receipt=x.claim(db,store,proof)
  x.status('STAGING',run_id=receipt['run_id'])
  if receipt['phase']!='STAGED':x.stage(store,receipt)
  x.dispatch(store,receipt)
if __name__=='__main__':main()
