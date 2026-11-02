"""Bounded SFT preparation through setup on an existing exclusive claim.

Delegates identity, payload and ownership validation to existing adapters.
Never allocates capacity, creates credentials, changes service persistence,
reseals changed source, or launches training. Ambiguous setup requires inspection.
"""
import argparse,fcntl,json,re,subprocess,sys,time
from pathlib import Path
from checkpoint_lifecycle import atomic
ROOT=Path(__file__).resolve().parent
PHASES=(('PREPARE','prepare_attempt.py',120),('STAGE','stage_payload.py',720),
        ('INSTALL','install_payload.py',240),('BOOTSTRAP_INPUTS','stage_bootstrap.py',3900),
        ('SETUP_DISPATCH','start_bootstrap.py',660))
def execute(root,run_id,runner=subprocess.run):
 if not re.fullmatch('[a-f0-9]{32}',run_id):raise ValueError('Existing claim ID required')
 directory=root/'controller-attempts';directory.mkdir(exist_ok=True)
 status=directory/f'{run_id}-preparation.json';log=directory/f'{run_id}-preparation.log'
 with (directory/f'{run_id}-preparation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  previous=json.loads(status.read_text()) if status.exists() else {}
  if previous.get('phase','').startswith('SETUP_DISPATCH') or (root/'staging'/f'{run_id}-setup-dispatch.json').exists():
   raise ValueError('Inspect existing setup; never redispatch an ambiguous attempt')
  for phase,script,bound in PHASES:
   record=dict(run_id=run_id,phase=phase,at=time.time(),timeout_seconds=bound,log_path=str(log))
   atomic(status,record)
   try:
    with log.open('ab',buffering=0) as out:
     out.write((json.dumps(record)+'\n').encode())
     result=runner([sys.executable,str(root/script),'--run-id',run_id],stdout=out,stderr=subprocess.STDOUT,timeout=bound,check=False)
    if result.returncode:raise RuntimeError('Adapter exited '+str(result.returncode))
   except Exception as error:
    record.update(phase='SETUP_DISPATCH_REQUIRES_INSPECTION' if phase=='SETUP_DISPATCH' else phase+'_FAILED',error=str(error),at=time.time())
    atomic(status,record);raise
  record.update(phase='SETUP_DISPATCH_ACCEPTED_NOT_TRAINING',at=time.time());atomic(status,record);return record
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);a=p.parse_args();print(json.dumps(execute(ROOT,a.run_id)))
