"""Validate and dispatch one already staged, exclusively claimed initial or step-one SFT smoke.

No allocation, setup, trust changes, retries, or production launch. Each child
retains its exact identity, freshness, ownership, and single-use launch gates.
"""
import argparse,fcntl,json,re,subprocess,sys,time
from pathlib import Path
from checkpoint_lifecycle import atomic
ROOT=Path(__file__).resolve().parent
PHASES=(('CONFIG_PREFLIGHT','preflight_worker.py',660),
        ('COLLECT_PREREQUISITES','collect_prerequisites.py',360),
        ('DISPATCH','dispatch_smoke.py',150))

def execute(root,run_id,runner=subprocess.run,*,restore_step=0):
    if type(restore_step) is not int or restore_step not in (0,1):raise ValueError("Unsupported SFT smoke phase")
    if not re.fullmatch('[a-f0-9]{32}',run_id):raise ValueError('Invalid existing claim ID')
    directory=root/'controller-attempts'
    attempt=json.loads((directory/f'{run_id}-restore{restore_step}.json').read_text())
    if attempt.get('run_id')!=run_id or attempt.get('restore_step')!=restore_step:raise ValueError('Exact smoke attempt required')
    suffix='' if restore_step==0 else '-restore1'
    status=directory/f'{run_id}-validation-dispatch{suffix}.json'
    log=directory/f'{run_id}-validation-dispatch{suffix}.log'
    with (directory/f'{run_id}-validation-dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=json.loads(status.read_text()) if status.exists() else {}
        if previous.get('phase','').startswith('DISPATCH') or (directory/f'{run_id}-dispatch{restore_step}.json').exists():
            raise ValueError('Prior dispatch requires inspection; pipeline cannot retry it')
        phases=((('RESTORE_HANDOFF','stage_restore_smoke.py',150),)+PHASES) if restore_step else PHASES
        for phase,script,bound in phases:
            record=dict(run_id=run_id,restore_step=restore_step,phase=phase,at=time.time(),exit_code=None,timeout_seconds=bound,log_path=str(log))
            atomic(status,record)
            with log.open('ab',buffering=0) as stream:
                stream.write((json.dumps(record)+'\n').encode())
                try:
                    command=[sys.executable,str(root/script),'--run-id',run_id]
                    if restore_step and phase!='RESTORE_HANDOFF':command+=['--restore-step',str(restore_step)]
                    result=runner(command,stdout=stream,stderr=subprocess.STDOUT,timeout=bound,check=False)
                except subprocess.TimeoutExpired:
                    record.update(phase='DISPATCH_AMBIGUOUS' if phase=='DISPATCH' else 'EXPIRED_BOUNDED_'+phase,at=time.time())
                    atomic(status,record);raise
                except Exception:
                    record.update(phase='DISPATCH_AMBIGUOUS' if phase=='DISPATCH' else phase+'_SETUP_FAILED',at=time.time())
                    atomic(status,record);raise
            if result.returncode:
                record.update(phase='DISPATCH_REQUIRES_INSPECTION' if phase=='DISPATCH' else phase+'_FAILED',exit_code=result.returncode,at=time.time())
                atomic(status,record);raise RuntimeError('Phase failed; inspect '+str(log))
        record.update(phase='DISPATCH_ACCEPTED_NOT_OPTIMIZER_PROGRESS',exit_code=0,at=time.time())
        atomic(status,record)
        return record

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);p.add_argument('--restore-step',type=int,choices=(0,1),default=0);args=p.parse_args()
    print(json.dumps(execute(ROOT,args.run_id,restore_step=args.restore_step)))
if __name__=='__main__':main()
