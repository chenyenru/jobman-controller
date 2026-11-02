"""Single-use local SFT dispatch, after controller ownership/prerequisite checks.

This entry never acquires a cloud claim, repairs access, stages credentials or
proves device idleness. The controller must stage fresh claim-bound evidence.
An ambiguous dispatch marker requires inspection; it is never automatically reset.
"""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from check_prerequisites import validate
from regional_checkpoint import local_tree

ROOT=Path(__file__).resolve().parent
EXPERIMENT='gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916'


def validate_binding(attempt, evidence, env):
    identity=attempt['identity']
    if (attempt.get('experiment_id')!=EXPERIMENT or not re.fullmatch(r'[a-f0-9]{32}',attempt.get('run_id',''))
            or identity.get('zone')!='us-east5-b' or identity.get('project')!='vision-mix'
            or identity.get('accelerator')!='v6e-8' or not attempt.get('cloud_node_id')
            or not attempt.get('cloud_create_time')):
        raise ValueError('Invalid exact SFT attempt')
    for key in ('run_id','resource_id','cloud_node_id','cloud_create_time'):
        if not attempt.get(key) or evidence.get(key)!=attempt[key]:
            raise ValueError('Launch evidence is not bound to this physical claim: '+key)
    if evidence.get('identity')!=identity:
        raise ValueError('Launch identity changed')
    if identity.get('tpu_name')!=env.get('TPU_NAME') or env.get('EXPECTED_TPU')!=env.get('TPU_NAME'):
        raise ValueError('Worker TPU identity mismatch')
    if env.get('TPU_ZONE')!='us-east5-b' or env.get('TPU_WORKER_COUNT')!='1':
        raise ValueError('Worker topology mismatch')
    step=env.get('COT_EXPECTED_RESTORE_STEP','0')
    if step not in ('0','1') or attempt.get('restore_step')!=int(step):
        raise ValueError('Attempt restore phase changed')
    return int(step)


def reserve_marker(path, record):
    # O_EXCL permanently distinguishes an attempted dispatch from a fresh one.
    descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(descriptor,'w') as stream:
        json.dump(record,stream);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    parent=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(parent)
    finally:os.close(parent)


def main():
    local_tree(ROOT)
    with (ROOT/'worker-launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempt=json.loads((ROOT/'saved-attempt.json').read_text())
        evidence=json.loads((ROOT/'launch-prerequisites.json').read_text())
        step=validate_binding(attempt,evidence,os.environ)
        validate(ROOT,evidence,os.environ['EXPECTED_TPU'],time.time())
        run=attempt['run_id']
        marker=ROOT/f'dispatched-{run}-restore{step}.json'
        reserve_marker(marker,dict(run_id=run,restore_step=step,attempt=attempt,
                                  dispatch_recorded_at=time.time(),state='DISPATCH_MAY_START'))
        name='gemma4-cot6144-smoke-20260916' if step==0 else 'gemma4-cot6144-restore1-20260917'
        command=[sys.executable,str(ROOT/'tracked_entry.py'),'--run-id',run,'--job-id',EXPERIMENT,
                 '--worker','0','--total-steps','233','--wandb-project','gemma4-gsm8k-distilled-sft',
                 '--wandb-run-name',name,'--log',str(ROOT/'worker-0.log'),
                 '--status',str(ROOT/'worker-0.status.json'),'--','bash',str(ROOT/'smoke_v6e8.sh')]
        # Hold the worker lock across the wrapper lifetime. No automatic retry.
        result=subprocess.run(command,check=False)
        return result.returncode


if __name__=='__main__':
    raise SystemExit(main())
