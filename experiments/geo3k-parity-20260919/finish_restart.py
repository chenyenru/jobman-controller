from control import *
import time
from jobman.database import Database
from jobman.external import ExternalRuns
for attempt in range(20):
    r=ssh(0,f'tail -5 {ROOT}/restore-12.log',30)
    if r.returncode:raise RuntimeError(r.stderr)
    lines=[line for line in r.stdout.splitlines() if line.startswith('DURABLE_CHECKPOINT=')]
    if lines:
        receipt=json.loads(lines[-1].split('=',1)[1]);assert receipt['step']==12
        break
    if 'Traceback' in r.stdout or 'Error' in r.stdout:raise RuntimeError(r.stdout)
    progress=ssh(0,f'du -h {ROOT}/shared/checkpoints/restore-000012.tar 2>/dev/null || true',30)
    print('Checkpoint restore in progress: '+progress.stdout.strip(),flush=True)
    time.sleep(30)
else:raise RuntimeError('Restore deadline exceeded; inspect restore-12.log before retrying')
print('Archive SHA256 verified and update 12 extracted',flush=True)
# Checkpoint receipt is metadata, transferred only to its already verified regional placement.
checks=parallel(f'test -s {ROOT}/shared/checkpoints/12/_CHECKPOINT_METADATA && test -s {ROOT}/prepared.json',30)
assert all(r.returncode==0 for r in checks)
r=ssh(0,'python3 -c '+shlex.quote("from pathlib import Path;Path("+repr(str(ROOT/'shared/latest-durable.json'))+").write_text("+repr(json.dumps(receipt))+")"),30);r.check_returncode()
cloud();idle()
db=Database();store=ExternalRuns(db)
claim=store.claim(EXPERIMENT,'seed0-20batches',RESOURCE,expected_tpu_name=TPU)
p=ROOT/'claim.json';p.write_text(json.dumps(claim));p.chmod(0o600)
from launch import launch
launch()
s=json.loads((ROOT/'controller-state.json').read_text());s.update(phase='restoring',resume_step=12,optimizer_step=12,durable_checkpoint=receipt,restart_attempt=claim['run_id']);(ROOT/'controller-state.json').write_text(json.dumps(s,indent=2))
subprocess.run(['systemctl','--user','reset-failed','geo3k-parity-20260919-controller.service'],capture_output=True,text=True)
subprocess.run(['systemctl','--user','start','geo3k-parity-20260919-controller.service'],check=True,capture_output=True,text=True)
print('RESUME_LAUNCHED '+claim['run_id'],flush=True)
