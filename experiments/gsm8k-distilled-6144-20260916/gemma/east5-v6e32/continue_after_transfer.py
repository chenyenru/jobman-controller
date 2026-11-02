"""One bounded, single-claim transfer-to-recovery-smoke continuation; no production bypass."""
import json,sys,time,subprocess,fcntl,hashlib
from pathlib import Path
C=Path(__file__).resolve().parent;T=Path('/home/rebecca/gemma4-step2-hf-transfer-20260918')
lock=(C/'continuation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
claim=json.loads((C/'claim.json').read_text());end=time.monotonic()+12600

def state(phase,**kw):
 p=C/'continuation-status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(at=time.time(),phase=phase,run_id=claim['run_id'],node_id=claim['node_id'],production_launch=False,**kw),indent=2)+'\n');tmp.replace(p)

def run(script,bound):
 subprocess.run(['/home/rebecca/.venvs/jobman-v4/bin/python',str(C/script)],check=True,timeout=bound)

try:
 state('WAITING_FOR_VERIFIED_FULL_STATE_IMPORT')
 while time.monotonic()<end:
  p=T/'east-status.json';x=json.loads(p.read_text()) if p.exists() else {}
  if x.get('phase')=='FAILED':raise RuntimeError('East import failed; inspect transfer evidence')
  if x.get('phase')=='COMPLETE':break
  p=T/'central-status.json';x=json.loads(p.read_text()) if p.exists() else {}
  if x.get('phase')=='FAILED':raise RuntimeError('Source upload failed; inspect transfer evidence')
  time.sleep(30)
 else:raise TimeoutError('Full-state import verification deadline expired')
 from hf_restore import verify_import,checkpoint_dir
 receipt=T/'east-import-receipt.json';lineage=json.loads((C/'recovery-lineage.json').read_text())
 # Validate actual durable import before staging this unchanged receipt.
 src=json.loads((C.parent/'central-v6e16/step2-recovery-receipt.json').read_text())
 verify_import(receipt,checkpoint_dir(receipt),lineage['source_recipe_sha256'],src['data_hash'])
 out=C/'step2-recovery-receipt.json'
 if out.exists():assert out.read_bytes()==receipt.read_bytes()
 else:out.write_bytes(receipt.read_bytes())
 run('test_transfer_recovery.py',60)
 run('inspect_runtime.py',240)
 runtime=json.loads((C/'replacement-runtime-current.json').read_text())
 assert len(runtime['workers'])==8 and all(w.get('status',{}).get('phase')=='RUNTIME_INSTALLED_NOT_TPU_VALIDATED' and w['status'].get('run_id')==claim['run_id'] and w['status'].get('exit_code')==0 for w in runtime['workers'])
 state('STAGING_VERIFIED_RECOVERY_PAYLOAD');run('stage_recovery_training.py',1800)
 state('EXACT_TOPOLOGY_PREFLIGHT_AND_FENCED_SMOKE');run('recover_step2_split.py',1000)
 state('SMOKE_DISPATCHED_PRODUCTION_GATES_PENDING',next_command=str(C/'inspect_recovery.py')+' --job gemma4-cot6144-east5-v6e32-restore2-smoke-r2')
except Exception as e:
 state('BLOCKED',error=type(e).__name__+': '+str(e));raise
