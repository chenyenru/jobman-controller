"""One authorized handoff after the current fleet pass releases its lock."""
import fcntl
import json
from pathlib import Path
from jobman.database import Database
import sft_recovery
import rlvr_recovery

root=Path('/home/rebecca/.local/state/jobman')
with (root/'external-inference-controller.lock').open('a') as lock:
    print(json.dumps({'status':'WAITING_FOR_FLEET_LOCK'}),flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    print(json.dumps({'status':'DISPATCHING_OLMO_SFT_AND_RLVR'}),flush=True)
    db=Database(root)
    # Launch only these two authorized logical jobs. Their adapters retain all
    # current placement, ownership, locality and checkpoint validation guards.
    print(json.dumps({'rlvr':rlvr_recovery.tick(db,launch=True)}),flush=True)
    sft_recovery.SPECS={sft_recovery.OLMO_EXPERIMENT:sft_recovery.SPECS[sft_recovery.OLMO_EXPERIMENT]}
    print(json.dumps({'sft':sft_recovery.tick(db,launch=True)}),flush=True)
