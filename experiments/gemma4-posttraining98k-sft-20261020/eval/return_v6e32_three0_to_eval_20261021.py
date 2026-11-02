"""User 2026-10-21: the eval's v6e-32 fix (manifest v7) is ready; "Back to the eval" -- us-east5-b-v6e32-three-20261020:0, lent to the
base-sampling helper at 01:29 and preempted before 02:00, returns to the eval on the board and in the central reservation."""
import json,time,yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;RID='us-east5-b-v6e32-three-20261020:0'
EVAL='gemma4-26b-a4b-posttraining98k-sft-eval-20261020';UNIT='gemma4-pt98k-eval-supervisor.service'
H='gemma4-base-sampling-gsm8k-east5-helper-20261020'
NOTE="User 2026-10-21: 'Back to the eval' after the eval's v6e-32 fix (manifest v7); returned from the base-sampling helper."
stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/f'control-board.before-return-v6e32-three0-{stamp}.yaml').write_text(raw)
    holders=[e['id'] for e in data['experiments'] if RID in e.get('assigned_resource_ids',[])]
    assert holders in ([H],[EVAL]),holders
    for e in data['experiments']:
        if e['id']==H:e['assigned_resource_ids']=[r for r in e['assigned_resource_ids'] if r!=RID]
    ev=next(e for e in data['experiments'] if e['id']==EVAL)
    if RID not in ev['assigned_resource_ids']:ev['assigned_resource_ids'].append(RID)
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
C=Path('/home/rebecca/controller/central-recovery-20260920/config.json');raw=C.read_text();c=json.loads(raw)
(C.parent/f'config.before-{stamp}-return-v6e32-three0-to-eval.json').write_text(raw)
x=next(x for x in c['capacity_reservations'] if x.get('resource_id')==RID)
x.update(experiment_id=EVAL,unit=UNIT,note=NOTE+' Before: '+x.get('note',''))
t=C.with_suffix('.json.tmp');t.write_text(json.dumps(c,indent=1)+'\n');t.replace(C)
print('board + reservation:',RID,'->',EVAL)

# SUPERSEDED 2026-10-21: one-off record of what ran. Do not reuse. It edits the central config outside the board lock and does not
# check the reservation owner (Codex/Fable review). Use /home/rebecca/controller/capacity-handoff/capacity_handoff.py instead.
