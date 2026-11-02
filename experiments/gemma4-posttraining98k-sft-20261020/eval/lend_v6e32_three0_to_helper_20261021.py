"""User 2026-10-21: "both, give it to the helper for now" -- the idle us-east5-b v6e-32 us-east5-b-v6e32-three-20261020:0 (the eval's
v6e-32 layout was disabled after RESOURCE_EXHAUSTED at engine init, 01:18 UTC) is lent to the base-sampling helper until the eval's
v6e-32 layout is fixed. Board: slot moved from the eval to the helper. Central reservation: experiment and unit set to the helper.
Slots :1/:2 stay with the eval. Capacity request untouched. Reverse by moving the slot back to the eval the same way."""
import json,time,yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;RID='us-east5-b-v6e32-three-20261020:0'
EVAL='gemma4-26b-a4b-posttraining98k-sft-eval-20261020'
H='gemma4-base-sampling-gsm8k-east5-helper-20261020';HUNIT=H+'.service'
NOTE="User 2026-10-21: 'both, give it to the helper for now': lent to the base-sampling helper while the eval's v6e-32 layout (OOM at engine init) is fixed; return to "+EVAL+" afterwards."
stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/f'control-board.before-lend-v6e32-three0-{stamp}.yaml').write_text(raw)
    holders=[e['id'] for e in data['experiments'] if RID in e.get('assigned_resource_ids',[])]
    assert holders in ([EVAL],[H]),holders
    for e in data['experiments']:
        if e['id']==EVAL:e['assigned_resource_ids']=[r for r in e['assigned_resource_ids'] if r!=RID]
    h=next(e for e in data['experiments'] if e['id']==H)
    if 'v6e-32' not in h.get('compatible_accelerators',[]):h.setdefault('compatible_accelerators',[]).append('v6e-32')
    if RID not in h.setdefault('assigned_resource_ids',[]):h['assigned_resource_ids'].append(RID)
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
C=Path('/home/rebecca/controller/central-recovery-20260920/config.json');raw=C.read_text();c=json.loads(raw)
(C.parent/f'config.before-{stamp}-lend-v6e32-three0-to-helper.json').write_text(raw)
x=next(x for x in c['capacity_reservations'] if x.get('resource_id')==RID)
x.update(experiment_id=H,unit=HUNIT,note=NOTE+' Before: '+x.get('note',''))
t=C.with_suffix('.json.tmp');t.write_text(json.dumps(c,indent=1)+'\n');t.replace(C)
print('board + reservation:',RID,'->',H)

# SUPERSEDED 2026-10-21: one-off record of what ran. Do not reuse. It edits the central config outside the board lock and does not
# check the reservation owner (Codex/Fable review). Use /home/rebecca/controller/capacity-handoff/capacity_handoff.py instead.
