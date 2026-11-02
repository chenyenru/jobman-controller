"""User 2026-10-21: "yes to the eval for now" -- the six us-east5 v6e-32 slots still assigned to the completed PostTraining9.8k SFT
(us-east5-v6e32-five-20260914:0-4, us-east5-b-v6e32-extra-20260915:0) go to the PostTraining9.8k checkpoint eval, on the board and in
the central capacity_reservations (unit gemma4-pt98k-eval-supervisor.service). Capacity requests untouched."""
import json,time,yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-26b-a4b-posttraining98k-sft-eval-20261020';UNIT='gemma4-pt98k-eval-supervisor.service'
SFT='gemma4-26b-a4b-posttraining98k-sft-20261020'
RIDS=['us-east5-v6e32-five-20260914:%d'%i for i in range(5)]+['us-east5-b-v6e32-extra-20260915:0']
NOTE="User 2026-10-21: 'yes to the eval for now': moved from the completed "+SFT+" to the PostTraining9.8k checkpoint eval (SFT-618 held-out first)."
stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/f'control-board.before-sft-v6e32-to-eval-{stamp}.yaml').write_text(raw)
    holders={r:[e['id'] for e in data['experiments'] if r in e.get('assigned_resource_ids',[])] for r in RIDS}
    assert all(h in ([SFT],[E],[]) for h in holders.values()),holders
    for e in data['experiments']:
        if e['id']==SFT:e['assigned_resource_ids']=[r for r in e['assigned_resource_ids'] if r not in RIDS]
    ex=next(e for e in data['experiments'] if e['id']==E)
    ex['assigned_resource_ids']+=[r for r in RIDS if r not in ex['assigned_resource_ids']]
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
C=Path('/home/rebecca/controller/central-recovery-20260920/config.json');raw=C.read_text();c=json.loads(raw)
(C.parent/f'config.before-{stamp}-sft-v6e32-to-eval.json').write_text(raw)
for r in RIDS:
    x=next((x for x in c['capacity_reservations'] if x.get('resource_id')==r),None)
    if x is None:c['capacity_reservations'].append(dict(experiment_id=E,unit=UNIT,resource_id=r,note=NOTE))
    else:x.update(experiment_id=E,unit=UNIT,note=NOTE+' Before: '+x.get('note',''))
t=C.with_suffix('.json.tmp');t.write_text(json.dumps(c,indent=1)+'\n');t.replace(C)
print('board + reservations ->',E,':',', '.join(RIDS))

# SUPERSEDED 2026-10-21: one-off record of what ran. Do not reuse. It edits the central config outside the board lock and does not
# check the reservation owner (Codex/Fable review). Use /home/rebecca/controller/capacity-handoff/capacity_handoff.py instead.
