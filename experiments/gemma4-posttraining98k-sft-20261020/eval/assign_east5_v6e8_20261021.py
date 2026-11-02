"""User 2026-10-21: "move this [the PostTraining9.8k checkpoint eval] to the v6e-8s i have in us-east5" / "i want v5p64 to [run RLVR
run A]"; for machine-7 (running the base-sampling helper): "Stop helper, eval now".
Moves every us-east5 v6e-8 slot still assigned to the finished gemma4-behavior-sampling-east5-20261009 to the eval, on the board
and in the central capacity_reservations (unit gemma4-pt98k-eval-supervisor.service). Capacity requests are untouched."""
import json,time,yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-26b-a4b-posttraining98k-sft-eval-20261020';UNIT='gemma4-pt98k-eval-supervisor.service'
OLD='gemma4-behavior-sampling-east5-20261009'
RIDS=['us-east5-v6e-8-machine:0','olmo3-v6e8-retry4-east5b-20260826:3','refresh-extra-east5b-v6e8-x2-20260905-r1:0',
      'refresh-extra-east5b-v6e8-x2-20260905-r1:1','suspended-refresh-east5b-v6e8-x3-20260905-r1:0',
      'suspended-refresh-east5b-v6e8-x3-20260905-r1:1','suspended-refresh-east5b-v6e8-x3-20260905-r1:2']
NOTE="User 2026-10-21: 'move this [PostTraining9.8k checkpoint eval] to the v6e-8s i have in us-east5' (machine-7: 'Stop helper, eval now'). Before: assigned to the finished "+OLD+"."
stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/f'control-board.before-east5-v6e8-{stamp}.yaml').write_text(raw)
    holders={r:[e['id'] for e in data['experiments'] if r in e.get('assigned_resource_ids',[])] for r in RIDS}
    assert all(h in ([OLD],[E],[]) for h in holders.values()),holders
    for e in data['experiments']:
        if e['id']==OLD:e['assigned_resource_ids']=[r for r in e['assigned_resource_ids'] if r not in RIDS]
    ex=next(e for e in data['experiments'] if e['id']==E)
    ex['assigned_resource_ids']+=[r for r in RIDS if r not in ex['assigned_resource_ids']]
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
C=Path('/home/rebecca/controller/central-recovery-20260920/config.json');raw=C.read_text();c=json.loads(raw)
(C.parent/f'config.before-{stamp}-east5-v6e8-to-pt98k-eval.json').write_text(raw)
for r in RIDS:
    x=next((x for x in c['capacity_reservations'] if x.get('resource_id')==r),None)
    if x is None:c['capacity_reservations'].append(dict(experiment_id=E,unit=UNIT,resource_id=r,note=NOTE))
    else:x.update(experiment_id=E,unit=UNIT,note=NOTE+' Before: '+x.get('note',''))
t=C.with_suffix('.json.tmp');t.write_text(json.dumps(c,indent=1)+'\n');t.replace(C)
print('board + reservations ->',E,':',', '.join(RIDS))

# SUPERSEDED 2026-10-21: one-off record of what ran. Do not reuse. It edits the central config outside the board lock and does not
# check the reservation owner (Codex/Fable review). Use /home/rebecca/controller/capacity-handoff/capacity_handoff.py instead.
