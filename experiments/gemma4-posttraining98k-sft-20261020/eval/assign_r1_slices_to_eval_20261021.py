"""User 2026-10-21: "give the slices to the Eval (base + SFT 103/309/618, held-out + AIME)" -- RL-Zero r1
(gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016) completed 233/233 at 06:55 UTC; its slots (v5p-32 east5-v5p32-extra-20260915:0,
v6e-32 us-east5-b-v6e32-two-20261016:0/:1) go to the PostTraining9.8k checkpoint eval: board + central capacity_reservations
(unit gemma4-pt98k-eval-supervisor.service). Capacity requests untouched."""
import json,time,yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-26b-a4b-posttraining98k-sft-eval-20261020';UNIT='gemma4-pt98k-eval-supervisor.service'
R1='gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016'
RIDS=['east5-v5p32-extra-20260915:0','us-east5-b-v6e32-two-20261016:0','us-east5-b-v6e32-two-20261016:1']
NOTE="User 2026-10-21: 'give the slices to the Eval (base + SFT 103/309/618, held-out + AIME)': moved from the completed RL-Zero r1 ("+R1+")."
stamp=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/f'control-board.before-r1-slices-to-eval-{stamp}.yaml').write_text(raw)
    holders={r:[e['id'] for e in data['experiments'] if r in e.get('assigned_resource_ids',[])] for r in RIDS}
    assert all(h in ([R1],[E],[]) for h in holders.values()),holders
    for e in data['experiments']:
        if e['id']==R1:e['assigned_resource_ids']=[r for r in e['assigned_resource_ids'] if r not in RIDS]
    ex=next(e for e in data['experiments'] if e['id']==E)
    ex['assigned_resource_ids']+=[r for r in RIDS if r not in ex['assigned_resource_ids']]
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
C=Path('/home/rebecca/controller/central-recovery-20260920/config.json');raw=C.read_text();c=json.loads(raw)
(C.parent/f'config.before-{stamp}-r1-slices-to-eval.json').write_text(raw)
for r in RIDS:
    x=next((x for x in c['capacity_reservations'] if x.get('resource_id')==r),None)
    if x is None:c['capacity_reservations'].append(dict(experiment_id=E,unit=UNIT,resource_id=r,note=NOTE))
    else:x.update(experiment_id=E,unit=UNIT,note=NOTE+' Before: '+x.get('note',''))
t=C.with_suffix('.json.tmp');t.write_text(json.dumps(c,indent=1)+'\n');t.replace(C)
print('board + reservations ->',E,':',', '.join(RIDS))

# SUPERSEDED 2026-10-21: one-off record of what ran. Do not reuse. It edits the central config outside the board lock and does not
# check the reservation owner (Codex/Fable review). Use /home/rebecca/controller/capacity-handoff/capacity_handoff.py instead.
