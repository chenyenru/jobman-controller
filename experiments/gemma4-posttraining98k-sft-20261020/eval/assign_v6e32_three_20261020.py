"""User 2026-10-20: "request three at my request and assign them for posttraining9.8k sft checkpoint evaluation" / "i deleted them,
request the three v6e-32s now" (eval topology choice: "v6e-32s + adapt the eval").
New queue us-east5-b-v6e32-three-20261020 (3 spot v6e-32, enrolled in all-ongoing recovery). This assigns its three slots to the eval:
- board: slots added to the eval's assigned_resource_ids; 'v6e-32' added to its compatible_accelerators;
- central capacity_reservations (config.json): one reservation per slot naming the eval and its unit.
The eval supervisor only places on v6e-32 once its manifest has a v6e-32 layout (manifest v3 has none)."""
import json,time,yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-26b-a4b-posttraining98k-sft-eval-20261020';UNIT='gemma4-pt98k-eval-supervisor.service'
RIDS=['us-east5-b-v6e32-three-20261020:%d'%i for i in range(3)]
NOTE="User 2026-10-20: 'request three at my request and assign them for posttraining9.8k sft checkpoint evaluation': new us-east5-b spot v6e-32 queue us-east5-b-v6e32-three-20261020 for the PostTraining9.8k SFT checkpoint eval."
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/'control-board.before-v6e32-three-20261020.yaml').write_text(raw)
    holders={r:[e['id'] for e in data['experiments'] if r in e.get('assigned_resource_ids',[])] for r in RIDS}
    assert all(not h or h==[E] for h in holders.values()),holders
    ex=next(e for e in data['experiments'] if e['id']==E)
    if 'v6e-32' not in ex['compatible_accelerators']:ex['compatible_accelerators'].append('v6e-32')
    ex['assigned_resource_ids']+=[r for r in RIDS if r not in ex['assigned_resource_ids']]
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
C=Path('/home/rebecca/controller/central-recovery-20260920/config.json');raw=C.read_text();c=json.loads(raw)
(C.parent/'config.before-20261020-v6e32-three-to-pt98k-eval.json').write_text(raw)
have={x.get('resource_id') for x in c['capacity_reservations']}
for r in RIDS:
    if r not in have:c['capacity_reservations'].append(dict(experiment_id=E,unit=UNIT,resource_id=r,note=NOTE))
t=C.with_suffix('.json.tmp');t.write_text(json.dumps(c,indent=1)+'\n');t.replace(C)
print('board + reservations: %s -> %s'%(', '.join(RIDS),E))

# SUPERSEDED 2026-10-21: one-off record of what ran. Do not reuse. It edits the central config outside the board lock and does not
# check the reservation owner (Codex/Fable review). Use /home/rebecca/controller/capacity-handoff/capacity_handoff.py instead.
