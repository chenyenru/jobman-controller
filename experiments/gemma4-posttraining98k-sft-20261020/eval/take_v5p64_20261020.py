"""User 2026-10-20: "yes, reassign the v5p-64 to the eval". Move east5-v5p64-extra-20260915:0 (us-east5-a v5p-64) from the
completed Gemma 4 PostTraining9.8k SFT (production and regen309 runs both done) to its eval: board assignment and central
capacity reservation. The capacity request itself is untouched. The user also asked that the eval be stopped for the 9.8k
RLVR continuation once that run is prepared (eval lifecycle -> PAUSED stops it at once)."""
import json, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
from jobman.external import ExternalRuns
RID = 'east5-v5p64-extra-20260915:0'
SFT = 'gemma4-26b-a4b-posttraining98k-sft-20261020'
EVAL = 'gemma4-26b-a4b-posttraining98k-sft-eval-20261020'
D = Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/eval')
db = Database()
assert db.experiment_states()[SFT]['lifecycle'] == 'COMPLETED'
active = [r for r in ExternalRuns(db).rows() if r['resource_id'] == RID and r['state'] in ('LAUNCHING', 'RUNNING', 'UNKNOWN')]
assert not active, active
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    (D / 'control-board.before-v5p64-20261020.yaml').write_text(text)
    holders = [e['id'] for e in data['experiments'] if RID in e.get('assigned_resource_ids', [])]
    assert holders == [SFT], holders
    for e in data['experiments']:
        if e['id'] == SFT:
            e['assigned_resource_ids'] = [r for r in e['assigned_resource_ids'] if r != RID]
    ev = next(e for e in data['experiments'] if e['id'] == EVAL)
    ev['assigned_resource_ids'] = [RID] + [r for r in ev.get('assigned_resource_ids', []) if r != RID]
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
cp = Path('/home/rebecca/controller/central-recovery-20260920/config.json')
(D / 'central-config.before-v5p64-20261020.json').write_text(cp.read_text())
c = json.loads(cp.read_text())
entry = next(r for r in c['capacity_reservations'] if r['resource_id'] == RID)
assert entry['experiment_id'] == SFT, entry['experiment_id']
entry.update(experiment_id=EVAL, unit='gemma4-pt98k-eval-supervisor.service',
             note="User 2026-10-20: 'yes, reassign the v5p-64 to the eval': the us-east5-a v5p-64 runs the PostTraining9.8k SFT eval "
                  "(SFT and regen309 completed); stop the eval for the 9.8k RLVR continuation once it is prepared. Before: " + entry.get('note', ''))
t = cp.with_suffix('.tmp'); t.write_text(json.dumps(c, indent=1) + '\n'); t.replace(cp)
print('moved', RID, 'from', SFT, 'to', EVAL)
