"""User 2026-10-20: "stop RL-Zero r2 now and give the v5p-64 to the SFT". Move east5-v5p64-extra-20260915:0 from the KL-off
RL-Zero replicate r2 to the Gemma 4 PostTraining9.8k SFT: board assignment and central capacity reservation.
The capacity request itself is untouched."""
import json, yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
RID = 'east5-v5p64-extra-20260915:0'
SFT = 'gemma4-26b-a4b-posttraining98k-sft-20261020'
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/control-board.before-v5p64-20261020.yaml').write_text(text)
    for e in data['experiments']:
        if e['id'] != SFT and RID in e.get('assigned_resource_ids', []):
            e['assigned_resource_ids'] = [r for r in e['assigned_resource_ids'] if r != RID]
            print('removed from', e['id'])
    sft = next(e for e in data['experiments'] if e['id'] == SFT)
    sft['assigned_resource_ids'] = [RID] + [r for r in sft.get('assigned_resource_ids', []) if r != RID]
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
cp = Path('/home/rebecca/controller/central-recovery-20260920/config.json')
c = json.loads(cp.read_text())
entry = next(r for r in c['capacity_reservations'] if r['resource_id'] == RID)
entry.update(experiment_id=SFT, unit='gemma4-pt98k-sft-supervisor.service',
             note="User 2026-10-20: 'stop RL-Zero r2 now and give the v5p-64 to the SFT': the us-east5-a v5p-64 holds the Gemma 4 26B-A4B "
                  "PostTraining9.8k SFT; r2 paused (resume from committed step 40). Before: " + entry.get('note', ''))
t = cp.with_suffix('.tmp'); t.write_text(json.dumps(c, indent=1) + '\n'); t.replace(cp)
print('moved', RID, 'to', SFT)
