"""User 2026-10-20: "use v6e-8 available in the us-east5" / "Take the helper's v6e-8". Assign olmo3-v6e8-retry4-east5b-20260826:2
to the Gemma 4 PostTraining9.8k SFT eval (it was assigned to the completed gemma4-behavior-sampling-east5-20261009). The base-sampling
helper skips slots an ACTIVE experiment holds on the board, so it does not relaunch there. Capacity request untouched."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
RID = 'olmo3-v6e8-retry4-east5b-20260826:2'
EVAL = 'gemma4-26b-a4b-posttraining98k-sft-eval-20261020'
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/control-board.before-v6e8-to-eval-20261020.yaml').write_text(text)
    for e in data['experiments']:
        if e['id'] != EVAL and RID in e.get('assigned_resource_ids', []):
            e['assigned_resource_ids'] = [r for r in e['assigned_resource_ids'] if r != RID]; print('removed from', e['id'])
    ev = next(e for e in data['experiments'] if e['id'] == EVAL)
    ev['assigned_resource_ids'] = list(dict.fromkeys(ev.get('assigned_resource_ids', []) + [RID]))
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
print('assigned', RID, 'to', EVAL)
