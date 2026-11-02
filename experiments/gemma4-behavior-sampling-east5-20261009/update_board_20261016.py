"""2026-10-16 (user: 'yes, stage it and add it to the run'): board record for + Human-SFT s233; reactivate (it was COMPLETED). Same lock/validation as register.py."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-behavior-sampling-east5-20261009'
TITLE="Gemma 4 26B-A4B behavior sampling · 8 samples @ T=1 · per-token logprob/entropy/stop-prob · GSM8K 200 + MATH-500 200 · SFT80, SFT80->RL153, base, SFT160, SFT160->RL73, RL-Zero233, SFT233, Human-SFT233"
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    e=next(x for x in data['experiments'] if x['id']==E)
    (D/'control-board.before-update-20261016-human233.yaml').write_text(raw)
    e['title']=TITLE
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
    print('updated',e['title'],e.get('assigned_resource_ids'),e.get('compatible_accelerators'))
db.set_experiment_lifecycle(E,'ACTIVE',note='Reactivated 2026-10-16 (user): + Human-SFT s233 (std prompt, gsm8k + math500); see README')
print(db.experiment_states().get(E))
