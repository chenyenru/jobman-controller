"""2026-10-15 (user): board record for the extended run: + SFT160->RL s73, + v6e-64 (16 single-host parts). Same lock/validation as register.py."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-behavior-sampling-east5-20261009'
TITLE="Gemma 4 26B-A4B behavior sampling · 8 samples @ T=1 · per-token logprob/entropy/stop-prob · GSM8K 200 + MATH-500 200 · SFT80, SFT80->RL153, base, SFT160, SFT160->RL73, RL-Zero233, SFT233"
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    e=next(x for x in data['experiments'] if x['id']==E)
    (D/'control-board.before-update-20261015-sft233.yaml').write_text(raw)
    e['title']=TITLE
    e['compatible_accelerators']=sorted(set(e.get('compatible_accelerators',[]))|{'v6e-64'})
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
    print('updated',e['title'],e['compatible_accelerators'])
