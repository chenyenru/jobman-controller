"""Register gemma4-behavior-sampling-east5-20261009 in the Jobman control board (pending; the controller claims TPUs at launch)."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-behavior-sampling-east5-20261009'
entry=dict(id=E,title="Gemma 4 26B-A4B behavior sampling · 8 samples @ T=1 · per-token logprob/entropy/stop-prob · GSM8K 200 + MATH-500 200 · SFT80, SFT80->RL153, base, SFT160",
           task_kind='inference',portable_task=str(D/'controller.py'),compatible_accelerators=['v5p-64','v5p-32','v5p-16','v6e-8','v6e-16'],
           allowed_regions=['us-east5'],artifact_buckets={'us-east5':['rebecca_east5']},assigned_resource_ids=[],priority='high',
           checkpoint_id='gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs/0176ec98ab635ed68c3b7aab97950955fcecbc0c/checkpoints/80/model_params')
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);data=yaml.safe_load(p.read_text())
    if any(e['id']==E for e in data['experiments']):print('already registered',E)
    else:
        (D/'control-board.before-register.yaml').write_text(p.read_text())
        data['experiments'].append(entry);BoardRegistry.model_validate(data)
        t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p);print('registered',E)
db.set_experiment_lifecycle(E,'ACTIVE',note='Registered 2026-10-09 (user request). Controller unit '+E+'.service launches on READY + all-host device-idle us-east5 rebecca TPUs; '+str(D/'README.md'))
print(db.experiment_states().get(E))
