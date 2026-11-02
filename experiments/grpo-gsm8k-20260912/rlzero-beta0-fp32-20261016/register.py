"""Register the KL-off RL-Zero GRPO run in the Jobman control board (pending; the controller claims a TPU at launch)."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016'
entry=dict(id=E,title="Gemma 4 26B-A4B GSM8K GRPO \xb7 RL-Zero with KL off (beta=0) \xb7 accuracy + format reward \xb7 fp32 stop-turn \xb7 budget instrumented",
           task_kind='training',portable_task=str(D/'controller.py'),compatible_accelerators=['v5p-64','v5p-32','v6e-32'],
           allowed_regions=['us-east5'],artifact_buckets={'us-east5':['rebecca_east5']},assigned_resource_ids=[],priority='high',
           checkpoint_id='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items')
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    if any(e['id']==E for e in data['experiments']):print('already registered',E)
    else:
        (D/'control-board.before-register.yaml').write_text(raw)
        data['experiments'].append(entry);BoardRegistry.model_validate(data)
        t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p);print('registered',E)
db.set_experiment_lifecycle(E,'ACTIVE',note='Registered 2026-10-16 (user request): KL-off RL-Zero; waits for READY + all-host idle unreserved us-east5 v5p-64 > v5p-32 > v6e-32; '+str(D/'plan.json'))
print(dict(db.experiment_states().get(E) or {}))
