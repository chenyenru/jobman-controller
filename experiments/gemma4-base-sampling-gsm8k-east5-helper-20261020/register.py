"""Register the us-east5 helper of the base-model GSM8K behavior sampling (user 2026-10-20). No board assignment: it runs only on
slices lent by the KL-off RL-Zero runs while both are placed elsewhere (controller.yield_slot)."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E=D.name
entry=dict(id=E,title="Gemma 4 26B-A4B base \xb7 behavior sampling \xb7 8 samples @ T=1 \xb7 GSM8K (1,119 outside the 200 subset) \xb7 us-east5 helper on lent v6e-64 / v6e-32",
           task_kind='inference',portable_task=str(D/'controller.py'),compatible_accelerators=['v6e-64','v6e-32'],allowed_regions=['us-east5'],
           artifact_buckets={'us-east5':['rebecca_east5']},assigned_resource_ids=[],priority='normal',
           checkpoint_id='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items')
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    if not any(e['id']==E for e in data['experiments']):
        (D/'control-board.before-register.yaml').write_text(raw);data['experiments'].append(entry);BoardRegistry.model_validate(data)
        t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p);print('registered',E)
db.set_experiment_lifecycle(E,'ACTIVE',note='Registered 2026-10-20 (user): us-east5 helper for base T=1 GSM8K sampling on lent KL-off slices; '+str(D/'manifest/protocol-v1.json'))
