"""Register the europe-west4 base-model GSM8K behavior sampling in the Jobman board (user 2026-10-16)."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E=D.name;RID='europe-west4-a-v6e8-extra2-20260913:1'
entry=dict(id=E,title="Gemma 4 26B-A4B base \xb7 behavior sampling \xb7 8 samples @ T=1 \xb7 GSM8K test questions outside the 200-question subset (1,119) \xb7 europe-west4-a v6e-8",
           task_kind='inference',portable_task=str(D/'controller.py'),compatible_accelerators=['v6e-8'],
           allowed_regions=['europe-west4'],artifact_buckets={'europe-west4':['rebecca_europe_west4']},assigned_resource_ids=[RID],priority='normal',
           checkpoint_id='gs://rebecca_europe_west4/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1/0/items')
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    holders=[e['id'] for e in data['experiments'] if RID in e.get('assigned_resource_ids',[])]
    assert not holders,holders
    if any(e['id']==E for e in data['experiments']):print('already registered',E)
    else:
        (D/'control-board.before-register.yaml').write_text(raw)
        data['experiments'].append(entry);BoardRegistry.model_validate(data)
        t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p);print('registered',E,RID)
db.set_experiment_lifecycle(E,'ACTIVE',note='Registered 2026-10-16 (user request): base T=1 sampling of the remaining 1,119 GSM8K test questions on europe-west4-a; '+str(D/'manifest/protocol-v1.json'))
