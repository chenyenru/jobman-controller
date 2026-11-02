"""Register gemma4-behavior-scoring-east5-20261016 in the Jobman control board (queued; the controller claims TPUs at launch)."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-behavior-scoring-east5-20261016'
# The two us-east5-a v5p slots the completed behavior-sampling run used (reassociated, not new capacity requests).
entry=dict(id=E,title="Gemma 4 26B-A4B behavior scoring (tier 2) · teacher-forced log-probs of the T=1 behavior samples under 7 checkpoints · KL to base, cross-likelihood matrix",
           task_kind='inference',portable_task=str(D/'controller.py'),compatible_accelerators=['v5p-16','v5p-32','v5p-64'],
           allowed_regions=['us-east5'],artifact_buckets={'us-east5':['rebecca_east5']},assigned_resource_ids=['olmo31-aime24-v5p16-x4-20260905-r1:3','east5-v5p32-extra-20260915:0'],priority='high',
           checkpoint_id='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items')
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);data=yaml.safe_load(p.read_text())
    if any(e['id']==E for e in data['experiments']):print('already registered',E)
    else:
        (D/'control-board.before-register.yaml').write_text(p.read_text())
        # A resource belongs to one experiment: move the two slots from the COMPLETED sampling run (reassignment only).
        src=next(e for e in data['experiments'] if e['id']=='gemma4-behavior-sampling-east5-20261009')
        assert db.experiment_states()[src['id']]['lifecycle']=='COMPLETED',src['id']
        src['assigned_resource_ids']=[r for r in src.get('assigned_resource_ids',[]) if r not in entry['assigned_resource_ids']]
        data['experiments'].append(entry);BoardRegistry.model_validate(data)
        t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p);print('registered',E)
db.set_experiment_lifecycle(E,'ACTIVE',note='Registered 2026-10-16 (user: queue tier 2). Controller unit '+E+'.service launches on READY + device-idle us-east5 rebecca v5p TPUs; '+str(D/'README.md'))
print(db.experiment_states().get(E) and dict(db.experiment_states()[E]))
