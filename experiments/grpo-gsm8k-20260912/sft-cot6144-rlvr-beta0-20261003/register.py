"""Register one SFT-start beta=0 run in the Jobman control board (pending; its controller claims the TPU at launch)."""
import json,sys,yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(sys.argv[1]);plan=json.loads((D/'plan.json').read_text());step=plan['init_checkpoint']['step']
entry=dict(id=plan['experiment_id'],title=f"Gemma 4 26B-A4B GSM8K GRPO · SFT step {step} start · beta 0 · SFT-unseen rows",
           task_kind='training',portable_task=str(D/'controller.py'),compatible_accelerators=[plan['capacity_policy']['accelerator']],
           allowed_regions=['us-east5'],artifact_buckets={'us-east5':['rebecca_east5']},assigned_resource_ids=[],priority='high',
           checkpoint_id=plan['init_checkpoint']['region_local_copy'])
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);data=yaml.safe_load(p.read_text())
    if any(e['id']==entry['id'] for e in data['experiments']):print('already registered',entry['id'])
    else:
        (D/'control-board.before-register.yaml').write_text(p.read_text())
        data['experiments'].append(entry);BoardRegistry.model_validate(data)
        t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p);print('registered',entry['id'])
    db.register_experiment_shards(entry['id'],[plan['shard_id']])
    db.set_experiment_lifecycle(entry['id'],'ACTIVE',note='Registered 2026-10-03; controller '+plan['controller_unit']+' launches on '+plan['capacity_policy']['tpu_name']+' when READY + all hosts idle; '+str(D/'plan.json'))
