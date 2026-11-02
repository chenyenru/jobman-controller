"""Top session / user 2026-10-20 ("v6e-32s + adapt the eval"): allow v6e-32 in the eval's board entry (compatible_accelerators only;
no resource is assigned here -- the planned us-east5-b v6e-32s are requested separately)."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
E = 'gemma4-26b-a4b-posttraining98k-sft-eval-20261020'
db = Database()
with request_lock(db.root):
    p = default_registry_path(db); text = p.read_text(); data = yaml.safe_load(text)
    Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/control-board.before-v6e32-20261020.yaml').write_text(text)
    e = next(x for x in data['experiments'] if x['id'] == E)
    e['compatible_accelerators'] = ['v5p-64', 'v6e-32', 'v5p-32', 'v5p-16', 'v6e-8']
    BoardRegistry.model_validate(data)
    t = p.with_suffix('.tmp'); t.write_text(yaml.safe_dump(data, sort_keys=False)); t.replace(p)
    print(E, e['compatible_accelerators'], e['assigned_resource_ids'])
