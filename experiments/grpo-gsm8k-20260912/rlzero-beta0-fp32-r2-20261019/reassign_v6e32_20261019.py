"""User 2026-10-19: "try to utilize the v6e-32 available". The READY us-east5-b v6e-32 (two:0) sat idle under r1, which already trains on
the v5p-32 (one placement per run). Both two-20261016 slots move from r1 to this replicate (r2); r1 keeps the v5p-32 and the v6e-64."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;R1='gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016';R2='gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-r2-20261019'
RIDS=['us-east5-b-v6e32-two-20261016:0','us-east5-b-v6e32-two-20261016:1']
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/'control-board.before-v6e32-20261019.yaml').write_text(raw)
    ex={e['id']:e for e in data['experiments']}
    for rid in RIDS:
        assert [e['id'] for e in data['experiments'] if rid in e.get('assigned_resource_ids',[])]==[R1],rid
        ex[R1]['assigned_resource_ids']=[r for r in ex[R1]['assigned_resource_ids'] if r!=rid]
        ex[R2]['assigned_resource_ids']=list(dict.fromkeys(ex[R2]['assigned_resource_ids']+[rid]))
    ex[R2]['compatible_accelerators']=['v5p-64','v6e-32']
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
    print('r1:',ex[R1]['assigned_resource_ids'],'| r2:',ex[R2]['assigned_resource_ids'])
