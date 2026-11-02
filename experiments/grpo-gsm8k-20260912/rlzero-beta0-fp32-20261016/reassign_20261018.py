"""User 2026-10-18: "now have the tpus originally reserved for behavioral sampling also used for the kl-off rl-zero training" and
"for europe-west4-a, yes, use the second europe-west4-a v6e-8". Board assignment changes only (capacity requests untouched).
- east5-v5p32-extra-20260915:0 (v5p-32, us-east5-a): gemma4-behavior-scoring-east5-20261016 (COMPLETED; it inherited it from the
  sampling run) -> KL-off RL-Zero (v5p-32 is one of its layouts).
- europe-west4-v6e8-extra-20260914:0 (v6e-8, europe-west4-a, unassigned) -> gemma4-base-sampling-gsm8k-euw4-20261016.
The sampling run's eight us-east5-b v6e-8s and the v5p-16 cannot hold the 26B fp32 training state, so they are left as they are."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent
MOVES=[('east5-v5p32-extra-20260915:0','gemma4-behavior-scoring-east5-20261016','gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016'),
       ('europe-west4-v6e8-extra-20260914:0',None,'gemma4-base-sampling-gsm8k-euw4-20261016')]
db=Database();lc=db.experiment_states()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/'control-board.before-reassign-20261018.yaml').write_text(raw)
    ex={e['id']:e for e in data['experiments']}
    for rid,src,dst in MOVES:
        holders=[e['id'] for e in data['experiments'] if rid in e.get('assigned_resource_ids',[])]
        assert holders==([src] if src else []),(rid,holders)
        if src:
            assert lc[src]['lifecycle']=='COMPLETED',(src,lc[src]['lifecycle'])
            ex[src]['assigned_resource_ids']=[r for r in ex[src]['assigned_resource_ids'] if r!=rid]
        ex[dst]['assigned_resource_ids']=list(dict.fromkeys(ex[dst].get('assigned_resource_ids',[])+[rid]))
        print('assigned',rid,'->',dst,'(from',src,')')
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
