"""User 2026-10-18: "add a v6e-64 layout for the kl-off run". Board assignment only (capacity request untouched):
us-east5-b-v6e64-one-20261012:0 (v6e-64, us-east5-b): qwen35-4b-base-gsm8k-cot6144-sft-20261012 (COMPLETED) -> KL-off RL-Zero."""
import yaml
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;RID='us-east5-b-v6e64-one-20261012:0';SRC='qwen35-4b-base-gsm8k-cot6144-sft-20261012';DST='gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016'
db=Database();lc=db.experiment_states()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/'control-board.before-reassign-v6e64-20261018.yaml').write_text(raw)
    ex={e['id']:e for e in data['experiments']}
    holders=[e['id'] for e in data['experiments'] if RID in e.get('assigned_resource_ids',[])]
    assert holders==[SRC] and lc[SRC]['lifecycle']=='COMPLETED',(holders,lc[SRC]['lifecycle'])
    ex[SRC]['assigned_resource_ids']=[r for r in ex[SRC]['assigned_resource_ids'] if r!=RID]
    ex[DST]['assigned_resource_ids']=list(dict.fromkeys(ex[DST].get('assigned_resource_ids',[])+[RID]))
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
    print('assigned',RID,'->',DST,'(from',SRC,')')
