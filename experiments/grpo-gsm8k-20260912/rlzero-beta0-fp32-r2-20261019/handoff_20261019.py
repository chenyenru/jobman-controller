"""User 2026-10-19: "run KL-off R1-Zero training on v5p-64 also" -> second, independent run on the us-east5-a v5p-64 -> "Preempt DeepScaleR now".
DeepScaleR (qwen35-4b-base-deepscaler-grpo-20261009) was stopped with its own `launch.py stop` (claim closed, durable step 136).
This moves the v5p-64 everywhere DeepScaleR held it and registers this run:
- board: east5-v5p64-extra-20260915:0 removed from DeepScaleR, registered experiment assigned it;
- central capacity_reservations (config.json): the resource_id reservation now names this run and its unit;
- DeepScaleR launch-state.json: target moved to its next board slot (a v6e-32), staged fields cleared, so its supervisor
  waits for its v6e-32s instead of relaunching on the v5p-64. Capacity requests are untouched."""
import json,yaml,time
from pathlib import Path
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
D=Path(__file__).parent;E='gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-r2-20261019';RID='east5-v5p64-extra-20260915:0';DS='qwen35-4b-base-deepscaler-grpo-20261009'
UNIT='gemma-grpo-rlzero-beta0-fp32-r2.service'
db=Database()
with request_lock(db.root):
    p=default_registry_path(db);raw=p.read_text();data=yaml.safe_load(raw)
    (D/'control-board.before-handoff-20261019.yaml').write_text(raw)
    ex={e['id']:e for e in data['experiments']}
    holders=[e['id'] for e in data['experiments'] if RID in e.get('assigned_resource_ids',[])]
    assert holders==[DS],holders
    ex[DS]['assigned_resource_ids']=[r for r in ex[DS]['assigned_resource_ids'] if r!=RID]
    nxt=ex[DS]['assigned_resource_ids'][0]
    assert E not in ex
    data['experiments'].append(dict(id=E,title="Gemma 4 26B-A4B GSM8K GRPO \xb7 RL-Zero with KL off (beta=0) \xb7 replicate r2 (same recipe and seed) \xb7 us-east5-a v5p-64",
        task_kind='training',portable_task=str(D/'controller.py'),compatible_accelerators=['v5p-64'],allowed_regions=['us-east5'],
        artifact_buckets={'us-east5':['rebecca_east5']},assigned_resource_ids=[RID],priority='high',
        checkpoint_id='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items'))
    BoardRegistry.model_validate(data)
    t=p.with_suffix('.tmp');t.write_text(yaml.safe_dump(data,sort_keys=False));t.replace(p)
db.set_experiment_lifecycle(E,'ACTIVE',note='Registered 2026-10-19 (user): second, independent KL-off RL-Zero run on the us-east5-a v5p-64 (DeepScaleR preempted at durable step 136); '+str(D/'plan.json'))
C=Path('/home/rebecca/controller/central-recovery-20260920/config.json');c=json.loads(C.read_text())
r=[x for x in c['capacity_reservations'] if x.get('resource_id')==RID];assert len(r)==1 and r[0]['experiment_id']==DS,r
r[0].update(experiment_id=E,unit=UNIT,note="User 2026-10-19: 'run KL-off R1-Zero training on v5p-64 also' / 'Preempt DeepScaleR now': the us-east5-a v5p-64 now holds the KL-off RL-Zero replicate (r2). Before: "+r[0].get('note',''))
t=C.with_suffix('.json.tmp');t.write_text(json.dumps(c,indent=1)+'\n');t.replace(C)
L=Path('/home/rebecca/qwen35-4b-deepscaler-grpo-20261009/launch-state.json');s=json.loads(L.read_text())
assert not s.get('running') and s.get('claim_closed') and s['resource_id']==RID
s.update(resource_id=nxt,staged_node=None,staged_node_id=None,setup_unit=None,preempted_for=dict(at=time.time(),by=E,resource_id=RID,durable_step=s.get('latest_durable_step')))
t=L.with_suffix('.json.tmp');t.write_text(json.dumps(s,indent=2)+'\n');t.replace(L)
print('board: v5p-64 ->',E,'| reservation ->',UNIT,'| DeepScaleR target ->',nxt)
