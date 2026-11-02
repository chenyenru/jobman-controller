import json
from types import SimpleNamespace
import pytest
import olmo_v6e64_partitions as p
@pytest.mark.parametrize("state,phase,active,accelerator,placement,expected",[
 ("RUNNING","training",True,"v6e-32",None,True),
 ("LAUNCHING","training",True,"v6e-32",None,False),
 ("RUNNING","preparing",True,"v6e-32",None,False),
 ("RUNNING","training",False,"v6e-32",None,False),
 ("RUNNING","training",True,"v6e-64",None,False),
 ("RUNNING","training",True,"v6e-32","{}",False),
])
def test_requires_observed_native_training(state,phase,active,accelerator,placement,expected):
 db=SimpleNamespace(resource_observation_identity=lambda _:dict(accelerator=accelerator,tpu_name='t'))
 run=dict(state=state,resource_id='q:0',tpu_name='t',placement_json=placement,detail=json.dumps(dict(phase=phase,assigned_work_active=active)))
 assert p.native32_started(db,[run]) is expected

def test_no_production_runs_cannot_trigger_migration():
 assert not p.native32_started(None,[])
