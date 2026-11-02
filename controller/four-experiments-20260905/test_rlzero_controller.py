import copy
import json
from pathlib import Path
import pytest
import rlvr_controller_launcher as launcher
import rlvr_recovery as recovery
import rlvr_validation_controller as validation
from test_rlvr_recovery import complete_plan


def recipe_config():
    return dict(accelerator='v6e-32',prompt_cap=2048,learning_rate=1e-6,beta=0,
        recipe=copy.deepcopy(launcher.RLZERO_PARAMETERS),recipe_adapter='rlzero-v6e32-v2',mesh=[4,2,1,2,2])


def test_each_scientific_parameter_is_required():
    config=recipe_config();assert launcher.validate_recipe(config)
    for key in launcher.RLZERO_PARAMETERS:
        bad=copy.deepcopy(config);bad['recipe'].pop(key)
        with pytest.raises(RuntimeError):launcher.validate_recipe(bad)
    bad=copy.deepcopy(config);bad.pop('recipe_adapter')
    with pytest.raises(RuntimeError):launcher.validate_recipe(bad)


def test_recipe_plan_accepts_support_but_rejects_legacy_hardware_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(recovery.common,'local',lambda p:Path(p).resolve())
    path,_=complete_plan(tmp_path)
    # Fixture returns path to its complete legacy plan.
    plan=json.loads(path.read_text())
    config=Path(plan['deployment']['config']['path']);config.write_bytes(recovery.canonical(recipe_config()))
    plan['deployment']['config']['sha256']=recovery.sha(config.read_bytes())
    plan['requested_recipe']={'name':launcher.RLZERO_NAME}
    plan['training_schedule'].update(scheduled_rows=64000,global_prompt_batch=32,optimizer_updates=2000,prompt_cap=2048)
    path.write_bytes(recovery.canonical(plan))
    assert recovery.base_plan(path)[0]['training_schedule']['optimizer_updates']==2000
    with pytest.raises(recovery.Blocked,match='does not cover'):recovery.validated_plan(path)
    adapter=recovery.Adapter.__new__(recovery.Adapter);adapter.plan_path=path
    assert adapter.total_steps()==2000


def test_validation_launch_propagates_recipe(monkeypatch):
    commands=[];monkeypatch.setattr(validation,'_ssh',lambda *a,**k:commands.append(a[2]))
    from test_rlvr_validation_controller import context
    attempt=dict(remote_stage='/home/rebecca/stage',validation_root='/home/rebecca/validation',
        validation_id='a'*64,bootstrap_root='/home/rebecca/bootstrap',plan_sha='b'*64,prompt_cap=2048,
        checkpoint_base='gs://rebecca_east5/validation',recipe=launcher.RLZERO_NAME)
    validation._launch_phase(context(),attempt,'baseline',0,'boot','10.0.0.1:23456')
    assert 'RLVR_RECIPE='+launcher.RLZERO_NAME in commands[0]
