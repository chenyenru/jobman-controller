"""Europe topology selection remains exact and region-local, without cloud IO."""
import json
import pytest
import build_rlvr_capsule as builder
import rlvr_controller_launcher as launcher
import rlvr_validation_controller as validation


def europe():
    return dict(accelerator='v6e-32',zone='europe-west4-a')


def test_europe_capsule(tmp_path):
    artifacts=builder.build(tmp_path,prompt_cap=1612,zone='europe-west4-a')
    config=json.loads(artifacts['config'].read_bytes())
    assert config['worker_count']==8 and config['global_device_count']==32
    assert config['mesh']==[4,2,1,2,2]
    assert config['checkpoint_dir']=='gs://rebecca_europe_west4/afterpretraining/rlvr/olmo3-base-posttraining98k-europe-v6e32-20260907-r1'
    assert config['final_repo'].endswith('-v6e32-Europe')
    assert launcher.topology(europe())['contract']=='rlvr-europe-west4-v6e32-controller-v1'


@pytest.mark.parametrize('accelerator,zone',[('v5p-128','europe-west4-a'),('v6e-32','us-central2-b'),('v6e-8','europe-west4-a')])
def test_reject_other_topologies(accelerator,zone):
    with pytest.raises(RuntimeError):launcher.topology(dict(accelerator=accelerator,zone=zone))


def test_bucket_metadata_is_exact_and_region_checked(monkeypatch):
    calls=[]
    monkeypatch.setattr(validation,'_remaining',lambda *args:120)
    monkeypatch.setattr(validation,'_run',lambda cmd,**kw:calls.append(cmd) or 'EUROPE-WEST4')
    assert validation.exact_bucket_location(dict(resource=europe()))=='EUROPE-WEST4'
    assert 'gs://rebecca_europe_west4' in calls[0]
    monkeypatch.setattr(validation,'_run',lambda *args,**kw:'US-EAST5')
    with pytest.raises(validation.Blocked):validation.exact_bucket_location(dict(resource=europe()))


def test_east5_replacement_keeps_logical_identity_and_local_storage(monkeypatch):
    resource = dict(accelerator='v6e-32', zone='us-east5-b',
        experiment_id='olmo3-base-posttraining98k-rlvr-europe-v6e32-20260907')
    policy = launcher.regional_policy(resource)
    assert policy['experiment_id'] == resource['experiment_id']
    assert policy['bucket'] == 'rebecca_east5'
    assert policy['region'] == 'us-east5'
    assert launcher.topology(resource)['worker_count'] == 8
    monkeypatch.setattr(validation, '_remaining', lambda *args: 120)
    monkeypatch.setattr(validation, '_run', lambda *args, **kw: 'EUROPE-WEST4')
    with pytest.raises(validation.Blocked):
        validation.exact_bucket_location(dict(resource=resource))
    monkeypatch.setattr(validation, '_run', lambda *args, **kw: 'US-EAST5')
    assert validation.exact_bucket_location(dict(resource=resource)) == 'US-EAST5'
