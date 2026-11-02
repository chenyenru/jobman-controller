"""Exact v5p topology gates, with no cloud calls or workload launches."""
import json
from types import SimpleNamespace

import pytest

import rlvr_controller_launcher as launcher
import rlvr_recovery as recovery
import rlvr_validation_controller as validation
import build_rlvr_capsule as builder
from test_rlvr_controller_launcher import fixtures
from test_rlvr_recovery import complete_plan


def resource():
    return dict(project='vision-mix',zone='us-east5-a',accelerator='v5p-128',
                tpu_name='exact-v5p',resource_id='q:0')


def v5p_context(tmp_path):
    path=fixtures(tmp_path)
    context=json.loads(path.read_bytes())
    config_path=tmp_path/'config.json'
    config=json.loads(config_path.read_bytes())
    config.update(zone='us-east5-a',accelerator='v5p-128',worker_count=16,
                  global_device_count=64,mesh=[4,2,1,2,4])
    config_path.write_bytes(recovery.canonical(config))
    plan_path=tmp_path/'plan.json'
    plan=json.loads(plan_path.read_bytes())
    plan.update(zone='us-east5-a',accelerator='v5p-128')
    contract=launcher.topology(resource())['contract']
    plan['deployment']['contract']=contract
    plan['deployment']['config']['sha256']=recovery.sha(config_path.read_bytes())
    receipt_path=tmp_path/'receipt.json'
    receipt=json.loads(receipt_path.read_bytes())
    receipt.update(contract=contract,plan_sha256=recovery.sha(recovery.canonical(
        {k:v for k,v in plan.items() if k!='production_validation'})))
    receipt['artifact_sha256']['config']=plan['deployment']['config']['sha256']
    receipt_path.write_bytes(recovery.canonical(receipt))
    plan['production_validation']['receipt']['sha256']=recovery.sha(receipt_path.read_bytes())
    plan_path.write_bytes(recovery.canonical(plan))
    context.update(contract=contract,resource=resource(),plan_sha256=recovery.sha(plan_path.read_bytes()))
    path.write_bytes(recovery.canonical(context))
    return path


def test_v5p_launcher_requires_matching_config_and_sixteen_workers(tmp_path,monkeypatch):
    path=v5p_context(tmp_path)
    calls=[]
    monkeypatch.setattr(launcher,'prepare_worker',lambda c,k,i:calls.append(i) or i)
    launcher.run('prepare',path)
    assert sorted(calls)==list(range(16))
    _,config=launcher.valid_context(path)
    assert launcher.bootstrap_root(config,15).endswith('-15')
    with pytest.raises(RuntimeError):launcher.bootstrap_root(config,16)
    config['mesh']=[8,2,1,2,2]
    (tmp_path/'config.json').write_bytes(recovery.canonical(config))
    with pytest.raises(RuntimeError,match='validated production recipe'):
        launcher.valid_context(path)


def test_v5p_validation_needs_all_sixteen_ready_unique_endpoints(monkeypatch):
    node=dict(state='READY',health='HEALTHY',acceleratorType='v5p-128',
              networkEndpoints=[dict(ipAddress=f'10.0.0.{i+1}') for i in range(16)])
    monkeypatch.setattr(validation,'_gcloud',lambda *a,**k:json.dumps(node))
    context=dict(resource=resource(),deadline=validation.time.time()+60)
    assert validation.fresh_node(context)==node
    node['networkEndpoints'].pop()
    with pytest.raises(validation.Blocked,match='READY, HEALTHY'):
        validation.fresh_node(context)


def test_v5p_receipt_cannot_reuse_eight_host_validation(tmp_path):
    path,plan=complete_plan(tmp_path)
    plan.update(zone='us-east5-a',accelerator='v5p-128')
    contract=launcher.topology(resource())['contract']
    plan['deployment']['contract']=contract
    receipt_path=tmp_path/'validation.json'
    receipt=json.loads(receipt_path.read_bytes())
    receipt.update(contract=contract,plan_sha256=recovery.sha(recovery.canonical(
        {k:v for k,v in plan.items() if k!='production_validation'})))
    receipt_path.write_bytes(recovery.canonical(receipt))
    plan['production_validation']['receipt']['sha256']=recovery.sha(receipt_path.read_bytes())
    path.write_bytes(recovery.canonical(plan))
    with pytest.raises(recovery.Blocked,match='Independent production validation'):
        recovery.validated_plan(path)
    receipt['passed_checks'].remove('eight-host-distributed-runtime')
    receipt['passed_checks'].append('sixteen-host-distributed-runtime')
    receipt_path.write_bytes(recovery.canonical(receipt))
    plan['production_validation']['receipt']['sha256']=recovery.sha(receipt_path.read_bytes())
    path.write_bytes(recovery.canonical(plan))
    assert recovery.validated_plan(path)[0]==plan


def test_v5p_observer_does_not_accept_eight_hosts(tmp_path,monkeypatch):
    adapter=recovery.Adapter.__new__(recovery.Adapter)
    adapter.cloud=lambda r:dict(state='READY',health='HEALTHY',acceleratorType='v5p-128',
                                networkEndpoints=[{}]*8)
    adapter.probe_worker=lambda *a:pytest.fail('partial topology must not be probed as idle')
    assert adapter.observe(resource())['state']=='UNKNOWN'
    adapter.cloud=lambda r:dict(state='READY',health='HEALTHY',acceleratorType='v5p-128',
                                networkEndpoints=[{}]*16)
    seen=[]
    def probe(r,index,run):
        seen.append(index)
        return dict(observed_at=recovery.time.time(),idle=True,device_pids=[],processes=[],assigned_work_active=False)
    adapter.probe_worker=probe
    assert adapter.observe(resource())['state']=='ABSENT'
    assert sorted(seen)==list(range(16))


@pytest.mark.parametrize('value',[
    dict(zone='us-east5-b',accelerator='v5p-128'),
    dict(zone='us-east5-a',accelerator='v6e-32'),
    dict(zone='us-central1-a',accelerator='v5p-128'),
])
def test_no_implicit_zone_or_topology_substitution(value):
    with pytest.raises(RuntimeError,match='unsupported exact'):
        launcher.topology(value)


def test_actual_cloud_path_uses_rlvr_not_shared_inference_topology(monkeypatch):
    target=resource()
    adapter=recovery.Adapter.__new__(recovery.Adapter)
    adapter.db=SimpleNamespace(resource_observation_identity=lambda rid:target)
    recorded=[]
    adapter.record_cloud=lambda *a:recorded.append(a)
    node=dict(name='projects/vision-mix/locations/us-east5-a/nodes/exact-v5p',
              state='READY',health='HEALTHY',acceleratorType='v5p-128',
              networkEndpoints=[{}]*16)
    monkeypatch.setattr(recovery.subprocess,'run',lambda *a,**k:
        SimpleNamespace(returncode=0,stdout=json.dumps(node),stderr=''))
    assert adapter.cloud(target)==node
    assert len(recorded)==1
    node['networkEndpoints'].pop()
    with pytest.raises(recovery.Blocked,match='Fresh cloud topology'):
        adapter.cloud(target)
    assert len(recorded)==1


def test_real_v5p_capsule_and_unvalidated_plan_integration(tmp_path):
    path,plan=complete_plan(tmp_path)
    artifacts=builder.build(tmp_path/'capsule',prompt_cap=1799,accelerator='v5p-128')
    plan.pop('production_validation')
    plan.update(zone='us-east5-a',accelerator='v5p-128',tpu_name='exact-v5p')
    plan['deployment']['contract']=launcher.topology(resource())['contract']
    for name in ('source','config'):
        plan['deployment'][name]=dict(path=str(artifacts[name]),sha256=artifacts[name+'_sha256'])
    path.write_bytes(recovery.canonical(plan))
    assert recovery.base_plan(path)[0]==plan
    with pytest.raises(recovery.Blocked,match='not COMPLETE'):
        recovery.validated_plan(path)
    loaded,_,_,_,config,_=validation.load_unvalidated_plan(dict(plan_path=path,resource=resource()))
    assert loaded==plan
    assert config['worker_count']==16 and config['mesh']==[4,2,1,2,4]


def test_v5p_worker_launch_exports_topology_and_start_deadline(tmp_path,monkeypatch):
    path=v5p_context(tmp_path)
    context,config=launcher.valid_context(path)
    commands=[]
    monkeypatch.setattr(launcher,'gcloud',lambda *a,**k:'')
    monkeypatch.setattr(launcher,'ssh',lambda r,i,c,t:commands.append(c) or '')
    launcher.launch_worker(context,config,15,'10.0.0.1:23456')
    assert 'RLVR_LAUNCH_DEADLINE='+str(int(context['deadline'])) in commands[0]
    assert 'RLVR_ACCELERATOR=v5p-128' in commands[0]
    assert 'RLVR_ZONE=us-east5-a' in commands[0]
    assert 'LimitNOFILE=1048576' in commands[0]
