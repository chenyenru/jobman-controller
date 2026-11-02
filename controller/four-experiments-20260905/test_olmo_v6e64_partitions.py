import copy,json,hashlib,uuid
from pathlib import Path
from types import SimpleNamespace
import pytest
import olmo_v6e64_partitions as policy
import rlvr_controller_launcher as rl
import launch_posttraining98k_sft as sft
import rlvr_recovery
from posttraining.tpu_partition import make_layout,partition


def layout():
    resource=dict(resource_id='q:0',tpu_name='test-q-1',project='vision-mix',zone='us-east5-b',accelerator='v6e-64')
    workers=[]
    for tile in range(16):
        i=(tile*7)%16;x=(tile%4)*2;y=(tile//4)*2
        workers.append(dict(worker=i,instance_name=f'test-w-{i}',address=f'10.0.0.{i+1}',
            boot_id=str(uuid.UUID(int=i+1)),coordinates=[[x+a,y+b,0] for a in (0,1) for b in (0,1)]))
    return make_layout(resource,workers)


def target(group=1):
    v=layout();return dict(v['resource'],partition=partition(v,group),experiment_id=policy.EXPERIMENTS[group])


def reports(v):
    return [dict(group=g,rank=i,physical_worker=w['worker'],boot_id=w['boot_id'],process_count=8,
                 device_count=32,local_device_count=4,sentinel_sum=8*(1000*(g+1))+28,rounds=3)
            for g,group in enumerate(v['groups']) for i,w in enumerate(group)]


@pytest.mark.parametrize('module',[rl,sft])
def test_transports_target_physical_worker_and_exact_boot(monkeypatch,module):
    resource=target();commands=[]
    monkeypatch.setattr(module.subprocess,'run',lambda args,**kw:commands.append(args) or SimpleNamespace(returncode=0,stdout='',stderr=''))
    if module is rl:module.ssh(resource,1,'true',20)
    else:module.gcloud({'resource':resource},1,'ssh','--command=true',timeout=20)
    w=resource['partition']['layout']['groups'][1][1]
    assert '--worker='+str(w['worker']) in commands[0]
    assert any(w['boot_id'] in item for item in commands[0])
    assert any('JOBMAN_TPU_LOGICAL_RANK=1' in item for item in commands[0])


def test_isolation_receipt_requires_both_independent_collectives():
    v=layout();rows=reports(v)
    assert policy.validate_isolation_receipt(v,rows)['status']=='COMPLETE'
    for key,value in [('device_count',64),('process_count',16),('local_device_count',8),('sentinel_sum',123),('rounds',1),('boot_id','changed')]:
        bad=copy.deepcopy(rows);bad[0][key]=value
        with pytest.raises(ValueError):policy.validate_isolation_receipt(v,bad)
    with pytest.raises(ValueError):policy.validate_isolation_receipt(v,rows[:-1])
    with pytest.raises(ValueError):policy.validate_isolation_receipt(v,rows[:15]+[rows[0]])


def test_exact_parent_endpoint_change_fails():
    resource=target();eps=[dict(ipAddress=f'10.0.0.{i+1}') for i in range(16)]
    result=rl.partition_node(resource,dict(acceleratorType='v6e-64',networkEndpoints=eps))
    assert len(result['networkEndpoints'])==8
    eps[rl.physical_worker(resource,0)]['ipAddress']='10.99.99.1'
    with pytest.raises(RuntimeError):rl.partition_node(resource,dict(acceleratorType='v6e-64',networkEndpoints=eps))


def test_whole_v6e64_is_not_a_32_chip_runtime():
    r=target();r.pop('partition')
    with pytest.raises(RuntimeError):rl.topology(r)


def test_asia_partition_keeps_fresh_checkpoints_in_asia():
    r=target();r['zone']='asia-northeast1-b';v=layout();v['resource']['zone']=r['zone'];r['partition']=partition(v,1)
    assert rl.topology(r)['worker_count']==8
    assert rl.regional_policy(r)['bucket']=='rebecca_asia_northeast1'


def test_inventory_resolves_each_experiment_to_only_its_group(tmp_path):
    db=SimpleNamespace(root=tmp_path);v=layout();proof=policy.validate_isolation_receipt(v,reports(v))
    raw=json.dumps(proof).encode();p=tmp_path/'proof.json';p.write_bytes(raw)
    path=policy.binding_path(db);path.parent.mkdir()
    path.write_text(json.dumps(dict(status='VALIDATED',layout=v,isolation_receipt=dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest()))))
    snapshot=dict(resources=[dict(resource_id='q:0',tpu_name='test-q-1',queue='q',accelerator='v6e-64',job_id='hold',job_status='RUNNING')],
        queues=[dict(name='q',project='vision-mix',zone='us-east5-b')],experiments=[dict(experiment_id=e,lifecycle='ACTIVE',jobs=[dict(job_id='hold',role='CAPACITY_REQUEST')]) for e in policy.EXPERIMENTS])
    a=policy.overlay_inventory(db,snapshot,{});b=policy.overlay_inventory(db,snapshot,{},experiment_id=policy.RLVR)
    assert a['q:0']['experiment_id']==policy.SFT and b['q:0']['experiment_id']==policy.RLVR
    assert set(rl.claim_placement(a['q:0'])['worker_ids']).isdisjoint(rl.claim_placement(b['q:0'])['worker_ids'])
    p.write_text('{}')
    with pytest.raises(RuntimeError):policy.overlay_inventory(db,snapshot,{})


def test_handoff_requires_checkpoint_and_never_cold_restarts(tmp_path,monkeypatch):
    import sft_recovery as recovery
    adapter=recovery.Adapter(SimpleNamespace(root=tmp_path))
    resource=target(0);resource.pop('partition');resource['accelerator']='v6e-32'
    run=dict(run_id='a'*32,state='RUNNING',resource_id='q:0')
    monkeypatch.setattr(adapter,'guard',lambda *a:None)
    monkeypatch.setattr(adapter,'cloud',lambda *a:dict(state='READY'))
    monkeypatch.setattr(adapter,'probe',lambda *a,**kw:dict(state='RUNNING',resource=resource,workers=[]))
    monkeypatch.setattr(adapter,'resume_from_probe',lambda *a,**kw:dict(mode='fresh',optimizer_step=0))
    with pytest.raises(recovery.Blocked,match='durable full-state checkpoint'):
        adapter.handoff_for_partition(resource,run,'b'*64)
    assert not (adapter.root/run['run_id']/'partition-handoff.json').exists()


def test_auxiliary_validation_does_not_become_training_history():
    rows=[dict(run_id='a',placement_json=json.dumps({'purpose':'hardware-validation'})),dict(run_id='b',placement_json=None)]
    assert policy.training_rows(SimpleNamespace(rows=lambda _:rows),policy.RLVR)==[rows[1]]


def test_handoff_stops_only_the_verified_owner_after_durable_receipt(tmp_path,monkeypatch):
    import sft_recovery as recovery
    adapter=recovery.Adapter(SimpleNamespace(root=tmp_path))
    resource=target(0);resource.pop('partition');resource['accelerator']='v6e-32'
    run=dict(run_id='a'*32,claim_token='a'*32,state='RUNNING',resource_id='q:0',tpu_name=resource['tpu_name'],zone=resource['zone'],created_at=0)
    workers=[dict(index=i,boot_id=str(uuid.UUID(int=i+1)),state='RUNNING',assigned_work_active=True) for i in range(8)]
    monkeypatch.setattr(adapter,'guard',lambda *a:None)
    monkeypatch.setattr(adapter,'cloud',lambda *a:dict(state='READY'))
    monkeypatch.setattr(adapter,'probe',lambda *a,**kw:dict(state='RUNNING',resource=resource,workers=workers))
    monkeypatch.setattr(adapter,'resume_from_probe',lambda *a,**kw:dict(mode='huggingface',optimizer_step=30))
    monkeypatch.setattr(adapter,'trusted_launcher',lambda :(Path('/tmp/launcher'),'f'*64))
    calls=[];monkeypatch.setattr(sft,'gcloud',lambda c,i,v,*a,**kw:calls.append((i,a[0])))
    result=adapter.handoff_for_partition(resource,run,'b'*64)
    assert result['optimizer_step']==30 and len(calls)==8
    for i,command in calls:
        assert 'jobman-sft-'+run['run_id']+'-'+str(i)+'.scope' in command
        assert workers[i]['boot_id'] in command
    assert (adapter.root/run['run_id']/'partition-handoff.json').is_file()


def test_policy_waits_for_capacity_without_cloud_calls(tmp_path,monkeypatch):
    from test_sft_recovery import make_database
    from jobman import board
    db=make_database(tmp_path,accelerator='v6e-64')
    p=db.root/'olmo-v6e64-partitions'/'policy.json';p.parent.mkdir();p.write_text('{"enabled":true}')
    monkeypatch.setattr(board,'load_registry',lambda _:None)
    monkeypatch.setattr(board,'build_snapshot',lambda *a:dict(resources=[],queues=[],experiments=[]))
    import subprocess
    monkeypatch.setattr(subprocess,'run',lambda *a,**kw:pytest.fail('No cloud call is allowed before a running capacity hold'))
    assert policy.tick(db,launch=True)[0]['status']=='WAIT_CAPACITY'


def test_activation_preserves_rlzero_scientific_parameters(tmp_path,monkeypatch):
    from test_sft_recovery import make_database
    from test_rlvr_recovery import complete_plan
    from test_rlzero_controller import recipe_config
    import build_rlvr_capsule as builder
    db=make_database(tmp_path,accelerator='v6e-64')
    plan_path,plan=complete_plan(tmp_path)
    plan.pop('production_validation');plan['requested_recipe']={'name':rl.RLZERO_NAME}
    plan['durability']={}
    plan['training_schedule'].update(scheduled_rows=64000,global_prompt_batch=32,optimizer_updates=2000,prompt_cap=2048)
    cfg=recipe_config();cfg.update(source_sha256='a'*64,worker_count=8,checkpoint_dir='gs://rebecca_east5/afterpretraining/rlvr/old')
    cfgpath=Path(plan['deployment']['config']['path']);cfgpath.write_bytes(rlvr_recovery.canonical(cfg))
    plan['deployment']['config']['sha256']=rlvr_recovery.sha(cfgpath.read_bytes())
    plan_path.write_bytes(rlvr_recovery.canonical(plan))
    monkeypatch.setattr(rlvr_recovery,'plan_path_for',lambda _:plan_path)
    monkeypatch.setattr(rlvr_recovery.common,'local',lambda p:Path(p).resolve())
    monkeypatch.setattr(builder,'capsule',lambda :b'new source capsule')
    v=layout();v['resource']['tpu_name']=db.resource('q:0')['tpu_name']
    proof=policy.validate_isolation_receipt(v,reports(v));raw=json.dumps(proof).encode();p=tmp_path/'isolation.json';p.write_bytes(raw)
    prepared=dict(layout=v,isolation_receipt=dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest()))
    assert policy.activate_binding(db,prepared)['status']=='BOUND'
    updated=json.loads(plan_path.read_text());newcfg=json.loads(Path(updated['deployment']['config']['path']).read_text())
    assert updated['accelerator']=='v6e-64' and newcfg['accelerator']=='v6e-32'
    assert newcfg['recipe']==cfg['recipe']
    assert updated['training_schedule']==plan['training_schedule']
    assert 'production_validation' not in updated
    assert policy.binding_path(db).is_file()


def test_resume_rejects_recipe_or_region_change(tmp_path,monkeypatch):
    from test_rlvr_recovery import complete_plan
    monkeypatch.setattr(rlvr_recovery.common,'local',lambda p:Path(p).resolve())
    _,producer=complete_plan(tmp_path);current=copy.deepcopy(producer)
    policy.compatible_resume_plan(current,producer)
    current['zone']='asia-northeast1-b'
    with pytest.raises(RuntimeError,match='regions'):policy.compatible_resume_plan(current,producer)
    current=copy.deepcopy(producer);current['training_schedule']['optimizer_updates']=1
    with pytest.raises(RuntimeError,match='training_schedule'):policy.compatible_resume_plan(current,producer)


def test_checkpoint_selection_preserves_actual_producer_plan(monkeypatch):
    adapter=rlvr_recovery.Adapter.__new__(rlvr_recovery.Adapter)
    monkeypatch.setattr(adapter,'total_steps',lambda :2000)
    commands=[]
    def ssh(resource,index,command):
        commands.append(command)
        return 'RLVR_RECOVERY='+json.dumps(dict(start_step=50,producer_plan_sha256='f'*64))
    monkeypatch.setattr(adapter,'ssh',ssh)
    pending=dict(previous_run_id='a'*32,last_trustworthy_progress=57,allowed_producer_run_ids=['a'*32],
                 producer_plan_sha256_by_run={'a'*32:'f'*64})
    selected=adapter.select_recovery_checkpoint({'zone':'us-east5-b'},pending,'gs://rebecca_east5/checkpoints','e'*64,'python')
    assert selected['producer_plan_sha256']=='f'*64
    assert 'producer_plan_sha256_by_run' in commands[0]


def test_stopped_predecessor_cannot_relaunch_while_other_handoff_is_pending(tmp_path):
    from test_sft_recovery import make_database
    from jobman.external import ExternalRuns
    db=make_database(tmp_path,accelerator='v6e-64');db.register_experiment_shards(policy.RLVR,['main'])
    run=ExternalRuns(db).claim(policy.RLVR,'main','q:0')
    root=db.root/'olmo-v6e64-partitions';root.mkdir();(root/'prepared.json').write_text('{}')
    intent=db.root/'rlvr-controller'/'runs'/run['run_id']/'partition-handoff.json';intent.parent.mkdir(parents=True);intent.write_text('{}')
    resources={'q:0':dict(experiment_id=policy.RLVR)}
    assert policy.overlay_inventory(db,{},resources,experiment_id=policy.RLVR)=={}
    assert len(ExternalRuns(db).rows(policy.RLVR))==1
