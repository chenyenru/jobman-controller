"""Regional admission and surviving-installer fencing, without cloud actions."""
import json
import ast
import contextlib
import os
from pathlib import Path
import selectors
import subprocess
import sys
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

import shared_inference_controller as controller
import shared_inference_worker as worker


@pytest.mark.parametrize('zone',['us-east5-b','europe-west4-a','asia-northeast1-b'])
def test_v6e32_uses_eight_independent_four_chip_workers(zone):
    shape=controller.topology(dict(zone=zone,accelerator='v6e-32'))
    assert shape==dict(workers=8,chips=4,family='vfio',prior=str(controller.common.PRIOR))
    assert zone in worker.CAPSULE_ZONES


@pytest.mark.parametrize('zone,accelerator',[('europe-west4-b','v6e-32'),('europe-west4-a','v6e-64'),('us-east5-c','v6e-32')])
def test_unknown_region_or_topology_is_not_admitted(zone,accelerator):
    with pytest.raises(ValueError):controller.topology(dict(zone=zone,accelerator=accelerator))


def test_preparation_lock_survives_controller_timeout_until_remote_owner_exits(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'legacy_preparation_actors',lambda:[])
    path=tmp_path/'runtime.lock'
    code='''
import sys
import shared_inference_worker as w
w.legacy_preparation_actors=lambda:[]
with w.runtime_preparation_guard(sys.argv[1]):
 print('LOCKED',flush=True)
 sys.stdin.readline()
'''
    child=subprocess.Popen([sys.executable,'-c',code,str(path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,text=True,env=dict(os.environ,PYTHONPATH=str(Path(worker.__file__).parent)))
    try:
        selector=selectors.DefaultSelector();selector.register(child.stdout,selectors.EVENT_READ)
        assert selector.select(timeout=5),'test lock owner did not initialize'
        assert child.stdout.readline().strip()=='LOCKED'
        # Losing/timing out the controller operation does not release a lock
        # held by a still-running producer-side process.
        with pytest.raises(TimeoutError):raise TimeoutError('controller SSH timed out')
        with pytest.raises(RuntimeError,match='still owns this worker'):
            with worker.runtime_preparation_guard(path):pytest.fail('duplicate installer admitted')
    finally:
        child.communicate(input='release\n',timeout=5)
    assert child.returncode==0
    with worker.runtime_preparation_guard(path):pass


def test_prelock_installer_and_unknown_proc_access_fail_closed(tmp_path,monkeypatch):
    scan=worker.legacy_preparation_actors
    proc=tmp_path/'proc';proc.mkdir()
    process=proc/str(os.getpid()+100000);process.mkdir()
    (process/'stat').write_text('123 (python3) '+' '.join(['S']+['0']*18+['99']))
    (process/'cmdline').write_bytes(b'python3\0-c\0from inference_runtime import install; install(archive, checksum)\0')
    actors=worker.legacy_preparation_actors(proc)
    assert len(actors)==1 and actors[0]['kind']=='legacy-runtime-installer'
    monkeypatch.setattr(worker,'legacy_preparation_actors',lambda:actors)
    with pytest.raises(RuntimeError,match='pre-lock preparation actors'):
        with worker.runtime_preparation_guard(tmp_path/'runtime.lock'):pytest.fail('old installer overlap')
    original=Path.read_bytes
    def denied(path):
        if path==process/'cmdline':raise PermissionError('kernel denied process inspection')
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',denied)
    with pytest.raises(RuntimeError,match='ownership is unknown'):scan(proc)


def test_legacy_timeout_requires_reconciliation_even_when_no_tpu_owner(tmp_path):
    root=tmp_path/'controller';run=root/'runs'/'prior';run.mkdir(parents=True)
    resource=dict(tpu_name='spare-v6e32',zone='us-east5-b')
    (run/'run.json').write_text(json.dumps(dict(resource=resource)))
    (run/'stage.log').write_text(json.dumps(dict(worker_index=0,error='inference_runtime install command timed out after 900 seconds'))+'\n')
    with pytest.raises(RuntimeError,match='explicit reconciliation'):
        controller.require_no_ambiguous_legacy_install(root,resource,0)
    # A different new spare and a different worker index are not fenced by
    # another physical worker's historical installation failure.
    controller.require_no_ambiguous_legacy_install(root,dict(resource,tpu_name='new-spare'),0)
    controller.require_no_ambiguous_legacy_install(root,resource,1)


@pytest.mark.parametrize('failure',[None,'nested-mount'])
def test_generated_prefetch_checks_mounts_before_downloader(tmp_path,monkeypatch,failure):
    tree=ast.parse(Path(controller.__file__).read_text())
    assignment=next(node for node in ast.walk(tree) if isinstance(node,ast.Assign)
                    and any(isinstance(target,ast.Name) and target.id=='prefetch_code' for target in node.targets))
    env=dict(source=str(tmp_path),shape=dict(family='vfio',chips=4),model_root=str(tmp_path/'models'),
             prefetch=['python','prefetch_model.py','--root',str(tmp_path/'models')])
    code=eval(compile(ast.Expression(assignment.value),'<actual-prefetch-wrapper>','eval'),env)
    events=[]
    @contextlib.contextmanager
    def guard():
        events.append('lock')
        try:yield
        finally:events.append('unlock')
    def mount(path):
        events.append('mount')
        if failure:raise RuntimeError('nested object mount')
    monkeypatch.setattr(worker,'runtime_preparation_guard',guard)
    monkeypatch.setattr(worker,'require_device_idle',lambda *_:events.append('idle'))
    monkeypatch.setattr(worker,'local',lambda path:events.append('local') or Path(path))
    import inference_runtime
    import runpy
    monkeypatch.setattr(inference_runtime,'mount_guard',mount)
    monkeypatch.setattr(runpy,'run_path',lambda *a,**kw:events.append('download'))
    monkeypatch.setattr(sys,'path',list(sys.path))
    monkeypatch.setattr(sys,'argv',list(sys.argv))
    if failure:
        with pytest.raises(RuntimeError,match='nested object mount'):exec(code,{})
        assert events==['lock','idle','local','mount','unlock']
    else:
        exec(code,{})
        assert events==['lock','idle','local','mount','download','unlock']


@pytest.mark.parametrize('cloud_state',['READY','NOT_FOUND'])
@pytest.mark.parametrize('race',['none','replacement','newer-observation'])
def test_cloud_observation_is_bound_before_io(tmp_path,monkeypatch,cloud_state,race):
    db=controller.Database(tmp_path)
    db.register_queue(name='q',config_path='/q.yaml',config_hash='original',config_json=json.dumps(
        dict(tpu=dict(project='vision-mix',zone='europe-west4-a',accelerator='v6e-32'))))
    db.ensure_resources('q',1,user='test')
    identity=db.resource_observation_identity('q:0')
    resource=dict(resource_id='q:0',**{key:identity[key] for key in ('tpu_name','zone','accelerator')})
    adapter=controller.Adapter.__new__(controller.Adapter);adapter.db=db
    node=f'projects/vision-mix/locations/{resource["zone"]}/nodes/{resource["tpu_name"]}'
    def describe(*args,**kwargs):
        if race=='replacement':
            with db.transaction() as connection:
                connection.execute("UPDATE resources SET generation=generation+1 WHERE id='q:0'")
        elif race=='newer-observation':
            assert db.record_resource_observation('q:0',vm_state='STOPPED',queued_resource_state='UNKNOWN',
                observed_at=controller.time.time()+60,expected_identity=identity)
        return SimpleNamespace(returncode=int(cloud_state=='NOT_FOUND'),
            stderr=f'(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND: {node}',
            stdout=json.dumps(dict(name=node,state='READY',acceleratorType='v6e-32',networkEndpoints=[{}]*8)))
    monkeypatch.setattr(controller.subprocess,'run',describe)
    if race=='none':
        assert adapter.cloud(resource)['state']==cloud_state
        observation=db.resource_observations()['q:0']
        assert observation['vm_state']==cloud_state
        assert json.loads(observation['identity_json'])==identity
    else:
        with pytest.raises(RuntimeError,match='observation rejected'):adapter.cloud(resource)
        rows=db.resource_observations()
        if race=='replacement':assert rows=={}
        else:assert rows['q:0']['vm_state']=='STOPPED'


def test_parallel_host_preparation_serializes_same_resource_probes(tmp_path,monkeypatch):
    db=controller.Database(tmp_path)
    db.register_queue(name='q',config_path='/q.yaml',config_hash='original',config_json=json.dumps(
        dict(tpu=dict(project='vision-mix',zone='europe-west4-a',accelerator='v6e-32'))))
    db.ensure_resources('q',1,user='test')
    identity=db.resource_observation_identity('q:0')
    resource=dict(resource_id='q:0',**{key:identity[key] for key in ('tpu_name','zone','accelerator')})
    adapter=controller.Adapter.__new__(controller.Adapter);adapter.db=db
    entered=threading.Event();release=threading.Event();second_called=threading.Event()
    count=0
    def describe(*args,**kwargs):
        nonlocal count
        count+=1
        if count==1:
            entered.set()
            assert release.wait(5)
        else:second_called.set()
        return SimpleNamespace(returncode=0,stderr='',stdout=json.dumps(dict(
            name=f'projects/vision-mix/locations/{resource["zone"]}/nodes/{resource["tpu_name"]}',
            state='READY',acceleratorType='v6e-32',networkEndpoints=[{}]*8)))
    monkeypatch.setattr(controller.subprocess,'run',describe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(adapter.cloud,resource)
        assert entered.wait(5)
        second=pool.submit(adapter.cloud,resource)
        try:assert not second_called.wait(.1),'second host queried cloud before first persisted evidence'
        finally:release.set()
        assert first.result(timeout=5)['state']==second.result(timeout=5)['state']=='READY'
    assert count==2 and db.resource_observations()['q:0']['vm_state']=='READY'
