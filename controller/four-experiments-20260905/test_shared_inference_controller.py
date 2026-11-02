"""Controller recovery invariants with synthetic exact-process evidence."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import shared_inference_controller as controller
from jobman.database import Database
from jobman.external import ExternalRuns


def test_stage_publishes_exact_live_owner_before_slow_or_failed_ledger_audit(tmp_path,monkeypatch,capsys):
    run=dict(run_id='b'*32,resource_id='q:0',tpu_name='test-tpu',zone='us-east5-b',experiment_id=controller.SPECS[20])
    resource=dict(run,accelerator='v6e-8')
    db=SimpleNamespace(root=tmp_path)
    directory=controller.control_root(db)/'runs'/run['run_id'];directory.mkdir(parents=True)
    path=directory/'run.json';path.write_text(json.dumps(dict(resource=resource,run=run)))
    monkeypatch.setattr(controller,'Database',lambda:db)
    def slow_failed_audit(database):
        journal=json.loads((directory/'stage-process.json').read_text())
        stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
        assert journal==dict(pid=os.getpid(),start_ticks=stat[19])
        observer=controller.Adapter.__new__(controller.Adapter)
        observer.run_dir=lambda *_:directory
        assert observer.stage_alive(run)
        assert 'validating-shared-ledger' in capsys.readouterr().out
        raise RuntimeError('ledger audit failed after ownership publication')
    original_adapter=controller.Adapter
    # Keep the real observer method available while replacing only construction.
    def constructing(database):
        monkeypatch.setattr(controller,'Adapter',original_adapter)
        return slow_failed_audit(database)
    monkeypatch.setattr(controller,'Adapter',constructing)
    with pytest.raises(RuntimeError,match='audit failed'):controller.stage(path)
    assert not (directory/'preparation-complete.json').exists()


def fixture(tmp_path, monkeypatch, *, workers=1):
    run = dict(run_id='a' * 32, claim_token='a' * 32, experiment_id=controller.SPECS[20],
               resource_id='q:0', tpu_name='test-tpu', zone='us-east5-b', state='RUNNING')
    resource = dict(resource_id='q:0', tpu_name='test-tpu', zone='us-east5-b', accelerator='v6e-8')
    if workers == 8:
        resource.update(zone='asia-northeast1-b', accelerator='v6e-32')
        run['zone'] = resource['zone']
    rows = [dict(worker_id=str(i), state='ACTIVE', completed=8,
        identity=dict(external_run_id=run['run_id'], resource_id='q:0', tpu_name='test-tpu',
                      zone=resource['zone'], worker_index=i, pid=100 + i,
                      pid_start_ticks='10', boot_id='boot')) for i in range(workers)]
    fences, calls = [], []

    def fence(worker_id, evidence):
        fences.append((worker_id, evidence))
        next(w for w in rows if w['worker_id'] == worker_id)['state'] = 'FENCED'

    adapter = controller.Adapter.__new__(controller.Adapter)
    adapter.db = SimpleNamespace(root=tmp_path)
    adapter.ledger = SimpleNamespace(worker_rows=lambda *_: rows, fence_worker=fence)
    adapter.run_dir = lambda *_: tmp_path
    adapter.stage_alive = lambda *_: False
    adapter.cloud = lambda *_: {'state': 'READY'}
    store = SimpleNamespace(observe=lambda token, state, **kw: calls.append((state, kw)), rows=lambda: [run])
    monkeypatch.setattr(controller, 'ExternalRuns', lambda *_: store)
    return adapter, resource, run, rows, fences, calls


def proof(worker, now, state):
    identity = worker['identity']
    present = state == 'PRESENT'
    return dict(observed_at=now, boot_id='boot',
        expected_processes=[{'identity': identity, 'state': state}],
        processes=[{'pid': identity['pid'], 'start_ticks': '10', 'kind': 'evaluator'}] if present else [],
        device_pids=[identity['pid']] if present else [], assigned_work_active=present,
        idle=state == 'ABSENT')


def test_two_exact_absences_fence_only_frozen_identity(tmp_path, monkeypatch):
    adapter, resource, run, rows, fences, calls = fixture(tmp_path, monkeypatch)
    for now in [100, 131]:
        adapter.probe = lambda *a, **kw: proof(rows[0], now, 'ABSENT')
        adapter.observe_run(resource, run)
    assert len(fences) == 1
    assert fences[0][1]['identity'] == rows[0]['identity']
    assert fences[0][1]['proven_absence'] is True
    assert calls[-1][0] == 'ABSENT'


@pytest.mark.parametrize('live_stage,registered',[(True,False),(False,False),(True,True)])
def test_only_live_stage_without_registered_workers_skips_remote_observations(tmp_path,monkeypatch,live_stage,registered):
    adapter,resource,run,rows,fences,calls=fixture(tmp_path,monkeypatch)
    if not registered:rows.clear()
    adapter.stage_alive=controller.Adapter.stage_alive.__get__(adapter)
    if live_stage:
        stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
        (tmp_path/'stage-process.json').write_text(json.dumps(dict(pid=os.getpid(),start_ticks=stat[19])))
    remote=[]
    skip=live_stage and not registered
    def cloud(*args,**kwargs):
        assert not skip,'unregistered live preparation must not query cloud'
        remote.append('cloud');return {'state':'READY'}
    def probe(*args,**kwargs):
        assert not skip,'unregistered live preparation must not SSH'
        remote.append('ssh')
        if registered:return proof(rows[0],100,'PRESENT')
        return dict(observed_at=100,processes=[],expected_processes=[],device_pids=[],idle=True)
    adapter.cloud=cloud;adapter.probe=probe
    result=adapter.observe_run(resource,run)
    assert fences==[]
    detail=json.loads(calls[-1][1]['detail'])
    if skip:
        assert remote==[] and result['state']==calls[-1][0]=='UNKNOWN'
        assert detail['phase']=='shared-worker-preparing' and detail['assigned_work_active'] is None
        assert detail['observation_scope']=='exact-local-stage-only'
        assert detail['cloud_observation']==detail['remote_observation']=='not-probed'
        assert not any(tmp_path.glob('absence-*.json'))
    else:
        assert remote==['cloud','ssh']
        assert result['state']==('RUNNING' if registered else 'ABSENT')


@pytest.mark.parametrize('unknown', ['permission', 'transport'])
def test_unknown_resets_absence_streak_and_never_steals_claim(tmp_path, monkeypatch, unknown):
    adapter, resource, run, rows, fences, calls = fixture(tmp_path, monkeypatch)
    adapter.probe = lambda *a, **kw: proof(rows[0], 100, 'ABSENT')
    adapter.observe_run(resource, run)
    def uncertain(*a, **kw):
        if unknown == 'transport':
            raise TimeoutError('SSH uncertain')
        return proof(rows[0], 5000, 'UNKNOWN')
    adapter.probe = uncertain
    adapter.observe_run(resource, run)
    assert calls[-1][0] == 'UNKNOWN'
    adapter.probe = lambda *a, **kw: proof(rows[0], 6000, 'ABSENT')
    adapter.observe_run(resource, run)
    assert fences == []
    saved = json.loads((tmp_path / 'absence-0.json').read_text())
    assert saved['first'] == 6000


def test_partial_multihost_loss_releases_lost_chunk_not_live_resource(tmp_path, monkeypatch):
    adapter, resource, run, rows, fences, calls = fixture(tmp_path, monkeypatch, workers=8)
    for now in [100, 131]:
        adapter.probe = lambda resource, index, *a, **kw: proof(rows[index], now, 'ABSENT' if index == 0 else 'PRESENT')
        adapter.observe_run(resource, run)
    assert [item[0] for item in fences] == ['0']
    assert calls[-1][0] == 'RUNNING'
    detail = json.loads(calls[-1][1]['detail'])
    assert detail['assigned_work_active'] is True
    assert detail['progress']['completed'] == 64
    assert len(detail['processes']) == 7


def test_outer_cloud_error_breaks_saved_absence_streak(tmp_path, monkeypatch):
    adapter, resource, run, rows, fences, calls = fixture(tmp_path, monkeypatch)
    adapter.db.experiment_states=lambda: {}
    (tmp_path / 'run.json').write_text(json.dumps({'resource': resource, 'run': run}))
    (tmp_path / 'absence-0.json').write_text(json.dumps({'first': 1, 'identity': rows[0]['identity']}))
    monkeypatch.setattr(controller, 'enabled', lambda *_: True)
    monkeypatch.setattr(controller, 'assignments', lambda *_: {})
    adapter.ledger.status = lambda *_: {'completed': 8, 'chunks': [], 'workers': []}
    def cloud(*_):
        raise TimeoutError('cloud API unavailable')
    adapter.cloud = cloud
    controller.tick(adapter.db, adapter=adapter)
    assert calls[-1][0] == 'UNKNOWN'
    assert 'first' not in json.loads((tmp_path / 'absence-0.json').read_text())
    assert fences == []


def test_completed_aggregate_accepts_sqlite_experiment_state_row(tmp_path,monkeypatch):
    db=Database(tmp_path)
    experiment=controller.SPECS[20]
    db.set_experiment_lifecycle(experiment,'COMPLETED')
    assert type(db.experiment_states()[experiment]).__name__=='Row'
    adapter=SimpleNamespace(db=db,run_dir=lambda *_:tmp_path,
        ledger=SimpleNamespace(worker_rows=lambda *_:[],status=lambda *_:{
            'completed':3840,'chunks':[],'workers':[]}))
    monkeypatch.setattr(controller,'SPECS',{20:experiment})
    monkeypatch.setattr(controller,'enabled',lambda *_:True)
    monkeypatch.setattr(controller,'assignments',lambda *_:{})
    monkeypatch.setattr(controller,'finalize_tick',lambda *a,**kw:[])

    assert controller.tick(db,adapter=adapter)==[]
    published=json.loads((tmp_path/'shared-inference-status.json').read_text())
    assert published['experiments'][experiment]['phase']=='completed'


def test_observation_race_with_confirmed_loss_does_not_abort_tick(tmp_path,monkeypatch):
    db=Database(tmp_path)
    db.register_queue(name='q',config_path='/q.yaml',config_hash='test',config_json=json.dumps({
        'tpu':{'zone':'us-east5-b','accelerator':'v6e-8'}}))
    db.ensure_resources('q',1,user='test')
    experiment=controller.SPECS[20]
    db.register_experiment_shards(experiment,['seed-0'])
    store=ExternalRuns(db)
    run=store.claim(experiment,'seed-0','q:0',now=100)
    resource=dict(resource_id=run['resource_id'],tpu_name=run['tpu_name'],zone=run['zone'],
                  accelerator='v6e-8',experiment_id=experiment,step=20)
    run_dir=tmp_path/'controller-run';run_dir.mkdir()
    (run_dir/'run.json').write_text(json.dumps({'resource':resource,'run':run}))

    adapter=controller.Adapter.__new__(controller.Adapter)
    adapter.db=db
    adapter.run_dir=lambda *_:run_dir
    adapter.ledger=SimpleNamespace(
        worker_rows=lambda *_:[],
        status=lambda *_:{'completed':0,'chunks':[],'workers':[]})
    def raced_observation(_resource,_run):
        # Another observer positively proves loss after tick selected this
        # active row but before its exception fallback records UNKNOWN.
        store.observe(run['claim_token'],'ABSENT',now=701)
        store.observe(run['claim_token'],'ABSENT',now=732)
        raise TimeoutError('original observer completed after the loss proof')
    adapter.observe_run=raced_observation

    monkeypatch.setattr(controller,'enabled',lambda *_:True)
    monkeypatch.setattr(controller,'assignments',lambda *_:{})
    monkeypatch.setattr(controller,'finalize_tick',lambda *a,**kw:[])
    diagnostics=controller.tick(db,adapter=adapter)

    assert store.rows(experiment)[0]['state']=='LOST'
    assert diagnostics==[dict(resource_id=run['resource_id'],tpu_name=run['tpu_name'],
        state='LOST',observed_at=diagnostics[0]['observed_at'],
        reason='original observer completed after the loss proof')]


@pytest.mark.parametrize(('concurrent_state','accepted'), [('READY',True),('PREEMPTED',False)])
def test_cloud_race_accepts_only_newer_same_identity_exact_state(
        tmp_path,monkeypatch,concurrent_state,accepted):
    db=Database(tmp_path)
    db.register_queue(name='q',config_path='/q.yaml',config_hash='test',config_json=json.dumps({
        'tpu':{'project':'vision-mix','zone':'us-east5-b','accelerator':'v6e-8'}}))
    db.ensure_resources('q',1,user='test')
    saved=db.resource('q:0')
    resource=dict(resource_id='q:0',tpu_name=saved['tpu_name'],zone='us-east5-b',accelerator='v6e-8')
    identity=dict(db.resource_observation_identity('q:0'))
    original=db.record_resource_observation

    def raced(resource_id,**observation):
        original(resource_id,vm_state=concurrent_state,queued_resource_state='UNKNOWN',
                 observed_at=101,expected_identity=identity)
        return original(resource_id,**observation)

    monkeypatch.setattr(db,'record_resource_observation',raced)
    monkeypatch.setattr(controller.time,'time',iter((100,102)).__next__)
    node=f"projects/vision-mix/locations/us-east5-b/nodes/{resource['tpu_name']}"
    response=SimpleNamespace(returncode=0,stderr='',stdout=json.dumps({
        'name':node,'acceleratorType':'v6e-8','state':'READY','networkEndpoints':[{}]}))
    monkeypatch.setattr(controller.subprocess,'run',lambda *a,**kw:response)
    adapter=controller.Adapter.__new__(controller.Adapter)
    adapter.db=db
    if accepted:
        assert adapter.cloud(resource)['state']=='READY'
        assert db.resource_observations()['q:0']['observed_at']==101
    else:
        with pytest.raises(RuntimeError,match='not an exact fresh match'):
            adapter.cloud(resource)
