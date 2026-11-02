"""Safety boundaries: no live cloud, service or worker calls."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import fleet_dispatch as fleet
import board_assignment_dispatch


@pytest.fixture(autouse=True)
def mock_interactive_dispatch(monkeypatch):
    # Fleet unit tests never consume real operator requests.
    monkeypatch.setattr(board_assignment_dispatch, 'tick', lambda db, launch: [])
    monkeypatch.setattr(fleet.auto_assignment, 'tick', lambda db, launch: [])
    monkeypatch.setattr(fleet.olmo_v6e64_partitions, 'tick', lambda db, launch: [])


def resource(**kw):
    value = dict(resource_id='q:0', tpu_name='rebecca-test', experiment_id=fleet.inference_recovery.SPECS[20]['id'],
                 zone='us-east5-b', project='vision-mix', accelerator='v6e-8', region='us-east5',
                 lifecycle='ACTIVE', capacity_hold=True, job_status='RUNNING')
    return dict(value, **kw)


def fake_database(root):
    return SimpleNamespace(root=root, resource_observation_identity=lambda rid: resource(),
                           record_resource_observation=lambda *a, **k: True)


def test_quota_permission_and_transport_failures_are_not_absence():
    for error in ['NOT_FOUND', 'permission denied', 'quota exceeded', 'connection reset']:
        obs = fleet.observe_cloud(resource(), run=lambda *a, **k: SimpleNamespace(returncode=1, stderr=error))
        assert obs['cloud_state'] == 'UNKNOWN'
    error = '(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND: projects/vision-mix/locations/us-east5-b/nodes/rebecca-test absent'
    obs = fleet.observe_cloud(resource(), run=lambda *a, **k: SimpleNamespace(returncode=1, stderr=error))
    assert obs['cloud_state'] == 'NOT_FOUND'
    wrong = error.replace('rebecca-test ', 'rebecca-test-other ')
    obs = fleet.observe_cloud(resource(), run=lambda *a, **k: SimpleNamespace(returncode=1, stderr=wrong))
    assert obs['cloud_state'] == 'UNKNOWN'


def test_cloud_identity_and_shape_must_match():
    value = {'name':'projects/vision-mix/locations/us-east5-b/nodes/rebecca-test', 'state':'READY', 'acceleratorType':'v6e-8'}
    def probe():
        return fleet.observe_cloud(resource(), run=lambda *a, **k: SimpleNamespace(returncode=0, stdout=json.dumps(value)))
    assert probe()['cloud_state'] == 'READY'
    value['acceleratorType'] = 'v6e-32'
    assert probe()['cloud_state'] == 'UNKNOWN'
    value['acceleratorType'] = 'v6e-8'
    value['name'] = 'projects/other/locations/us-east5-b/nodes/rebecca-test'
    assert probe()['cloud_state'] == 'UNKNOWN'


def test_stale_or_future_ready_is_never_eligible():
    for seen in [0, 1001]:
        row = fleet.classify(resource(), {'cloud_state':'READY', 'observed_at':seen}, [], now=1000)
        assert row['autostart_state'] == 'UNKNOWN'


def test_active_or_uncertain_owner_prevents_duplicate_launch():
    obs = {'cloud_state':'READY', 'observed_at':1000}
    for state in ['RUNNING', 'LAUNCHING', 'UNKNOWN']:
        run = dict(resource_id='q:1', tpu_name='other-tpu', experiment_id=resource()['experiment_id'],
                   shard_id='seed-0', state=state, run_id='a')
        assert fleet.classify(resource(), obs, [run], now=1000)['autostart_state'] == 'STANDBY'
        run.update(resource_id='q:0')
        assert fleet.classify(resource(), obs, [run], now=1000)['autostart_state'] == 'UNKNOWN'


def test_hf_capable_training_route_and_unvalidated_shapes_blocked():
    obs = {'cloud_state':'READY', 'observed_at':1000}
    target = resource(experiment_id=fleet.QWEN, region='asia-northeast1', zone='asia-northeast1-b', accelerator='v6e-32')
    # Capability is not authorization to launch: the adapter still verifies
    # a full production HF receipt, all workers and ownership before mutation.
    assert fleet.classify(target, obs, [], now=1000)['autostart_state'] == 'CHECKING_PREPARATION'
    run = dict(resource_id='other:0', tpu_name='other-tpu', experiment_id=fleet.QWEN,
               shard_id='geo3k-15epochs-seed0', state='UNKNOWN', run_id='a')
    assert fleet.classify(target, obs, [run], now=1000)['autostart_state'] == 'STANDBY'
    target.update(zone='europe-west4-a', region='europe-west4')
    assert fleet.classify(target, obs, [], now=1000)['autostart_state'] == 'BLOCKED_LOCALITY'
    target = resource(accelerator='v5p-8')
    assert fleet.classify(target, obs, [], now=1000)['autostart_state'] == 'BLOCKED_ADAPTER'

    target = resource(experiment_id=fleet.sft_recovery.GEMMA_EXPERIMENT, accelerator='v6e-8')
    assert fleet.classify(target, obs, [], now=1000)['adapter'] == 'posttraining98k-sft'
    target['accelerator'] = 'v5p-8'
    assert fleet.classify(target, obs, [], now=1000)['autostart_state'] == 'BLOCKED_ADAPTER'


def test_completion_and_capacity_hold_gate():
    obs = {'cloud_state':'READY', 'observed_at':1000}
    assert fleet.classify(resource(lifecycle='COMPLETED'), obs, [], now=1000)['autostart_state'] == 'COMPLETED'
    assert fleet.classify(resource(capacity_hold=False), obs, [], now=1000)['autostart_state'] == 'WAITING_CAPACITY_HOLD'


def test_asia_replica_owner_fences_spares_without_confusing_canonical(monkeypatch):
    monkeypatch.setattr(fleet, 'PAUSED_REPLICA_ADAPTERS', set())
    target = resource(region='asia-northeast1', zone='asia-northeast1-b', accelerator='v6e-32')
    obs = {'cloud_state': 'READY', 'observed_at': 1000}
    canonical = dict(resource_id='east5:0', tpu_name='canonical', experiment_id=target['experiment_id'],
                     shard_id='seed-0', state='RUNNING', run_id='a')
    row = fleet.classify(target, obs, [canonical], now=1000)
    assert row['adapter'] == 'olmo-asia-v6e32-replica'
    assert row['autostart_state'] == 'CHECKING_PREPARATION'
    replica = dict(canonical, resource_id='asia:1', shard_id='seed-0-asia-v6e32-replica', state='UNKNOWN')
    assert fleet.classify(target, obs, [canonical, replica], now=1000)['autostart_state'] == 'STANDBY'
    replica['state'] = 'SUCCEEDED'
    assert fleet.classify(target, obs, [canonical, replica], now=1000)['autostart_state'] == 'WORK_COMPLETE'


def test_replica_migration_gate_blocks_new_full_runs_but_preserves_existing_owner():
    target = resource(region='asia-northeast1', zone='asia-northeast1-b', accelerator='v6e-32')
    obs = {'cloud_state': 'READY', 'observed_at': 1000}
    assert fleet.classify(target, obs, [], now=1000)['autostart_state'] == 'BLOCKED_SHARED_SHARDS'
    owner = dict(resource_id=target['resource_id'], tpu_name=target['tpu_name'],
                 state='RUNNING', run_id='current')
    assert fleet.classify(target, obs, [owner], now=1000)['autostart_state'] == 'OWNED'


def test_replica_gate_disables_actual_launch_calls_but_keeps_training_recovery(monkeypatch):
    flags = []
    monkeypatch.setattr(fleet.training_takeover, 'tick', lambda db, launch: flags.append(('priority', launch)) or [])
    monkeypatch.setattr(fleet.rlvr_recovery, 'tick', lambda db, launch, **kwargs: flags.append(('rlvr', launch)) or [])
    monkeypatch.setattr(fleet.sft_recovery, 'tick', lambda db, launch: flags.append(('sft', launch)) or [])
    monkeypatch.setattr(fleet.gemma_aime24_k1, 'tick', lambda db, launch: flags.append(('aime', launch)) or [])
    monkeypatch.setattr(fleet.shared_inference_controller, 'enabled', lambda db:False)
    monkeypatch.setattr(fleet.shared_inference_controller, 'transitioning', lambda db:False)
    monkeypatch.setattr(fleet, 'ReportingInferenceAdapter', lambda db: SimpleNamespace(diagnostics=[]))
    monkeypatch.setattr(fleet.inference_recovery, 'tick', lambda *a, **k: None)
    def spec(name, path):
        return SimpleNamespace(name=name, loader=SimpleNamespace(exec_module=lambda module: None))
    monkeypatch.setattr(fleet.importlib.util, 'spec_from_file_location', spec)
    monkeypatch.setattr(fleet.importlib.util, 'module_from_spec', lambda spec:
        SimpleNamespace(tick=lambda db, launch: flags.append((spec.name, launch)) or []))
    results = fleet.run_adapters(SimpleNamespace(), True)
    assert all(row['state'] == 'OK' for row in results)
    assert len(flags) == 8
    assert all(not enabled for name, enabled in flags
               if 'geo3k-east5-v6e32' not in name and name not in {'rlvr', 'sft', 'aime', 'priority'})
    assert flags.index(('priority', True)) < flags.index(('sft', True))
    assert [enabled for name, enabled in flags if 'geo3k-east5-v6e32' in name] == [True]
    assert ('rlvr', True) in flags
    assert ('sft', True) in flags
    assert ('aime', True) in flags


@pytest.mark.parametrize('in_transition',[False,True])
def test_shared_cutover_removes_all_legacy_observers_and_preserves_training(monkeypatch,in_transition):
    flags=[]
    monkeypatch.setattr(fleet.training_takeover, 'tick', lambda db, launch: flags.append(('priority', launch)) or [])
    monkeypatch.setattr(fleet.rlvr_recovery, 'tick', lambda db, launch, **kwargs: flags.append(('rlvr', launch)) or [])
    monkeypatch.setattr(fleet.sft_recovery, 'tick', lambda db, launch: flags.append(('sft', launch)) or [])
    monkeypatch.setattr(fleet.gemma_aime24_k1, 'tick', lambda db, launch: flags.append(('aime', launch)) or [])
    monkeypatch.setattr(fleet.shared_inference_controller,'enabled',lambda db:not in_transition)
    monkeypatch.setattr(fleet.shared_inference_controller,'transitioning',lambda db:in_transition)
    monkeypatch.setattr(fleet.shared_inference_controller,'tick',lambda db,launch:flags.append(('shared',launch)) or [])
    def forbidden(*a,**kw):raise AssertionError('Legacy observer touched shared claim')
    monkeypatch.setattr(fleet,'ReportingInferenceAdapter',forbidden)
    def spec(name,path):
        assert 'geo3k-east5-v6e32' in str(path)
        return SimpleNamespace(name=name,loader=SimpleNamespace(exec_module=lambda m:None))
    monkeypatch.setattr(fleet.importlib.util,'spec_from_file_location',spec)
    monkeypatch.setattr(fleet.importlib.util,'module_from_spec',lambda spec:SimpleNamespace(tick=lambda db,launch:flags.append(('training',launch)) or []))
    assert all(row['state']=='OK' for row in fleet.run_adapters(SimpleNamespace(),True))
    assert flags.index(('priority',True)) < flags.index(('sft',True))
    if not in_transition:
        assert flags.index(('shared',False)) < flags.index(('priority',True)) < flags.index(('shared',True))
    assert sorted(flags)==([('aime',True),('priority',True),('rlvr',True),('rlvr',True),('sft',True),('training',True)] if in_transition else [('aime',True),('priority',True),('rlvr',True),('rlvr',True),('sft',True),('shared',False),('shared',True),('training',True)])


def test_shared_helpers_do_not_inherit_canonical_whole_run_lock():
    helper=resource(resource_id='qwen3vl-visualprobe-v4x5-track-20260902:0',zone='us-central2-b',region='us-central2',accelerator='v4-8',capacity_hold=False,job_status=None)
    canonical=dict(resource_id='canonical:0',tpu_name='canonical',experiment_id=helper['experiment_id'],shard_id='seed-0',state='RUNNING',run_id='old')
    result=fleet.classify(helper,{'cloud_state':'READY','observed_at':1000},[canonical],now=1000,shared=True)
    assert result['adapter']=='shared-olmo-inference'
    assert result['autostart_state']=='CHECKING_PREPARATION'
    canonical.update(resource_id=helper['resource_id'],tpu_name=helper['tpu_name'])
    assert fleet.classify(helper,{'cloud_state':'READY','observed_at':1000},[canonical],now=1000,shared=True)['autostart_state']=='OWNED'


def test_mixed_queue_hold_follows_slot_assignment_not_historical_experiment_link():
    slot = resource(queue='q', job_id='hold')
    snapshot = {'queues': [{'name': 'q', 'zone': slot['zone'], 'project': 'vision-mix'}],
                'experiments': [
                    {'experiment_id': fleet.QWEN, 'lifecycle': 'ACTIVE', 'assigned_resources': [],
                     'jobs': [{'job_id': 'hold', 'role': 'CAPACITY_REQUEST'}]},
                    {'experiment_id': slot['experiment_id'], 'lifecycle': 'ACTIVE',
                     'assigned_resources': [slot], 'jobs': []}]}
    assigned = fleet.assigned_inventory(snapshot)[0]
    assert assigned['capacity_hold'] is True
    assert assigned['experiment_id'] == slot['experiment_id']
    snapshot['experiments'][0]['jobs'][0]['role'] = 'WORKLOAD'
    assert fleet.assigned_inventory(snapshot)[0]['capacity_hold'] is False


def test_dry_run_never_invokes_workload_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(fleet, 'load_registry', lambda p: None)
    monkeypatch.setattr(fleet, 'build_snapshot', lambda *a: {})
    monkeypatch.setattr(fleet, 'assigned_inventory', lambda s, **kw: [resource()])
    monkeypatch.setattr(fleet, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: []))
    reports = []
    monkeypatch.setattr(fleet, 'publish', lambda db, report: reports.append(report))
    def forbidden(*a):
        raise AssertionError('dry run entered workload controller')
    report = fleet.cycle(fake_database(tmp_path), dry_run=True, adapters=forbidden,
                         cloud=lambda r: {'cloud_state':'READY','observed_at':fleet.time.time()})
    assert report['mode'] == 'dry-run' and reports == [report]


@pytest.mark.parametrize('name,seen,expected', [('old-tpu',1000,'CHECKING_PREPARATION'),
    ('rebecca-test',None,'CHECKING_PREPARATION'),
    ('rebecca-test',100,'CHECKING_PREPARATION'), ('rebecca-test',1000,'BLOCKED_RUNTIME')])
def test_adapter_diagnostics_cannot_freshen_old_identity_or_observation(tmp_path,monkeypatch,name,seen,expected):
    monkeypatch.setattr(fleet.time,'time',lambda:1000)
    monkeypatch.setattr(fleet,'load_registry',lambda p:None)
    monkeypatch.setattr(fleet,'build_snapshot',lambda *a:{})
    monkeypatch.setattr(fleet,'assigned_inventory',lambda s,**kw:[resource()])
    monkeypatch.setattr(fleet,'ExternalRuns',lambda db:SimpleNamespace(rows=lambda:[]))
    monkeypatch.setattr(fleet,'publish',lambda *a:None)
    actions=[{'adapter':'olmo-canonical-v6e8','observed_at':1000,'state':'OK',
              'diagnostics':[{'resource_id':'q:0','tpu_name':name,'observed_at':seen,
                              'state':'BLOCKED_RUNTIME','reason':'mismatch'}]}]
    report=fleet.cycle(fake_database(tmp_path),adapters=lambda *a:actions,
                       cloud=lambda r:{'cloud_state':'READY','observed_at':1000})
    assert report['resources'][0]['autostart_state']==expected


def test_independent_adapters_run_concurrently_and_isolate_failure():
    barrier=threading.Barrier(4,timeout=5)
    def operation(fail=False):
        barrier.wait()
        if fail:raise RuntimeError('one adapter unavailable')
        return [{'state':'observed'}]
    rows=fleet.execute_adapters([('a',operation),('b',lambda:operation(True)),('c',operation),('d',operation)])
    assert [r['state'] for r in rows]==['OK','ERROR','OK','OK']
    assert rows[1]['error']=='one adapter unavailable'


def test_inventory_overlaps_workload_probes_and_rechecks_slot_identity(tmp_path,monkeypatch):
    barrier=threading.Barrier(2,timeout=5)
    changed=threading.Event()
    monkeypatch.setattr(fleet,'load_registry',lambda p:None)
    monkeypatch.setattr(fleet,'build_snapshot',lambda *a:{})
    monkeypatch.setattr(fleet,'assigned_inventory',lambda s,**kw:[resource(tpu_name='replacement' if changed.is_set() else 'rebecca-test')])
    monkeypatch.setattr(fleet,'ExternalRuns',lambda db:SimpleNamespace(rows=lambda:[]))
    monkeypatch.setattr(fleet,'publish',lambda *a:None)
    def adapters(*args):
        barrier.wait()
        changed.set()
        return []
    def cloud(target):
        assert target['tpu_name']=='rebecca-test'
        barrier.wait()
        return {'cloud_state':'READY','observed_at':fleet.time.time()}
    report=fleet.cycle(fake_database(tmp_path),adapters=adapters,cloud=cloud)
    row=report['resources'][0]
    assert row['tpu_name']=='replacement'
    assert row['cloud_state']==row['autostart_state']=='UNKNOWN'
    assert 'identity changed' in row['reason']


def test_finished_grant_is_published_before_slow_probe_and_adapter(tmp_path, monkeypatch):
    from jobman.database import Database
    db = Database(tmp_path)
    db.register_queue(name='q', config_path='/q.yaml', config_hash='a',
        config_json=json.dumps({'tpu': {'project': 'vision-mix', 'zone': 'us-east5-b', 'accelerator': 'v6e-8'}}))
    db.ensure_resources('q', 2, user='test')
    targets = [resource(resource_id=row['id'], tpu_name=row['tpu_name']) for row in db.resources('q')]
    monkeypatch.setattr(fleet, 'load_registry', lambda p: None)
    monkeypatch.setattr(fleet, 'build_snapshot', lambda *a: {})
    monkeypatch.setattr(fleet, 'assigned_inventory', lambda s, **kw: targets)
    monkeypatch.setattr(fleet, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: []))
    monkeypatch.setattr(fleet, 'publish', lambda *a: None)
    from concurrent.futures import ThreadPoolExecutor
    release = threading.Event()
    recorded = threading.Event()
    original = db.record_resource_observation
    def save(*a, **kw):
        result = original(*a, **kw)
        if a[0] == 'q:1': recorded.set()
        return result
    monkeypatch.setattr(db, 'record_resource_observation', save)
    seen = fleet.time.time() - 3
    def cloud(target):
        if target['resource_id'] == 'q:0': assert release.wait(5)
        return {'cloud_state': 'READY', 'observed_at': seen}
    def adapters(*args):
        assert release.wait(5)
        return []
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(fleet.cycle, db, cloud=cloud, adapters=adapters)
        try:
            assert recorded.wait(5)
            assert not pending.done()
            row = db.resource_observations()['q:1']
            assert row['vm_state'] == 'READY' and row['observed_at'] == seen
            assert row['queued_resource_state'] == 'UNKNOWN'
        finally:
            release.set()
        pending.result(5)


def test_probe_error_invalidates_ready_without_claiming_workload():
    captured = []
    db = fake_database(Path('/unused'))
    db.record_resource_observation = lambda *a, **kw: captured.append(kw)
    observation = fleet.observe_and_record(db, resource(),
        lambda r: {'cloud_state': 'READY', 'observed_at': 123, 'error': 'permission denied'})
    assert observation['cloud_state'] == captured[0]['vm_state'] == 'UNKNOWN'
    assert captured[0]['observed_at'] == 123
    assert captured[0]['error'] == 'permission denied'


def test_rejected_identity_cas_cannot_report_ready_but_newer_same_identity_can():
    db = fake_database(Path('/unused'))
    db.record_resource_observation = lambda *a, **kw: False
    original = resource(generation=0, config_hash='a')
    for changed in [dict(original, generation=1), dict(original, config_hash='b')]:
        identities = iter([original, changed])
        db.resource_observation_identity = lambda rid: next(identities)
        result = fleet.observe_and_record(db, resource(),
            lambda r: {'cloud_state': 'READY', 'observed_at': 100})
        assert result['cloud_state'] == 'UNKNOWN'
        assert result['observed_at'] == 100
    db.resource_observation_identity = lambda rid: original
    result = fleet.observe_and_record(db, resource(),
        lambda r: {'cloud_state': 'READY', 'observed_at': 100})
    assert result['cloud_state'] == 'READY'


def test_cycle_rechecks_same_name_generation_after_probe_was_accepted(tmp_path, monkeypatch):
    db = fake_database(tmp_path)
    identity = resource(generation=0, config_hash='a')
    db.resource_observation_identity = lambda rid: dict(identity)
    accepted = threading.Event()
    def record(*a, **kw):
        accepted.set()
        return True
    db.record_resource_observation = record
    def adapters(*args):
        assert accepted.wait(5)
        identity['generation'] = 1
        return []
    monkeypatch.setattr(fleet, 'load_registry', lambda p: None)
    monkeypatch.setattr(fleet, 'build_snapshot', lambda *a: {})
    monkeypatch.setattr(fleet, 'assigned_inventory', lambda s, **kw: [resource()])
    monkeypatch.setattr(fleet, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: []))
    monkeypatch.setattr(fleet, 'publish', lambda *a: None)
    report = fleet.cycle(db, adapters=adapters,
        cloud=lambda r: {'cloud_state': 'READY', 'observed_at': fleet.time.time()})
    assert report['resources'][0]['cloud_state'] == 'UNKNOWN'
