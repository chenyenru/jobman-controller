"""Interactive allocation authorization checks; all remote calls are mocked."""
from types import SimpleNamespace
import json
import pytest

import board_assignment_dispatch as dispatch
import sft_assignment_policy as policy


def fixture():
    identity = {'tpu_name': 'node', 'generation': 1}
    db = SimpleNamespace(resource_observation_identity=lambda rid: identity)
    snapshot = dict(queues=[dict(name='q', project='vision-mix', zone='us-east5-b')],
        resources=[dict(resource_id='q:0', queue='q', job_id='hold', job_status='RUNNING',
                        accelerator='v6e-8', region='us-east5', tpu_name='node')],
        experiments=[dict(experiment_id='e', lifecycle='ACTIVE', task_kind='training',
                          jobs=[dict(job_id='hold', role='CAPACITY_REQUEST')])])
    request = dict(request_id='request', assignments=[dict(resource_id='q:0', experiment_id='e', identity=identity)])
    kwargs = dict(snapshot=snapshot, runs=[], cloud=lambda r: {'cloud_state': 'READY'},
                  idle=lambda db, r: True, capability=lambda r: ('adapter', None))
    return db, request, kwargs


def test_positive_proof_allows_routing_only():
    db, request, kwargs = fixture()
    assert dispatch.validate_request(db, request, **kwargs)['q:0']['request_id'] == 'request'


@pytest.mark.parametrize('state', ['RUNNING', 'LAUNCHING', 'UNKNOWN'])
def test_any_owner_blocks_even_inference(state):
    db, request, kwargs = fixture()
    kwargs['runs'] = [dict(resource_id='q:0', experiment_id='other', state=state)]
    with pytest.raises(RuntimeError, match='never preempts'):
        dispatch.validate_request(db, request, **kwargs)


def test_no_duplicate_training_or_completed_work():
    db, request, kwargs = fixture()
    kwargs['runs'] = [dict(resource_id='other', experiment_id='e', state='UNKNOWN')]
    with pytest.raises(RuntimeError, match='logical training'):
        dispatch.validate_request(db, request, **kwargs)
    kwargs['runs'] = []
    kwargs['snapshot']['experiments'][0]['lifecycle'] = 'COMPLETED'
    with pytest.raises(RuntimeError, match='not active'):
        dispatch.validate_request(db, request, **kwargs)


@pytest.mark.parametrize('failure', ['identity', 'cloud', 'idle', 'adapter', 'hold'])
def test_unknown_and_unsupported_fail_closed(failure):
    db, request, kwargs = fixture()
    if failure == 'identity': request['assignments'][0]['identity'] = {'generation': 2}
    if failure == 'cloud': kwargs['cloud'] = lambda r: {'cloud_state': 'UNKNOWN'}
    if failure == 'idle': kwargs['idle'] = lambda db, r: False
    if failure == 'adapter': kwargs['capability'] = lambda r: (None, 'unsupported')
    if failure == 'hold': kwargs['snapshot']['resources'][0]['job_status'] = 'WAITING'
    with pytest.raises(RuntimeError): dispatch.validate_request(db, request, **kwargs)


def test_mapping_identity_and_newer_training_recovery_win(tmp_path):
    identity = {'generation': 1}
    db = SimpleNamespace(root=tmp_path, resource_observation_identity=lambda rid: identity)
    (tmp_path/'board-resource-assignments.json').write_text(json.dumps({'q:0': dict(identity=identity, experiment_id='inference', observed_at=1)}))
    (tmp_path/'training-takeover-assignments.json').write_text(json.dumps({'q:0': dict(identity=identity, experiment_id='training', observed_at=2)}))
    assert policy.effective_assignments(db)['q:0'] == 'training'
    identity['generation'] = 2
    assert 'q:0' not in policy.effective_assignments(db)


def test_observe_only_does_not_read_or_write_queue():
    assert dispatch.tick(None, launch=False) == []


def test_exact_request_filter_never_processes_other_pending(tmp_path, monkeypatch):
    from jobman.board_assignments import write_requests, read_requests
    db = SimpleNamespace(root=tmp_path)
    payload = {'version': 1, 'requests': [dict(request_id='other', status='PENDING')]}
    write_requests(tmp_path, payload)
    monkeypatch.setattr(dispatch, 'build_snapshot', lambda *a: pytest.fail('unrelated request processed'))
    assert dispatch.tick(db, launch=True, request_id='approved-exact-id') == []
    assert read_requests(tmp_path) == payload


def test_tick_waits_without_mapping_then_commits_and_acknowledges(tmp_path, monkeypatch):
    import fcntl
    from jobman.board_assignments import write_requests, read_requests
    import fleet_dispatch
    import shared_inference_controller
    db, request, kwargs = fixture()
    db.root = tmp_path
    request['status'] = 'PENDING'
    write_requests(tmp_path, {'version': 1, 'requests': [request]})
    monkeypatch.setattr(dispatch, 'build_snapshot', lambda *a: kwargs['snapshot'])
    monkeypatch.setattr(dispatch, 'load_registry', lambda *a: None)
    monkeypatch.setattr(dispatch, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: []))
    monkeypatch.setattr(fleet_dispatch, 'capability', lambda *a, **k: ('adapter', None))
    monkeypatch.setattr(shared_inference_controller, 'enabled', lambda db: True)
    dispatch.tick(db, launch=True, cloud=lambda r: {'cloud_state': 'UNKNOWN'}, idle=lambda *a: True)
    pending = read_requests(tmp_path)
    assert pending['requests'][0]['status'] == 'PENDING'
    assert not (tmp_path/dispatch.MAPPING).exists()
    assert dispatch.tick(db, launch=True, cloud=lambda r: pytest.fail('backoff skipped')) == []
    pending['requests'][0]['next_check_at'] = 0
    write_requests(tmp_path, pending)
    def idle_without_ui_lock(*args):
        with (tmp_path/'board-assignment-requests.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    dispatch.tick(db, launch=True, cloud=lambda r: {'cloud_state': 'READY'}, idle=idle_without_ui_lock)
    assert read_requests(tmp_path)['requests'][0]['status'] == 'APPLIED'
    pending['requests'][0]['next_check_at'] = 0
    write_requests(tmp_path, pending)  # simulate lost acknowledgement after commit
    dispatch.tick(db, launch=True, cloud=lambda r: pytest.fail('must not reprobe'))
    assert read_requests(tmp_path)['requests'][0]['status'] == 'APPLIED'


def test_rlvr_priority_overrides_older_sft_pool_and_interactive_routing(tmp_path):
    rid = 'refresh-failed-europe-v6e32-x1-20260905-r1:0'
    identity = {'generation': 1}
    db = SimpleNamespace(root=tmp_path, resource_observation_identity=lambda rid: identity)
    (tmp_path/'board-resource-assignments.json').write_text(json.dumps({
        rid: dict(identity=identity, experiment_id='old-rlvr', observed_at=9999999999)}))
    mapping = policy.effective_assignments(db)
    assert mapping[rid] == policy.RLVR_PRIORITY_ASSIGNMENTS[rid]
    assert all(mapping[r] == policy.OLMO_EXPERIMENT for r in policy.SFT_V6E32_RESOURCES
               if r not in policy.RLVR_PRIORITY_ASSIGNMENTS)


def test_absent_capacity_stays_pending():
    db, request, kwargs = fixture()
    kwargs['snapshot']['resources'][0]['job_status'] = None
    with pytest.raises(dispatch.WaitingVerification, match='capacity hold'):
        dispatch.validate_request(db, request, **kwargs)


def test_authorized_replica_handoff_overrides_historical_pool(tmp_path):
    identity = {'generation': 1}
    rid = 'refresh-extra-east5b-v6e32-x2-20260905-r1:0'
    db = SimpleNamespace(root=tmp_path, resource_observation_identity=lambda rid: identity)
    eid = 'olmo3-rlvr-replica-20260908-06'
    (tmp_path/'board-resource-assignments.json').write_text(json.dumps({rid: dict(identity=identity, experiment_id=eid, observed_at=1)}))
    assert policy.effective_assignments(db)[rid] == eid
    identity['generation'] = 2
    assert policy.effective_assignments(db)[rid] != eid
