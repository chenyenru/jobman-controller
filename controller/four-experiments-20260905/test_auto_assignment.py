"""Surplus routing tests: temporary state only; no cloud or worker operations."""
import json
from types import SimpleNamespace

import pytest

import auto_assignment as auto
import fleet_dispatch as fleet
import shared_inference_controller as shared
import sft_assignment_policy as policy


def setup(kinds=('training', 'inference'), count=3):
    resources = [dict(resource_id=f'q:{i}', queue='q', tpu_name=f'node-{i}',
                      region='us-east5', accelerator='v6e-8', job_id='hold',
                      job_status='RUNNING', vm_state='READY', cloud_freshness='fresh')
                 for i in range(count)]
    experiments = [dict(experiment_id=eid, lifecycle='ACTIVE', task_kind=kind,
                        jobs=[dict(job_id='hold', role='CAPACITY_REQUEST')],
                        assigned_resources=resources if i == 0 else [])
                   for i, (eid, kind) in enumerate(zip(('donor', 'a', 'b', 'c'), kinds))]
    return dict(resources=resources, experiments=experiments,
                queues=[dict(name='q', zone='us-east5-b', project='vision-mix')])


def compatible(resource, eid):
    return True


def run(snapshot, runs=(), **kwargs):
    return auto.plan(snapshot, {}, runs, compatible, **kwargs)


@pytest.mark.parametrize('kind', ['training', 'inference'])
def test_idle_surplus_covers_each_waiting_experiment_once(kind):
    snapshot = setup((kind, 'training', 'inference', 'inference'))
    result = run(snapshot)
    assert len(result) == 2  # Retain one, allocate one each to two recipients.
    assert len({r['resource_id'] for r in result}) == 2
    assert len({r['experiment_id'] for r in result}) == 2
    routing = {r['resource_id']: r['experiment_id'] for r in result}
    assert auto.plan(snapshot, routing, [], compatible) == []


def test_residual_matching_does_not_strand_constrained_experiment():
    snapshot = setup(('training', 'inference', 'inference'))
    def supports(resource, eid):
        return eid == 'donor' or resource['resource_id'] == 'q:0' or (
            eid == 'a' and resource['resource_id'] == 'q:1')
    result = auto.plan(snapshot, {}, [], supports)
    assert {(r['resource_id'], r['experiment_id']) for r in result} == {('q:0', 'b'), ('q:1', 'a')}


@pytest.mark.parametrize('state', ['RUNNING', 'LAUNCHING', 'UNKNOWN'])
def test_protect_active_or_uncertain_owners_and_pending_training(state):
    snapshot = setup()
    owners = [dict(resource_id='q:0', experiment_id='donor', state=state)]
    assert all(r['resource_id'] != 'q:0' for r in run(snapshot, owners))
    owners.append(dict(resource_id='elsewhere', experiment_id='a', state=state))
    assert run(snapshot, owners) == []


@pytest.mark.parametrize('change', [dict(cloud_freshness='stale'), dict(vm_state='UNKNOWN'),
    dict(vm_state='STOPPED'), dict(cloud_error='SSH failed')])
def test_unavailable_capacity_does_not_count_as_retained_allocation(change):
    snapshot = setup(count=2)
    snapshot['resources'][1].update(change)
    assert run(snapshot) == []


def test_missing_or_unknown_native_ownership_is_not_idle():
    snapshot = setup()
    snapshot['experiments'][0]['jobs'].append(dict(job_id='hold', role='WORKLOAD'))
    assert run(snapshot) == []
    snapshot = setup()
    snapshot['experiments'][1]['jobs'].append(dict(job_id='native', role='WORKLOAD', status='QUEUED'))
    assert run(snapshot) == []


def test_completed_incompatible_and_protected_targets_are_skipped():
    snapshot = setup()
    snapshot['experiments'][1]['lifecycle'] = 'COMPLETED'
    assert run(snapshot) == []
    snapshot['experiments'][1]['lifecycle'] = 'ACTIVE'
    assert auto.plan(snapshot, {}, [], lambda r, e: e == 'donor') == []
    assert run(snapshot, protected={'q:0', 'q:1', 'q:2'}) == []
    assert run(snapshot, recipients=set()) == []


def test_one_resource_is_not_taken_from_donor():
    assert run(setup(count=1)) == []


def test_unavailable_recipient_allocation_does_not_hide_starvation():
    snapshot = setup()
    missing = dict(snapshot['resources'][0], resource_id='q:gone', vm_state='NOT_FOUND')
    snapshot['resources'].append(missing)
    snapshot['experiments'][1]['assigned_resources'] = [missing]
    assert len(run(snapshot)) == 1


def integration(tmp_path, monkeypatch):
    snapshot = setup()
    identities = {r['resource_id']: {'tpu_name': r['tpu_name'], 'generation': 1}
                  for r in snapshot['resources']}
    db = SimpleNamespace(root=tmp_path, resource_observation_identity=lambda rid: identities.get(rid))
    configs = [SimpleNamespace(id=e['experiment_id'], allowed_regions=['us-east5'],
                              compatible_accelerators=['v6e-8']) for e in snapshot['experiments']]
    runs = []
    monkeypatch.setattr(auto, 'load_registry', lambda *a: SimpleNamespace(experiments=configs))
    monkeypatch.setattr(auto, 'build_snapshot', lambda *a: snapshot)
    monkeypatch.setattr(auto, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: list(runs)))
    monkeypatch.setattr(shared, 'enabled', lambda db: True)
    monkeypatch.setattr(shared, 'SPECS', {20: 'a'})
    monkeypatch.setattr(fleet, 'capability', lambda *a, **k: ('adapter', None))
    return db, snapshot, runs, identities


def test_commit_is_identity_bound_persistent_and_does_not_churn(tmp_path, monkeypatch):
    db, snapshot, runs, identities = integration(tmp_path, monkeypatch)
    rows = auto.tick(db, launch=True, cloud=lambda r: {'cloud_state': 'READY'}, idle=lambda *a: True)
    assert [r['status'] for r in rows] == ['REALLOCATED']
    mapping = json.loads((tmp_path/auto.MAPPING).read_text())
    assert len(mapping) == 1
    rid = next(iter(mapping))
    assert policy.effective_assignments(db)[rid] == 'a'
    assert auto.tick(db, launch=True, cloud=lambda r: pytest.fail('duplicate probe')) == []
    identities[rid] = dict(identities[rid], generation=2)
    assert rid not in policy.effective_assignments(db)


@pytest.mark.parametrize('failure', ['cloud', 'idle', 'identity', 'claim', 'completed', 'manual'])
def test_uncertainty_or_changed_demand_never_commits(tmp_path, monkeypatch, failure):
    db, snapshot, runs, identities = integration(tmp_path, monkeypatch)
    def idle(db, resource):
        if failure == 'identity': identities[resource['resource_id']] = {'generation': 2}
        if failure == 'claim': runs.append(dict(resource_id=resource['resource_id'], experiment_id='a', state='UNKNOWN'))
        if failure == 'completed': snapshot['experiments'][1]['lifecycle'] = 'COMPLETED'
        if failure == 'manual':
            from jobman.board_assignments import write_requests
            write_requests(tmp_path, dict(version=1, requests=[dict(status='PENDING', assignments=[
                dict(resource_id='q:1', experiment_id='a')])]))
        return failure != 'idle'
    rows = auto.tick(db, launch=True,
                     cloud=lambda r: {'cloud_state': 'UNKNOWN' if failure == 'cloud' else 'READY'}, idle=idle)
    assert rows and all(r['status'] == 'BLOCKED_REALLOCATION' for r in rows)
    assert not (tmp_path/auto.MAPPING).exists()


def test_failed_idle_proof_does_not_consume_surplus_quota(tmp_path, monkeypatch):
    db, snapshot, runs, identities = integration(tmp_path, monkeypatch)
    rows = auto.tick(db, launch=True, cloud=lambda r: {'cloud_state': 'READY'},
                     idle=lambda db, r: r['resource_id'] != 'q:0')
    assert [r['status'] for r in rows] == ['BLOCKED_REALLOCATION', 'REALLOCATED']
    assert policy.effective_assignments(db)['q:1'] == 'a'


def test_observe_only_has_no_side_effects():
    assert auto.tick(None) == []


def test_shared_inference_accepts_dynamic_resource_outside_yaml(tmp_path, monkeypatch):
    db, snapshot, runs, identities = integration(tmp_path, monkeypatch)
    auto.tick(db, launch=True, cloud=lambda r: {'cloud_state': 'READY'}, idle=lambda *a: True)
    monkeypatch.setattr(shared, 'load_registry', lambda *a: None)
    monkeypatch.setattr(shared, 'build_snapshot', lambda *a: snapshot)
    monkeypatch.setattr(shared, 'borrowed_spares', lambda *a: {})
    # Real board resources carry queue-derived zone/project in their row.
    for r in snapshot['resources']: r.update(zone='us-east5-b', project='vision-mix')
    assert shared.assignments(db)['q:0']['experiment_id'] == 'a'


def test_auto_override_can_release_old_training_pool_but_new_manual_intent_wins(tmp_path):
    rid = next(r for r in policy.SFT_V6E32_RESOURCES if r not in policy.RLVR_PRIORITY_ASSIGNMENTS)
    identity = {'generation': 1}
    db = SimpleNamespace(root=tmp_path, resource_observation_identity=lambda rid: identity)
    (tmp_path/auto.MAPPING).write_text(json.dumps({rid: dict(identity=identity, experiment_id='a', observed_at=20)}))
    assert policy.effective_assignments(db)[rid] == 'a'
    # A newer manual entry must supersede automatic routing even in old pools.
    (tmp_path/'board-resource-assignments.json').write_text(json.dumps({
        rid: dict(identity=identity, experiment_id='manual', observed_at=21)}))
    assert policy.effective_assignments(db)[rid] == 'manual'


def test_unusable_donor_shapes_can_move_while_retaining_its_only_usable_slot():
    snapshot = setup(('training', 'training', 'inference'))
    def supports(resource, eid):
        return eid != 'donor' or resource['resource_id'] == 'q:0'
    result = auto.plan(snapshot, {}, [], supports)
    assert {r['resource_id'] for r in result} == {'q:1', 'q:2'}


def test_region_and_topology_registry_limits_are_enforced(tmp_path, monkeypatch):
    db, snapshot, runs, identities = integration(tmp_path, monkeypatch)
    for r in snapshot['resources']: r['region'] = 'europe-west4'
    assert auto.tick(db, launch=True, cloud=lambda r: pytest.fail('incompatible allocation')) == []
    for r in snapshot['resources']: r.update(region='us-east5', accelerator='v5p-128')
    assert auto.tick(db, launch=True, cloud=lambda r: pytest.fail('incompatible allocation')) == []


def test_unheld_ready_capacity_neither_hides_demand_nor_preserves_donor():
    snapshot = setup(count=2)
    snapshot['resources'][1]['job_status'] = 'WAITING'
    assert run(snapshot) == []
    snapshot = setup(count=2)
    unavailable = dict(snapshot['resources'][0], resource_id='q:unheld', job_status='WAITING')
    snapshot['resources'].append(unavailable)
    snapshot['experiments'][1]['assigned_resources'] = [unavailable]
    assert len(run(snapshot)) == 1


def test_completed_donor_releases_its_last_idle_resource():
    snapshot = setup(count=1)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    assert run(snapshot) == [dict(resource_id='q:0', experiment_id='a', donor_experiment_id='donor')]


def test_completed_donor_releases_all_without_retaining_incompatible_capacity():
    snapshot = setup(('training', 'training', 'inference'), count=2)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    result = auto.plan(snapshot, {}, [], lambda r, e: e != 'donor')
    assert {r['resource_id'] for r in result} == {'q:0', 'q:1'}


def test_completed_capacity_serves_unallocated_work_before_scaling_inference():
    snapshot = setup(('training', 'inference', 'training'), count=3)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    routing = {'q:2': 'a'}
    first = auto.plan(snapshot, routing, [], compatible, scalable={'a'})
    assert len(first) == 1 and first[0]['experiment_id'] == 'b'
    routing.update({r['resource_id']:r['experiment_id'] for r in first})
    second = auto.plan(snapshot, routing, [], compatible, scalable={'a'})
    assert len(second) == 1 and second[0]['experiment_id'] == 'a'
    routing.update({r['resource_id']:r['experiment_id'] for r in second})
    assert auto.plan(snapshot, routing, [], compatible, scalable={'a'}) == []


@pytest.mark.parametrize('owner_state', ['RUNNING', 'LAUNCHING', 'UNKNOWN'])
def test_completion_does_not_release_owned_tpu(owner_state):
    snapshot = setup(count=1)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    owners = [dict(resource_id='q:0', experiment_id='donor', state=owner_state)]
    assert run(snapshot, owners) == []


def test_no_compatible_receiver_keeps_completed_capacity_pending():
    snapshot = setup(count=1)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    assert auto.plan(snapshot, {}, [], lambda r, e: e == 'donor', scalable={'a'}) == []


def test_completed_capacity_never_scales_training():
    snapshot = setup(('training', 'training'), count=2)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    assert auto.plan(snapshot, {'q:1':'a'}, [], compatible, scalable={'a'}) == []


def test_completed_donor_tick_releases_all_and_retries_remaining_failures(tmp_path, monkeypatch):
    db, snapshot, runs, identities = integration(tmp_path, monkeypatch)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    rows = auto.tick(db, launch=True, cloud=lambda r: {'cloud_state':'READY'},
                     idle=lambda db, r: r['resource_id'] != 'q:0')
    assert [r['status'] for r in rows] == ['BLOCKED_REALLOCATION', 'REALLOCATED', 'REALLOCATED']
    rows = auto.tick(db, launch=True, cloud=lambda r: {'cloud_state':'READY'}, idle=lambda *a: True)
    assert [r['status'] for r in rows] == ['REALLOCATED']
    assert all(policy.effective_assignments(db)[rid] == 'a' for rid in identities)


def test_completed_priority_owner_releases_protected_static_slot(tmp_path, monkeypatch):
    db, snapshot, runs, identities = integration(tmp_path, monkeypatch)
    snapshot['experiments'][0]['lifecycle'] = 'COMPLETED'
    monkeypatch.setattr(auto, 'RLVR_PRIORITY_ASSIGNMENTS', {'q:0':'donor'})
    monkeypatch.setattr(policy, 'RLVR_PRIORITY_ASSIGNMENTS', {'q:0':'donor'})
    db.experiment_states = lambda: {'donor': {'lifecycle':'COMPLETED'}}
    (tmp_path/'training-takeover-assignments.json').write_text(json.dumps({'q:0':dict(
        identity=identities['q:0'], experiment_id='donor', observed_at=1)}))
    rows = auto.tick(db, launch=True, cloud=lambda r: {'cloud_state':'READY'}, idle=lambda *a: True)
    assert len(rows) == 3 and all(r['status'] == 'REALLOCATED' for r in rows)
    assert policy.effective_assignments(db)['q:0'] == 'a'


def test_board_completion_durable_state_drives_reassignment(tmp_path, monkeypatch):
    from jobman.database import Database
    from jobman.board_lifecycle import complete_experiment
    fake, snapshot, runs, identities = integration(tmp_path, monkeypatch)
    db = Database(tmp_path)
    monkeypatch.setattr(db, 'resource_observation_identity', fake.resource_observation_identity)
    config = auto.load_registry(None)
    def current_snapshot(*args):
        states = db.experiment_states()
        for experiment in snapshot['experiments']:
            state = states.get(experiment['experiment_id'])
            if state is not None: experiment['lifecycle'] = state['lifecycle']
        return snapshot
    monkeypatch.setattr(auto, 'build_snapshot', current_snapshot)
    result = complete_experiment(db, config, 'donor')
    assert result['lifecycle'] == 'COMPLETED'
    rows = auto.tick(db, launch=True, cloud=lambda r: {'cloud_state':'READY'}, idle=lambda *a: True)
    assert len(rows) == 3 and all(r['status'] == 'REALLOCATED' for r in rows)
    assert all(policy.effective_assignments(db)[rid] == 'a' for rid in identities)
    assert auto.tick(db, launch=True, cloud=lambda r: pytest.fail('satisfied allocation must not reprobe')) == []
