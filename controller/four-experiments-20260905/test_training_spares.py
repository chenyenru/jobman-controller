import json
from types import SimpleNamespace

import pytest

import shared_inference_controller as shared


@pytest.fixture
def setup(tmp_path, monkeypatch):
    inference = shared.SPECS[20]
    resources = [dict(resource_id=f'q:{i}', queue='q', tpu_name=f'tpu-{i}',
                      job_id='hold', job_status='RUNNING', accelerator='v6e-8') for i in range(3)]
    snapshot = dict(resources=resources,
                    queues=[dict(name='q', zone='us-east5-b', project='vision-mix')],
                    experiments=[dict(experiment_id='train', task_kind='training', lifecycle='ACTIVE',
                                      assigned_resources=resources),
                                 dict(experiment_id=inference, task_kind='inference', lifecycle='ACTIVE',
                                      assigned_resources=[])])
    runs = [dict(experiment_id='train', resource_id='q:0', state='RUNNING')]
    monkeypatch.setattr(shared, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: runs))
    db = SimpleNamespace(root=tmp_path)
    return db, snapshot, runs


def test_only_spares_are_borrowed(setup):
    db, snapshot, runs = setup
    result = shared.borrowed_spares(db, snapshot, {}, {}, {'hold'})
    assert set(result) == {'q:1', 'q:2'}
    assert all(r['experiment_id'] == shared.SPECS[20] for r in result.values())


def test_reserved_handoff_and_unknown_owner_are_not_borrowed(setup):
    db, snapshot, runs = setup
    (db.root/'training-takeover-assignments.json').write_text(json.dumps({'q:1': {}}))
    runs.append(dict(experiment_id='other', resource_id='q:2', state='UNKNOWN'))
    assert shared.borrowed_spares(db, snapshot, {}, {}, {'hold'}) == {}


def test_exact_shared_claim_keeps_assignment_during_staging(setup):
    db, snapshot, runs = setup
    runs.append(dict(experiment_id=shared.SPECS[20], resource_id='q:1', state='LAUNCHING',
                     tpu_name='tpu-1', zone='us-east5-b', shard_id=shared.shard_id(20,'q:1')))
    assert shared.borrowed_spares(db, snapshot, {}, {}, {'hold'})['q:1']['experiment_id'] == shared.SPECS[20]
    runs[-1]['tpu_name'] = 'replaced'
    assert 'q:1' not in shared.borrowed_spares(db, snapshot, {}, {}, {'hold'})


@pytest.mark.parametrize('state', ['UNKNOWN', 'LOST', 'LAUNCHING'])
def test_unconfirmed_or_failed_trainer_keeps_capacity_for_recovery(setup, state):
    db, snapshot, runs = setup
    runs[0]['state'] = state
    assert shared.borrowed_spares(db, snapshot, {}, {}, {'hold'}) == {}


def test_completed_inference_and_unheld_capacity_are_not_launched(setup):
    db, snapshot, runs = setup
    assert shared.borrowed_spares(db, snapshot, {}, {}, set()) == {}
    snapshot['experiments'][1]['lifecycle'] = 'COMPLETED'
    assert shared.borrowed_spares(db, snapshot, {}, {}, {'hold'}) == {}
