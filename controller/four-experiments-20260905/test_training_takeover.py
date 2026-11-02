"""Cloud-free fleet handoff tests using the actual durable chunk ledger."""
import json
from types import SimpleNamespace

import pytest

import training_takeover as takeover
from shared_chunks import SharedChunks
from test_shared_chunks import manifest, identity, result


@pytest.fixture
def environment(tmp_path, monkeypatch):
    eid = 'trainer'
    resource = dict(resource_id='q:0', tpu_name='tpu', queue='q',
                    accelerator='v6e-8', job_id='hold', job_status='RUNNING')
    lost = dict(experiment_id=eid, run_id='lost', shard_id='canonical', state='LOST')
    owner = dict(experiment_id='inference', run_id='run', resource_id='q:0',
                 state='RUNNING', claim_token='owner-token')
    runs = [lost, owner]
    db = SimpleNamespace(root=tmp_path, resource_observation_identity=lambda rid: 'identity')
    ledger = SharedChunks(tmp_path/'ledger')
    spec = manifest()
    ledger.add_experiment('inference', spec)
    worker = ledger.register_worker('inference', identity())['worker_id']
    claim = ledger.claim(worker)
    run_dir = tmp_path/'run'
    run_dir.mkdir()
    (run_dir/'run.json').write_text('{}')
    events = []
    trainer = SimpleNamespace(
        recovery_history=lambda rows: rows,
        cloud=lambda r: {'state': 'READY'},
        probe=lambda r, **kw: {'state': 'ABSENT', 'workers': [{'device_idle': True}]},
        resume_from_probe=lambda p,h: {'mode': 'huggingface', 'optimizer_step': 100})
    inference = SimpleNamespace(ledger=ledger, run_dir=lambda r: run_dir,
                                observe_run=lambda r,o: events.append('observe'))
    snapshot = dict(queues=[dict(name='q', project='vision-mix', zone='us-east5-b')],
                    resources=[resource], experiments=[
                        dict(experiment_id=eid, lifecycle='ACTIVE', task_kind='training',
                             jobs=[dict(job_id='hold', role='CAPACITY_REQUEST')]),
                        dict(experiment_id='inference', lifecycle='ACTIVE', task_kind='inference', jobs=[])])
    monkeypatch.setattr(takeover, 'load_registry', lambda p: None)
    monkeypatch.setattr(takeover, 'build_snapshot', lambda *a: snapshot)
    monkeypatch.setattr(takeover, 'ExternalRuns', lambda db: SimpleNamespace(
        rows=lambda eid=None: [r for r in runs if eid is None or r['experiment_id']==eid]))
    monkeypatch.setattr(takeover.sft, 'SPECS', {eid: {'accelerator':'v6e-8', 'workers':1}})
    monkeypatch.setattr(takeover.sft, 'shard_for', lambda eid: 'canonical')
    monkeypatch.setattr(takeover.sft, 'capability', lambda r: ('supported', None))
    monkeypatch.setattr(takeover.sft, 'Adapter', lambda db: trainer)
    monkeypatch.setattr(takeover.shared, 'Adapter', lambda db: inference)
    return SimpleNamespace(**locals())


def test_drain_never_releases_inflight_or_launches_training(environment):
    e = environment
    assert takeover.tick(e.db, launch=True)[0]['status'] == 'DRAINING_INFERENCE'
    assert e.ledger.claim(e.worker)['claim_token'] == e.claim['claim_token']
    assert e.owner['state'] == 'RUNNING'
    e.ledger.complete(e.worker, e.claim['claim_token'], 0, result(e.spec,0), e.spec, identity())
    assert e.ledger.claim(e.worker)['status'] == 'drained'
    assert e.ledger.status('inference')['done_chunks'] == 1
    assert json.loads((e.tmp_path/'training-takeover-assignments.json').read_text())['q:0']['identity'] == 'identity'


@pytest.mark.parametrize('state', ['UNKNOWN', 'LAUNCHING'])
def test_uncertain_owner_is_never_drained(environment, state):
    e = environment
    e.owner['state'] = state
    assert takeover.tick(e.db, launch=True) == []
    assert not (e.tmp_path/'training-takeover-assignments.json').exists()


def test_training_owner_is_never_drained(environment):
    e = environment
    e.snapshot['experiments'][1]['task_kind'] = 'training'
    assert takeover.tick(e.db, launch=True) == []


def test_missing_checkpoint_does_not_request_drain(environment):
    e = environment
    e.trainer.resume_from_probe = lambda *a: {'mode': 'fresh'}
    assert takeover.tick(e.db, launch=True)[0]['status'] == 'BLOCKED_TAKEOVER'
    e.ledger.complete(e.worker, e.claim['claim_token'], 0, result(e.spec,0), e.spec, identity())
    assert e.ledger.claim(e.worker)['status'] == 'claimed'


def test_idle_resource_is_preferred_and_must_stay_idle(environment):
    e = environment
    e.snapshot['resources'].append(dict(e.resource, resource_id='q:1'))
    rows = takeover.tick(e.db, launch=True)
    assert rows[0]['resource_id'] == 'q:1'
    assert rows[0]['status'] == 'ASSIGNED_FOR_VERIFIED_RESUME'
    assert e.events == []


def test_new_active_trainer_blocks_takeover(environment):
    e = environment
    e.runs.append(dict(e.lost, state='UNKNOWN', run_id='other'))
    assert takeover.tick(e.db, launch=True) == []


def test_idle_claim_requires_positive_device_idleness(environment):
    e = environment
    e.runs.remove(e.owner)
    e.trainer.probe = lambda *a, **kw: {'state': 'ABSENT', 'workers': [{'device_idle': False}]}
    assert takeover.tick(e.db, launch=True)[0]['status'] == 'BLOCKED_TAKEOVER'
    assert not (e.tmp_path/'training-takeover-assignments.json').exists()


def test_changed_identity_prevents_assignment(environment):
    e = environment
    e.runs.remove(e.owner)
    identities = iter(['identity', 'replacement'])
    e.db.resource_observation_identity = lambda rid: next(identities)
    assert takeover.tick(e.db, launch=True)[0]['status'] == 'BLOCKED_TAKEOVER'
    assert not (e.tmp_path/'training-takeover-assignments.json').exists()


def test_stale_dynamic_assignment_is_ignored(environment):
    from sft_assignment_policy import effective_assignments
    e = environment
    (e.tmp_path/'training-takeover-assignments.json').write_text(json.dumps({
        'q:0': {'identity':'replaced-node', 'experiment_id':'trainer'}}))
    assert 'q:0' not in effective_assignments(e.db)


def test_read_only_tick_does_not_access_adapters():
    assert takeover.tick(None, launch=False) == []


def test_sft_cannot_reclaim_user_prioritized_rlvr_capacity(environment, monkeypatch):
    e = environment
    e.runs.remove(e.owner)
    monkeypatch.setattr(takeover, 'RLVR_PRIORITY_ASSIGNMENTS', {'q:0': 'rlvr'})
    e.trainer.probe = lambda *a, **kw: pytest.fail('Reserved RLVR resource must not be probed for SFT takeover')
    assert takeover.tick(e.db, launch=True) == []
    assert not (e.tmp_path/'training-takeover-assignments.json').exists()
