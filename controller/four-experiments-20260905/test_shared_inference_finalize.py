"""Finalizer completion/uncertainty boundaries, independent of cloud services."""
import base64
import json
from types import SimpleNamespace

import pytest

import shared_inference_controller as controller
import shared_inference_finalize as finalizer


def setup(tmp_path, monkeypatch):
    experiment = controller.SPECS[20]
    monkeypatch.setattr(controller, 'SPECS', {20: experiment})
    monkeypatch.setattr(controller, 'assignments', lambda *_: {})
    run = dict(run_id='a' * 32, claim_token='a' * 32, experiment_id=experiment,
               resource_id='canonical:0', tpu_name='canonical-tpu', zone='us-east5-b', state='RUNNING')
    resource = dict(resource_id='canonical:0', tpu_name='canonical-tpu', zone='us-east5-b',
                    accelerator='v6e-8', step=20, experiment_id=experiment, mode='finalizer')
    (tmp_path / 'run.json').write_text(json.dumps(dict(resource=resource, run=run)))
    identity = dict(external_run_id=run['run_id'], worker_index=0, pid=123, pid_start_ticks='8', boot_id='boot')
    observations, lifecycles, observed = [], [], []
    db = SimpleNamespace(root=tmp_path, experiment_states=lambda: {}, set_experiment_lifecycle=lambda *a, **kw: lifecycles.append((a, kw)))
    store = SimpleNamespace(rows=lambda *_: [run], observe=lambda token, state, **kw: observations.append((state, kw)))
    monkeypatch.setattr(controller, 'ExternalRuns', lambda *_: store)
    monkeypatch.setattr(finalizer, 'prepare', lambda *_: dict(state='AWAITING_METRIC_FINALIZATION'))
    adapter = SimpleNamespace(ledger=SimpleNamespace(status=lambda *_: {'completed': 3840},
        worker_rows=lambda *_: [dict(identity=identity,worker_id='worker',state='ACTIVE',current_claim=None)],
        fence_worker=lambda *_: None), run_dir=lambda *_: tmp_path,
        cloud=lambda *_: {'state': 'READY'}, observe_run=lambda *a: observed.append(a))
    def proof(*args, **kwargs):
        assert kwargs['expected_identities'] == [identity]
        return dict(idle=True, expected_processes=[dict(identity=identity, state='ABSENT')], observed_at=12345)
    adapter.probe = proof
    return db, adapter, observations, lifecycles, observed


def test_transport_uncertainty_keeps_finalizer_claim_unknown(tmp_path, monkeypatch):
    db, adapter, observations, lifecycles, observed = setup(tmp_path, monkeypatch)
    def broken(*args, **kwargs):
        raise TimeoutError('SSH transport unavailable')
    adapter.ssh = broken
    result = controller.finalize_tick(db, adapter=adapter)
    assert result[0]['state'] == 'BLOCKED_FINALIZATION'
    assert [state for state, _ in observations] == ['UNKNOWN']
    assert not lifecycles and not observed


def test_positive_exit_but_missing_metrics_is_not_success(tmp_path, monkeypatch):
    db, adapter, observations, lifecycles, observed = setup(tmp_path, monkeypatch)
    adapter.ssh = lambda *_: 'FINALIZER_FILES={"ready":false}'
    controller.finalize_tick(db, adapter=adapter)
    assert observed and not observations and not lifecycles


@pytest.mark.parametrize('valid', [False, True])
def test_durable_metric_validation_is_required_before_lifecycle_completion(tmp_path, monkeypatch, valid):
    db, adapter, observations, lifecycles, observed = setup(tmp_path, monkeypatch)
    files = {name: base64.b64encode(b'{}\n').decode()
             for name in ('protocol-manifest.json', 'metrics.json', 'metrics-all.jsonl')}
    adapter.ssh = lambda *_: 'FINALIZER_FILES=' + json.dumps(dict(ready=True, files=files))
    def validate(*args):
        assert all((tmp_path / 'final' / name).is_file() for name in files)
        if not valid:
            raise RuntimeError('provenance mismatch')
        return dict(experiment_complete=True, state='SUCCEEDED')
    monkeypatch.setattr(finalizer, 'validate', validate)
    controller.finalize_tick(db, adapter=adapter)
    assert [state for state, _ in observations] == (['SUCCEEDED'] if valid else ['UNKNOWN'])
    assert bool(lifecycles) is valid
    assert not observed
