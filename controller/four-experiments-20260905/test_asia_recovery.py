"""Safety-critical Asia dispatch/partition/recovery contracts, no live cloud."""
import ast
import json
from pathlib import Path
import shlex
import sys
import tarfile
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, '/home/rebecca/repo/jobman')
import asia_recovery as recovery
import asia_worker as worker
import inference_worker as common
from jobman.external import ExternalRuns
from tests.test_board import make_database
from test_inference_recovery import manifest, chunk


@pytest.fixture(autouse=True)
def no_cloud(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('test attempted a real subprocess/cloud operation')
    monkeypatch.setattr(recovery.subprocess, 'run', forbidden)
    monkeypatch.setattr(recovery.subprocess, 'Popen', forbidden)
    monkeypatch.setattr(common, 'local', lambda path: Path(path).resolve())


def asia_manifest():
    result = manifest()
    result['checkpoint_identity'].update(generation_shard_count=8, axis_dims=[4, 1, 1, 1, 1],
        model=str(worker.ROOT / 'step-20/olmo3-runtime-model'))
    return result


def observed(at=1000, *, idle=True):
    return [dict(worker=i, observed_at=at, processes=[] if idle else [dict(pid=i+1, start_ticks='123')],
                 assigned_work_active=not idle, idle=idle, lock_busy=not idle,
                 boot_id=str(i), device_pids=[] if idle else [i+1], manifest=None,
                 available=[], final=None, phase=None) for i in range(8)]


class FakeAdapter:
    def __init__(self):
        self.candidate = dict(state='ABSENT', idle=True, workers=observed())
        self.active = dict(state='RUNNING', workers=observed(idle=False), assigned_work_active=True,
                           observed_at=1000, boot_id='boot')
        self.launches = []; self.count = 0; self.repairs = []; self.enqueued = []
        self.fail_launch = False

    def probe(self, resource, step):
        result = self.active if resource.get('claim_token') else self.candidate
        if isinstance(result, Exception):
            raise result
        return result

    def retain(self, *args): return self.count
    def reset_absence(self, *args): pass
    def repairable(self, *args): return self.repairs
    def finalizer_ready(self, *args): return True
    def enqueue(self, run, step, indices, **kwargs): self.enqueued.append((run, indices, kwargs))
    def launch(self, resource, step, run, history):
        self.launches.append(run)
        if self.fail_launch:
            raise RuntimeError('SSH response lost')


@pytest.fixture
def context(tmp_path, monkeypatch):
    db = make_database(tmp_path, accelerator='v6e-32', zone=worker.ZONE)
    db.ensure_resources('q', 3, user='test')
    clock = [1000.0]
    monkeypatch.setattr(recovery.time, 'time', lambda: clock[0])
    monkeypatch.setattr(recovery, 'SPECS', {20: 'experiment'})
    resources = [dict(resource_id=f'q:{i}', tpu_name=db.resource(f'q:{i}')['tpu_name'],
        region='asia-northeast1', accelerator='v6e-32', job_status='RUNNING', job_id=f'hold-{i}') for i in range(3)]
    state = {'experiments': [dict(experiment_id='experiment', lifecycle='ACTIVE', assigned_resources=resources, jobs=[]),
        dict(experiment_id='old-qwen', lifecycle='ACTIVE', assigned_resources=[],
             jobs=[dict(job_id=f'hold-{i}', role='CAPACITY_REQUEST') for i in range(3)])]}
    monkeypatch.setattr(recovery, 'snapshot', lambda db: state)
    return db, ExternalRuns(db), FakeAdapter(), clock, state


def test_chunk_partition_matches_real_engine_and_is_disjoint(tmp_path):
    # Pin the adapter contract to the actual engine expression, not another
    # hand-written version of the same modulo implementation.
    source = Path('/home/rebecca/repo/AfterPretraining/eval/backend.py').read_text()
    tree = ast.parse(source)
    condition = next(node.test for node in ast.walk(tree) if isinstance(node, ast.If)
                     and ast.unparse(node.test) == 'chunk_number % self._generation_shard_count != self._generation_shard_index')
    expression = compile(ast.Expression(condition), '<real-engine-partition>', 'eval')
    m = asia_manifest(); generation = worker.manifest_identity(m, 20)
    adapter = object.__new__(recovery.Adapter)
    adapter.artifacts = tmp_path
    directory = adapter.directory(20); directory.mkdir(parents=True)
    common.immutable(directory / 'generation', generation.encode())
    common.immutable(directory / generation / 'manifest.json', json.dumps(m).encode())
    for number in range(480):
        common.immutable(directory / generation / f'predictions-{number:06d}.jsonl', chunk(m, number))
    seen = []
    for index in range(8):
        target = tmp_path / f'worker-{index}.tar'
        adapter.bundle(20, index, target)
        with tarfile.open(target) as archive:
            numbers = [int(Path(name).stem.split('-')[-1]) for name in archive.getnames() if 'predictions-' in name]
        expected = [n for n in range(480) if not eval(expression, dict(chunk_number=n,
                    self=SimpleNamespace(_generation_shard_count=8, _generation_shard_index=index)))]
        assert numbers == expected and len(numbers) == 60
        seen.extend(numbers)
    assert sorted(seen) == list(range(480))


@pytest.mark.parametrize('change', [dict(generation_shard_count=1), dict(axis_dims=[8,1,1,1,1]),
                                   dict(model='/canonical/olmo3-runtime-model')])
def test_canonical_or_other_topology_never_merged(change):
    m = asia_manifest(); m['checkpoint_identity'].update(change)
    with pytest.raises(RuntimeError, match='partition/topology/model-path'):
        worker.manifest_identity(m, 20)


def test_all_workers_required_unknown_occupancy_and_stale_fail_closed(monkeypatch):
    monkeypatch.setattr(recovery.time, 'time', lambda: 1000)
    values = observed()
    assert recovery.aggregate(values, claimed=False)['idle']
    with pytest.raises(RuntimeError, match='eight distinct'):
        recovery.aggregate(values[:-1], claimed=False)
    values[7]['idle'] = False; values[7]['assigned_work_active'] = None
    assert recovery.aggregate(values, claimed=False)['state'] == 'UNKNOWN'
    values[7]['observed_at'] = 1
    with pytest.raises(RuntimeError, match='stale'):
        recovery.aggregate(values, claimed=False)


def test_global_hold_and_single_claim_preserve_canonical_and_spare(context):
    db, store, adapter, clock, state = context
    db.register_experiment_shards('experiment', ['seed-0'])
    canonical = store.claim('experiment', 'seed-0', 'q:2')
    recovery.tick(db, launch=True, adapter=adapter)
    assert len(adapter.launches) == 1 and adapter.launches[0]['resource_id'] == 'q:0'
    recovery.tick(db, launch=True, adapter=adapter)
    assert len(adapter.launches) == 1
    assert next(r for r in store.rows() if r['claim_token'] == canonical['claim_token'])['state'] == 'LAUNCHING'
    assert not any(r['resource_id'] == 'q:1' for r in store.rows())


def test_unknown_initial_launch_fences_every_spare(context):
    db, store, adapter, clock, state = context
    adapter.fail_launch = True
    recovery.tick(db, launch=True, adapter=adapter)
    assert len(adapter.launches) == 1 and store.rows()[0]['state'] == 'UNKNOWN'
    adapter.active = RuntimeError('SSH unreachable')
    clock[0] = 999999
    recovery.tick(db, launch=True, adapter=adapter)
    assert len(adapter.launches) == 1 and store.rows()[0]['state'] == 'UNKNOWN'


def test_reassignment_during_cloud_probe_prevents_claim(context, monkeypatch):
    db, store, adapter, clock, state = context
    original = adapter.probe
    def changed(resource, step):
        state['experiments'][0]['assigned_resources'] = []
        return original(resource, step)
    monkeypatch.setattr(adapter, 'probe', changed)
    recovery.tick(db, launch=True, adapter=adapter)
    assert not store.rows() and not adapter.launches


def test_repairs_never_mark_fresh_dispatch_lost_on_pre_action_absence(context):
    db, store, adapter, clock, state = context
    recovery.tick(db, launch=True, adapter=adapter)
    run = store.rows()[0]
    clock[0] = 1700
    store.observe(run['claim_token'], 'ABSENT', now=1650)
    adapter.active = dict(state='ABSENT', idle=True, workers=observed(1700), observed_at=1700)
    adapter.repairs = [3]
    recovery.tick(db, launch=True, adapter=adapter)
    assert adapter.enqueued[0][1] == [3]
    assert store.rows()[0]['state'] == 'UNKNOWN' and store.rows()[0]['absent_since'] is None


def test_retained_predictions_not_fresh_generated_when_cloud_absent(context):
    db, store, adapter, clock, state = context
    recovery.tick(db, launch=True, adapter=adapter)
    adapter.active = dict(state='ABSENT', workers=[], observed_at=1000)
    adapter.count = 240
    recovery.tick(db, adapter=adapter)
    detail = json.loads(store.rows()[0]['detail'])
    assert detail['retained_count'] == 240
    assert detail['generated_count'] is None and detail['progress_observed_at'] is None


def test_failed_finalizer_can_retry_with_new_immutable_bundle(context, monkeypatch):
    db, store, fake, clock, state = context
    recovery.tick(db, launch=True, adapter=fake)
    run = store.rows()[0]; adapter = recovery.Adapter(db)
    monkeypatch.setattr(adapter, 'call', lambda *a, **k: dict(idle=True))
    bundles = []
    def bundle(step, index, target, **kwargs):
        target.write_bytes(b'archive'); bundles.append(target); return 'a' * 64
    monkeypatch.setattr(adapter, 'bundle', bundle)
    monkeypatch.setattr(adapter, 'ssh', lambda *a, **k: SimpleNamespace(stdout=''))
    def fail(*a, **k): raise RuntimeError('transient upload failure')
    monkeypatch.setattr(adapter, 'stage_immutable', fail)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='transient'):
            adapter.dispatch_worker(run, 20, 0, final=True)
    assert len(set(bundles)) == 2 and all(path.read_bytes() == b'archive' for path in bundles)


def test_late_or_superseded_staging_never_issues_remote_launch(context, monkeypatch):
    db, store, fake, clock, state = context
    recovery.tick(db, launch=True, adapter=fake)
    run = store.rows()[0]; adapter = recovery.Adapter(db)
    monkeypatch.setattr(adapter, 'call', lambda *a, **k: dict(idle=True))
    monkeypatch.setattr(adapter, 'bundle', lambda *a, **k: 'a'*64)
    commands = []
    monkeypatch.setattr(adapter, 'ssh', lambda run, i, command, **k: commands.append(command))
    monkeypatch.setattr(adapter, 'stage_immutable', lambda *a: clock.__setitem__(0, 1600))
    with pytest.raises(AssertionError, match='expired'):
        adapter.dispatch_worker(run, 20, 0, deadline=1300)
    assert not any(command.startswith('nohup ') for command in commands)


def test_partial_worker_retry_requires_two_fresh_idle_and_expired_intent(context):
    db, store, fake, clock, state = context
    recovery.tick(db, launch=True, adapter=fake)
    run = store.rows()[0]; adapter = recovery.Adapter(db)
    values = observed(1700, idle=False); values[3].update(idle=True, processes=[], assigned_work_active=False)
    clock[0] = 1700
    assert adapter.repairable(run, 20, dict(workers=values)) == []
    clock[0] = 1740
    assert adapter.repairable(run, 20, dict(workers=values)) == [3]
    adapter.reset_absence(run, 20)
    assert adapter.repairable(run, 20, dict(workers=values)) == []


def test_embedded_worker_source_compiles_without_installed_runtime():
    compile(recovery.remote_source(), '<remote-asia-observer>', 'exec')
