import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import pytest

import board_activity_observer as observer


RUN = dict(run_id='a'*32, claim_token='a'*32, experiment_id='dtiapkin-gemma3-1b-sft-heldout445-20260907',
           resource_id='queue:0', tpu_name='test-tpu', zone='us-east5-b', state='RUNNING', created_at=100)
IDENTITY = dict(tpu_name='test-tpu', zone='us-east5-b', project='vision-mix', accelerator='v6e-8',
                queue_name='queue', generation=0, config_hash='original')


@pytest.fixture
def setup(tmp_path, monkeypatch):
    key = tmp_path / 'existing key'
    key.write_text('test private key')
    key.with_name(key.name + '.pub').write_text('test public key')
    class Database:
        root = tmp_path
        def resource_observation_identity(self, rid):
            assert rid == RUN['resource_id']
            return dict(IDENTITY)
        def queue(self, name):
            assert name == 'queue'
            return {'config_json': json.dumps({'remote': {'user': 'rebecca', 'ssh_key': str(key)}})}
    database = Database()
    writes = []
    worker_writes = []
    monkeypatch.setattr(observer, 'publish_workload_observation', lambda *a, **kw: writes.append((a, kw)) or True)
    monkeypatch.setattr(observer, 'publish_worker_observations', lambda *a, **kw: worker_writes.append((a, kw)) or True)
    monkeypatch.setattr(observer, '_known_host_aliases', lambda *a: ['tpu.12345-0'])
    return database, writes, worker_writes


def runner_with(payload, calls):
    def run(args, **kw):
        calls.append((args, kw))
        if args[0] == 'gcloud':
            assert args[1:5] == ['compute', 'tpus', 'tpu-vm', 'describe']
            result = dict(name='test-tpu', acceleratorType='v6e-8', createTime='2026-09-08T00:00:00Z',
                          id='12345', state='READY', networkEndpoints=[{'accessConfig': {'externalIp': '192.0.2.1'}}])
            return SimpleNamespace(returncode=0, stdout=json.dumps(result), stderr='')
        assert args[0] == 'ssh'
        return SimpleNamespace(returncode=0, stdout='BOARD_ACTIVITY='+json.dumps(payload), stderr='')
    return run


def test_strict_read_only_transport_current_run_and_source_timestamps(setup):
    database, writes, worker_writes = setup
    seen = time.time() - 2
    payload = dict(index=0, observed_at=seen, boot_id='boot1', assigned_work_active=True,
                   processes=[dict(pid=123, kind='inference')], device_pids=[123], device_idle=False,
                   phase='generating', progress={'completed': 96, 'total': 445}, progress_observed_at=seen-10,
                   log_tail='some logs\nhttps://wandb.ai/e/p/runs/run1')
    calls = []
    result = observer.observe_run(database, RUN, runner=runner_with(payload, calls))
    assert result['active'] is True and result['accepted'] is True
    assert len(calls) == 2
    ssh, options = calls[1]
    assert 'StrictHostKeyChecking=yes' in ssh and 'UpdateHostKeys=no' in ssh and 'BatchMode=yes' in ssh
    assert 'HostKeyAlias=tpu.12345-0' in ssh
    assert ssh[-2] == 'rebecca@192.0.2.1'
    assert options['timeout'] == observer.SSH_TIMEOUT
    assert writes[0][1]['observed_at'] == seen
    assert writes[0][1]['detail']['progress_observed_at'] == seen-10
    assert writes[0][1]['detail']['progress'] == dict(completed=96, total=445)
    assert worker_writes[0][1]['workers'][0]['device_idle'] is False


def test_timeout_is_unknown_and_cannot_renew_last_observation(setup):
    database, writes, worker_writes = setup
    def fail(args, **kwargs):
        raise subprocess.TimeoutExpired(args, 20)
    result = observer.observe_run(database, RUN, runner=fail)
    assert 'Cloud identity lookup timed out after 20 seconds' in result['error']
    assert writes[0][1]['state'] == 'UNKNOWN' and writes[0][1]['observed_at'] is None
    assert worker_writes == []


def test_old_claim_never_contacts_replacement(setup):
    database, writes, worker_writes = setup
    result = observer.observe_run(database, dict(RUN, tpu_name='old-tpu'), runner=lambda *a, **k: pytest.fail('network'))
    assert 'no longer matches' in result['error']
    assert worker_writes == []


def test_generation_change_fences_finished_probe(setup, monkeypatch):
    database, writes, worker_writes = setup
    count = 0
    def identity(rid):
        nonlocal count
        count += 1
        return dict(IDENTITY, generation=0 if count == 1 else 1)
    monkeypatch.setattr(database, 'resource_observation_identity', identity)
    result = observer.observe_run(database, RUN, runner=runner_with(dict(index=0, observed_at=time.time(),
        boot_id='b', assigned_work_active=True, processes=[{'pid': 1}], phase='training'), []))
    assert 'generation changed' in result['error']
    assert len(writes) == 1 and writes[0][1]['observed_at'] is None
    assert worker_writes == []


def test_geo3k_observation_does_not_require_assignment_or_launch_plan():
    request = observer.adapter_request(dict(RUN, experiment_id='qwen3vl-2b-grpo-20260904'), IDENTITY)
    assert request['kind'] == 'geo3k' and request['token'] == RUN['claim_token']


def test_gemma4_sft_registration_is_fenced_to_exact_launch_identity():
    run = dict(RUN, experiment_id=observer.GEMMA4_SFT_EXPERIMENT,
               resource_id=observer.GEMMA4_SFT['resource_id'])
    identity = dict(IDENTITY, tpu_name=observer.GEMMA4_SFT['tpu_name'],
                    zone=observer.GEMMA4_SFT['zone'], accelerator=observer.GEMMA4_SFT['accelerator'])
    request = observer.adapter_request(run, identity)
    assert request == {
        'run_id': RUN['run_id'], 'zone': observer.GEMMA4_SFT['zone'], 'kind': 'gemma4_sft',
        'root': observer.GEMMA4_SFT['root'], 'launch_id': observer.GEMMA4_SFT['launch_id'],
        'wandb_run_id': observer.GEMMA4_SFT['wandb_run_id'],
        'train_script': observer.GEMMA4_SFT['train_script'],
        'launch_script': observer.GEMMA4_SFT['launch_script'],
        'log_name': observer.GEMMA4_SFT['log_name'],
        'progress_name': observer.GEMMA4_SFT['progress_name'],
        'total_steps': observer.GEMMA4_SFT['total_steps'], 'created_at': RUN['created_at'],
    }
    with pytest.raises(ValueError, match='fenced to its exact'):
        observer.adapter_request(run, dict(identity, tpu_name='replacement'))


def test_qwen35_gsm8k_registration_is_fenced_to_exact_launch_identity():
    run = dict(RUN, run_id=observer.QWEN35_GSM8K['run_id'],
               experiment_id=observer.QWEN35_GSM8K_EXPERIMENT,
               resource_id=observer.QWEN35_GSM8K['resource_id'])
    identity = dict(IDENTITY, tpu_name=observer.QWEN35_GSM8K['tpu_name'],
                    zone=observer.QWEN35_GSM8K['zone'], accelerator=observer.QWEN35_GSM8K['accelerator'])
    request = observer.adapter_request(run, identity)
    assert request['kind'] == 'qwen35_gsm8k'
    assert request['total_predictions'] == 1319 and request['mini_shards_total'] == 21
    with pytest.raises(ValueError, match='fenced to its exact'):
        observer.adapter_request(dict(run, run_id='replacement'), identity)


def test_unsupported_adapter_has_precise_error_without_network(setup):
    database, writes, worker_writes = setup
    result = observer.observe_run(database, dict(RUN, experiment_id='unsupported'), runner=lambda *a, **k: pytest.fail('network'))
    assert 'No read-only workload observer is registered for unsupported' == result['error']


def test_one_slow_run_does_not_delay_other_run_publication(monkeypatch):
    import threading
    released = threading.Event()
    completed = []
    monkeypatch.setattr(observer, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: [dict(RUN, run_id='slow'), dict(RUN, run_id='fast')]))
    def observe(db, run, **kwargs):
        if run['run_id'] == 'slow':
            assert released.wait(2)
        else:
            completed.append('fast')
            released.set()
        return dict(run_id=run['run_id'])
    monkeypatch.setattr(observer, 'observe_run', observe)
    results = observer.run_once(SimpleNamespace(experiment_states=lambda: {}))
    assert completed == ['fast'] and len(results) == 2


@pytest.fixture
def remote(tmp_path, monkeypatch):
    root = tmp_path / 'runtime'
    root.mkdir()
    proc = tmp_path / 'proc'
    proc.mkdir()
    (proc/'sys/kernel/random').mkdir(parents=True)
    (proc/'sys/kernel/random/boot_id').write_text('test-boot')
    actual_path = Path
    def mapped_path(value):
        value = str(value)
        return proc / value[6:] if value.startswith('/proc/') else proc if value == '/proc' else actual_path(value)
    monkeypatch.setattr(observer, 'Path', mapped_path)
    monkeypatch.setattr(observer, 'device_pids', lambda *args: [123])
    monkeypatch.setattr(observer.subprocess, 'run', lambda args, **kw: SimpleNamespace(
        returncode=0, stdout='ext4\n' if args[0] == 'findmnt' else '/user.slice/jobman-heldout-'+RUN['run_id']+'.service\n', stderr=''))
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'projects/123/zones/us-east5-b'
    import urllib.request
    monkeypatch.setattr(urllib.request, 'urlopen', lambda *a, **k: Response())
    def process(env, args, cgroup=''):
        p = proc / '123'
        p.mkdir(exist_ok=True)
        (p/'environ').write_bytes('\0'.join(f'{k}={v}' for k, v in env.items()).encode())
        (p/'cmdline').write_bytes('\0'.join(args).encode())
        (p/'stat').write_text('123 (python) ' + ' '.join(['S'] + ['0']*18 + ['1000']))
        (p/'cwd').symlink_to(root, target_is_directory=True)
        (p/'cgroup').write_text('0::' + cgroup)
    query = dict(run_id=RUN['run_id'], token=RUN['claim_token'], root=str(root), zone='us-east5-b',
                 index=0, family='vfio', devices=8)
    return root, query, process


def test_remote_sft_claim_attribution_and_upload_counters_ignored(remote):
    root, query, process = remote
    process({'SFT_RUN_ID':RUN['run_id'], 'SFT_CLAIM_TOKEN':RUN['claim_token']}, ['python','-m','posttraining.sft.train'])
    (root/'jobman-runtime.json').write_text(json.dumps(dict(run_id=RUN['run_id'], claim_token=RUN['claim_token'], phase='TRAINING')))
    (root/'scope-0.log').write_text('archive upload 999/1000 [========]\n')
    value = observer._remote_probe(dict(query, kind='sft'))
    assert value['assigned_work_active'] is True and value['phase'] == 'training'
    assert value['progress'] is None and value['device_idle'] is False


def test_remote_other_claim_cannot_be_active(remote):
    root, query, process = remote
    process({'SFT_RUN_ID':'other', 'SFT_CLAIM_TOKEN':'other'}, ['python','-m','posttraining.sft.train'])
    value = observer._remote_probe(dict(query, kind='sft'))
    assert value['assigned_work_active'] is False and value['processes'] == []
    assert value['device_idle'] is False


def test_remote_dtiapkin_exact_env_manifest_and_counter(remote):
    import hashlib
    root, query, process = remote
    process({'JOB_ID': RUN['run_id']}, ['python', '-u', 'run.py'])
    manifest = dict(run_id='eval-generation', validation_rows=445, completed_rows=96, status='running')
    manifest['manifest_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    (root/'output').mkdir()
    (root/'output/generation-manifest.json').write_text(json.dumps(manifest))
    value = observer._remote_probe(dict(query, kind='heldout', environment_key='JOB_ID', generation_id='eval-generation'))
    assert value['assigned_work_active'] is True and value['progress'] == dict(completed=96, total=445)
    assert value['progress_observed_at'] <= value['observed_at']


def test_remote_heldout_requires_exact_cgroup(remote):
    root, query, process = remote
    process({}, ['python','-u','run.py'], '/user.slice/jobman-heldout-wrong.service')
    value = observer._remote_probe(dict(query, kind='heldout', unit_prefix='jobman-heldout-', generation_id='generation'))
    assert value['assigned_work_active'] is False


def test_remote_geo3k_exact_claim_log_and_not_rollout_count(remote):
    root, query, process = remote
    process({'GEO3K_DEPLOYMENT_TOKEN': RUN['claim_token']}, ['python', '/runtime/multihost_entry.py'])
    (root/('fleet-production-'+RUN['claim_token']+'.log')).write_text(
        'INFO:qwen3vl.grpo.runner:[step 400] optimizer_step=24 loss=0.1\nrollout_step=400\n')
    value = observer._remote_probe(dict(query, kind='geo3k'))
    assert value['assigned_work_active'] is True and value['progress'] == dict(completed=24, total=248)


def test_remote_rejects_symlink_log(remote, tmp_path):
    root, query, process = remote
    (tmp_path/'secret').write_text('sensitive')
    (root/'launch.log').symlink_to(tmp_path/'secret')
    with pytest.raises(OSError):
        observer._remote_probe(dict(query, kind='heldout', environment_key='JOB_ID', generation_id='generation'))


def test_device_diagnostic_failure_preserves_exact_process_evidence(remote, monkeypatch):
    root, query, process = remote
    process({'JOB_ID': RUN['run_id']}, ['python', '-u', 'run.py'])
    monkeypatch.setattr(observer, 'device_pids', lambda *a: (_ for _ in ()).throw(OSError('fuser unavailable')))
    value = observer._remote_probe(dict(query, kind='heldout', environment_key='JOB_ID', generation_id='generation'))
    assert value['assigned_work_active'] is None and value['processes'][0]['pid'] == 123
    assert value['device_idle'] is False


def test_process_running_is_preserved_when_device_ownership_unknown(setup):
    database, writes, worker_writes = setup
    payload = dict(index=0, observed_at=time.time(), boot_id='boot1', assigned_work_active=None,
                   processes=[dict(pid=123, kind='inference')], device_pids=None, device_idle=False, phase='model-loading')
    result = observer.observe_run(database, RUN, runner=runner_with(payload, []))
    assert result['active'] is True
    assert writes[0][1]['state'] == 'RUNNING'
    assert writes[0][1]['detail']['assigned_work_active'] is None
    assert writes[0][1]['detail']['processes'] == [dict(pid=123, kind='inference', worker_index=None)]


def test_completed_experiment_is_not_polled(monkeypatch):
    monkeypatch.setattr(observer, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: [RUN]))
    monkeypatch.setattr(observer, 'observe_run', lambda *a, **k: pytest.fail('completed experiment polled'))
    db = SimpleNamespace(experiment_states=lambda: {RUN['experiment_id']: {'lifecycle': 'COMPLETED'}})
    assert observer.run_once(db) == []


def test_remote_sft_unlabelled_training_bar_requires_loss(remote):
    root, query, process = remote
    process({'SFT_RUN_ID':RUN['run_id'], 'SFT_CLAIM_TOKEN':RUN['claim_token']}, ['python','-m','posttraining.sft.train'])
    (root/'jobman-runtime.json').write_text(json.dumps(dict(run_id=RUN['run_id'], claim_token=RUN['claim_token'], phase='TRAINING')))
    (root/'scope-0.log').write_text('42%|======| 768/1827 [10:01<11:02, loss=2.14, learning_rate=3e-5]\n')
    value = observer._remote_probe(dict(query, kind='sft'))
    assert value['progress'] == dict(completed=768,total=1827)


def test_remote_gemma4_sft_exact_launch_and_progress_marker(remote):
    root, query, process = remote
    proc = root.parent/'proc'
    created_at = int(time.time()) - 100
    (proc/'stat').write_text('btime '+str(created_at)+'\n')
    process({'LAUNCH_ID':'launch-a3', 'WANDB_RUN_ID':'gemma4-sft'},
            ['python','-u',str(root/'run_train_v6e32.py')])
    observed_at = time.time() - 2
    (root/observer.GEMMA4_SFT['progress_name']).write_text(json.dumps({
        'phase':'TRAINING', 'optimizer_steps':12, 'total_optimizer_steps':467,
        'examples':192, 'loss':1.2, 'observed_at':observed_at,
    }))
    (root/'launcher-v6e32.log').write_text('completed step: 12, loss: 1.2\n')
    request = dict(query, kind='gemma4_sft', launch_id='launch-a3', wandb_run_id='gemma4-sft',
                   total_steps=467, created_at=created_at, train_script='run_train_v6e32.py',
                   launch_script='external_v6e32_run.sh', log_name='launcher-v6e32.log',
                   progress_name=observer.GEMMA4_SFT['progress_name'])
    value = observer._remote_probe(request)
    assert value['assigned_work_active'] is True and value['phase'] == 'training'
    assert value['progress'] == dict(completed=12,total=467)
    assert value['progress_observed_at'] <= value['observed_at']


def test_remote_gemma4_sft_rejects_other_launch_and_stale_marker(remote):
    root, query, process = remote
    proc = root.parent/'proc'
    created_at = int(time.time()) - 100
    (proc/'stat').write_text('btime '+str(created_at-100)+'\n')
    process({'LAUNCH_ID':'old-launch', 'WANDB_RUN_ID':'gemma4-sft'},
            ['python','-u',str(root/'run_train_v6e32.py')])
    (root/observer.GEMMA4_SFT['progress_name']).write_text(json.dumps({
        'phase':'TRAINING', 'optimizer_steps':467, 'total_optimizer_steps':467,
        'observed_at':created_at-10,
    }))
    request = dict(query, kind='gemma4_sft', launch_id='launch-a3', wandb_run_id='gemma4-sft',
                   total_steps=467, created_at=created_at, train_script='run_train_v6e32.py',
                   launch_script='external_v6e32_run.sh', log_name='launcher-v6e32.log',
                   progress_name=observer.GEMMA4_SFT['progress_name'])
    value = observer._remote_probe(request)
    assert value['processes'] == [] and value['progress'] is None


def test_remote_qwen35_gsm8k_exact_process_and_local_progress(remote):
    root, query, process = remote
    proc = root.parent/'proc'
    created_at = int(time.time()) - 100
    (proc/'stat').write_text('btime '+str(created_at)+'\n')
    checkpoint = 'gs://regional-bucket/exact/checkpoints/934/model_params'
    output = '/home/rebecca/bucket/exact-evaluation/test'
    process({'EVAL_OUTPUT':output, 'SFT_CHECKPOINT':checkpoint,
             'CONVERTED_CHECKPOINT':checkpoint, 'SHARD_COUNT':'1'},
            ['python','-u',str(root/'eval_worker.py')])
    observed_at = time.time() - 2
    (root/'progress.json').write_text(json.dumps({
        'phase':'GENERATING', 'completed':128, 'total':1319,
        'correct_so_far':80, 'observed_at':observed_at,
    }))
    (root/'sft-test-minishards.log').write_text('local evaluator log\n')
    request = dict(query, kind='qwen35_gsm8k', created_at=created_at,
                   eval_script='eval_worker.py', log_name='sft-test-minishards.log',
                   progress_name='progress.json', completed_name='completed.json',
                   total_predictions=1319, mini_shards_total=21,
                   output=output, checkpoint=checkpoint)
    value = observer._remote_probe(request)
    assert value['assigned_work_active'] is True and value['phase'] == 'generating'
    assert value['progress'] == dict(completed=128, total=1319)
    assert value['progress_observed_at'] <= value['observed_at']


def test_remote_qwen35_gsm8k_rejects_other_process_and_stale_marker(remote):
    root, query, process = remote
    proc = root.parent/'proc'
    created_at = int(time.time()) - 100
    (proc/'stat').write_text('btime '+str(created_at-100)+'\n')
    checkpoint = 'gs://regional-bucket/exact/checkpoints/934/model_params'
    output = '/home/rebecca/bucket/exact-evaluation/test'
    process({'EVAL_OUTPUT':output, 'SFT_CHECKPOINT':'other',
             'CONVERTED_CHECKPOINT':checkpoint, 'SHARD_COUNT':'1'},
            ['python','-u',str(root/'eval_worker.py')])
    (root/'progress.json').write_text(json.dumps({
        'phase':'GENERATING', 'completed':1319, 'total':1319,
        'observed_at':created_at-10,
    }))
    request = dict(query, kind='qwen35_gsm8k', created_at=created_at,
                   eval_script='eval_worker.py', log_name='sft-test-minishards.log',
                   progress_name='progress.json', completed_name='completed.json',
                   total_predictions=1319, mini_shards_total=21,
                   output=output, checkpoint=checkpoint)
    value = observer._remote_probe(request)
    assert value['processes'] == [] and value['progress'] is None


def test_remote_qwen35_gsm8k_reports_resumed_count_while_preparing(remote):
    root, query, process = remote
    proc = root.parent/'proc'
    created_at = int(time.time()) - 100
    (proc/'stat').write_text('btime '+str(created_at)+'\n')
    checkpoint = 'gs://regional-bucket/exact/checkpoints/934/model_params'
    output = '/home/rebecca/bucket/exact-evaluation/test'
    process({'EVAL_OUTPUT':output, 'SFT_CHECKPOINT':checkpoint,
             'CONVERTED_CHECKPOINT':checkpoint, 'SHARD_COUNT':'1'},
            ['python','-u',str(root/'eval_worker.py')])
    observed_at = time.time() - 2
    (root/'progress.json').write_text(json.dumps({
        'phase':'PREPARING', 'completed':512, 'total':1319,
        'correct_so_far':455, 'observed_at':observed_at,
    }))
    request = dict(query, kind='qwen35_gsm8k', created_at=created_at,
                   eval_script='eval_worker.py', log_name='sft-test-minishards.log',
                   progress_name='progress.json', completed_name='completed.json',
                   total_predictions=1319, mini_shards_total=21,
                   output=output, checkpoint=checkpoint)
    value = observer._remote_probe(request)
    assert value['phase'] == 'model-loading-or-compiling'
    assert value['progress'] == dict(completed=512, total=1319)


def test_actual_sqlite_lifecycle_rows_are_supported(tmp_path, monkeypatch):
    from jobman.database import Database
    database = Database(tmp_path)
    database.set_experiment_lifecycle(RUN['experiment_id'], 'ACTIVE')
    row = database.experiment_states()[RUN['experiment_id']]
    assert type(row).__name__ == 'Row'
    monkeypatch.setattr(observer, 'ExternalRuns', lambda db: SimpleNamespace(rows=lambda: [RUN]))
    seen = []
    monkeypatch.setattr(observer, 'observe_run', lambda db, run, **kw: seen.append(run['run_id']) or dict(run_id=run['run_id']))
    assert len(observer.run_once(database)) == 1
    assert seen == [RUN['run_id']]
    database.set_experiment_lifecycle(RUN['experiment_id'], 'COMPLETED')
    assert observer.run_once(database) == []


def test_screen32_pinned_launch_process_and_manifest(remote):
    import hashlib
    root, query, process = remote
    created_at = int(time.time())-100
    proc = root.parent/'proc'
    (proc/'stat').write_text('btime '+str(created_at)+'\n')
    script = 'print("screen32")\n'
    (root/'run.py').write_text(script)
    (root/'launch.sh').write_text('#!/bin/bash\npython -u run.py\n')
    hashes = {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ('run.py','launch.sh')}
    process({}, ['python','-u','run.py'])
    manifest = dict(run_id='screen32', validation_rows=32, shard_rows=32, completed_rows=8, status='running',
                    checkpoint_step=103, generation_version='screen32-v1')
    manifest['manifest_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    (root/'output').mkdir()
    (root/'output/generation-manifest.json').write_text(json.dumps(manifest))
    (root/'status').write_text('GENERATING\n')
    request = dict(query, kind='heldout', generation_id='screen32', total_rows=32,
                   pinned_launch=True, created_at=created_at, script_sha256=hashes,
                   checkpoint_step=103, generation_version='screen32-v1')
    value = observer._remote_probe(request)
    assert value['assigned_work_active'] is True
    assert value['progress'] == dict(completed=8,total=32)
    assert value['phase'] == 'generating'
    # Another source or a process older than this claim must not inherit it.
    (root/'run.py').write_text('other code')
    assert observer._remote_probe(request)['processes'] == []


def test_screen32_old_process_cannot_belong_to_newer_claim(remote):
    import hashlib
    root, query, process = remote
    proc = root.parent/'proc'
    (proc/'stat').write_text('btime 100\n')
    (root/'run.py').write_text('script')
    process({}, ['python','-u','run.py'])
    request = dict(query, kind='heldout', generation_id='screen32', total_rows=32,
                   pinned_launch=True, created_at=time.time()-100,
                   script_sha256={'run.py':hashlib.sha256(b'script').hexdigest()})
    assert observer._remote_probe(request)['processes'] == []


def test_default_collector_uses_lightweight_exact_cloud_reader(setup,monkeypatch):
    database,writes,worker_writes=setup
    seen=time.time()-1
    payload=dict(index=0,observed_at=seen,boot_id='boot1',assigned_work_active=True,
                 processes=[dict(pid=123,kind='inference')],device_pids=[123],device_idle=False,phase='generating')
    descriptions=[]
    def describe(identity):
        descriptions.append(identity)
        return dict(name='test-tpu',acceleratorType='v6e-8',createTime='2026-09-08T00:00:00Z',id='12345',state='READY',
                    networkEndpoints=[{'accessConfig':{'externalIp':'192.0.2.1'}}])
    def ssh(args,**kw):
        assert args[0]=='ssh', 'Default observation must not start gcloud'
        return SimpleNamespace(returncode=0,stdout='BOARD_ACTIVITY='+json.dumps(payload),stderr='')
    monkeypatch.setattr(observer.CLOUD_READER,'describe',describe)
    monkeypatch.setattr(observer.subprocess,'run',ssh)
    result=observer.observe_run(database,RUN)
    assert result['active'] is True
    assert descriptions==[IDENTITY]
    assert writes[0][1]['observed_at']==seen
