"""Mocked production gates and ownership semantics; no cloud/service calls."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from io import BytesIO
from types import ModuleType
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import rlvr_recovery as rlvr
import fleet_dispatch as fleet
from jobman.database import Database
from jobman.external import ExternalRuns


@pytest.fixture(autouse=True)
def local_files_only(monkeypatch):
    monkeypatch.setattr(rlvr.common, 'local', lambda path: Path(path).resolve())


def complete_plan(tmp_path):
    deployment = {'contract': rlvr.CONTRACT, 'preparation_deadline_seconds': 7200,
                  'launch_barrier_seconds': 300}
    for name in ('source', 'config', 'controller_launcher'):
        path = tmp_path / name
        if name == 'config':
            path.write_bytes(rlvr.canonical(dict(source_sha256='a'*64,
                checkpoint_dir='gs://rebecca_east5/afterpretraining/rlvr/run')))
        else:
            path.write_bytes(name.encode())
        deployment[name] = dict(path=str(path), sha256=rlvr.sha(path.read_bytes()))
    plan = dict(experiment_id=rlvr.EXPERIMENT, project='vision-mix', zone='us-east5-b',
        accelerator='v6e-32', reserved_resource_id='q:0', deployment=deployment,
        starting_model={'repo_id': rlvr.BASE_MODEL, 'revision': rlvr.BASE_REVISION,
                        'tokenizer_repo_id': rlvr.TOKENIZER_MODEL,
                        'tokenizer_revision': rlvr.TOKENIZER_REVISION},
        dataset={'repo_id': rlvr.DATASET_MODEL, 'revision': rlvr.DATASET_REVISION},
        training_schedule=dict(unique_rows=9888, scheduled_rows=9888, global_prompt_batch=8, optimizer_updates=1236))
    receipt = dict(status='COMPLETE', contract=rlvr.CONTRACT,
        plan_sha256=rlvr.sha(rlvr.canonical(plan)), passed_checks=sorted(rlvr.REQUIRED_CHECKS),
        artifact_sha256={name: deployment[name]['sha256'] for name in ('source', 'config', 'controller_launcher')})
    receipt_path = tmp_path / 'validation.json'
    receipt_path.write_bytes(rlvr.canonical(receipt))
    plan['production_validation'] = dict(status='COMPLETE', receipt=dict(
        path=str(receipt_path), sha256=rlvr.sha(receipt_path.read_bytes())))
    path = tmp_path / 'plan.json'
    path.write_bytes(rlvr.canonical(plan))
    return path, plan


@pytest.mark.parametrize('artifact', ['source', 'config', 'controller_launcher'])
def test_complete_marker_is_not_enough_when_artifact_changes(tmp_path, artifact):
    path, plan = complete_plan(tmp_path)
    assert rlvr.validated_plan(path)[0] == plan
    Path(plan['deployment'][artifact]['path']).write_bytes(b'changed after validation')
    with pytest.raises(rlvr.Blocked, match='checksum changed'):
        rlvr.validated_plan(path)


def test_plan_mutation_and_self_asserted_complete_are_rejected(tmp_path):
    path, plan = complete_plan(tmp_path)
    plan['training_schedule']['optimizer_updates'] = 2
    path.write_bytes(rlvr.canonical(plan))
    with pytest.raises(rlvr.Blocked, match='production schedule mismatch'):
        rlvr.validated_plan(path)
    plan['training_schedule']['optimizer_updates'] = 1236
    plan['production_validation'] = {'status': 'COMPLETE'}
    path.write_bytes(rlvr.canonical(plan))
    with pytest.raises(rlvr.Blocked, match='missing or malformed'):
        rlvr.validated_plan(path)


@pytest.mark.parametrize(('section', 'key', 'value', 'message'), [
    ('starting_model', 'repo_id', 'allenai/Olmo-3-7B-Think-SFT', 'OLMo 3 Base'),
    ('starting_model', 'revision', '0' * 40, 'OLMo 3 Base'),
    ('dataset', 'repo_id', 'example/other-data', 'PostTraining9.8k'),
])
def test_validated_plan_cannot_substitute_sft_weights_or_other_data(
        tmp_path, section, key, value, message):
    path, plan = complete_plan(tmp_path)
    # Rebind the independent receipt so this exercises the semantic pin rather
    # than being rejected earlier as an unsigned plan mutation.
    plan[section][key] = value
    validation = plan.pop('production_validation')
    receipt_path = Path(validation['receipt']['path'])
    receipt = json.loads(receipt_path.read_bytes())
    receipt['plan_sha256'] = rlvr.sha(rlvr.canonical(plan))
    receipt_path.write_bytes(rlvr.canonical(receipt))
    validation['receipt']['sha256'] = rlvr.sha(receipt_path.read_bytes())
    plan['production_validation'] = validation
    path.write_bytes(rlvr.canonical(plan))
    with pytest.raises(rlvr.Blocked, match=message):
        rlvr.validated_plan(path)


def setup(tmp_path, monkeypatch):
    db = Database(tmp_path / 'db')
    db.register_queue(name='q', config_path='/q.yaml', config_hash='a', config_json=json.dumps(
        {'tpu': {'project': 'vision-mix', 'zone': 'us-east5-b', 'accelerator': 'v6e-32'}}))
    db.ensure_resources('q', 1, user='test')
    db.set_experiment_lifecycle(rlvr.EXPERIMENT, 'ACTIVE')
    target = dict(resource_id='q:0', tpu_name=db.resource('q:0')['tpu_name'],
        project='vision-mix', zone='us-east5-b', region='us-east5', accelerator='v6e-32',
        capacity_hold=True, job_status='RUNNING', lifecycle='ACTIVE', experiment_id=rlvr.EXPERIMENT)
    monkeypatch.setattr(rlvr, 'inventory', lambda db, **kwargs: ({'lifecycle': 'ACTIVE'}, {'q:0': target}))
    return db, target


class FakeAdapter:
    def __init__(self, state='ABSENT', fail_launch=False):
        self.state = state
        self.fail_launch = fail_launch
        self.launches = 0
        self.probes = 0
        self.progress = {}
        self.temporary=tempfile.TemporaryDirectory()
    def run_dir(self,run):
        path=Path(self.temporary.name)/run['run_id']
        path.mkdir(parents=True,exist_ok=True)
        if not (path/'plan.json').exists():
            (path/'plan.json').write_text(json.dumps(dict(accelerator='v6e-32',zone='us-east5-b')))
        return path
    def guard(self, target, run=None):
        pass
    def observe(self, target, run=None):
        self.probes += 1
        return dict(state=self.state, observed_at=rlvr.time.time(), progress=None, reports=[{}] * 8)
    def launch(self, target, run):
        self.launches += 1
        if self.fail_launch:
            raise RuntimeError('transport failure after stage may have started')
    def record_progress(self,run,progress,plan_sha256):
        self.progress[run['run_id']]=dict(completed=progress['completed'],observed_at=progress['observed_at'],
                                          run_id=run['run_id'],plan_sha256=plan_sha256)
    def last_progress(self,run,plan_sha256):
        if run['run_id'] not in self.progress:raise rlvr.Blocked('no trustworthy progress')
        return self.progress[run['run_id']]


def test_unvalidated_plan_routes_to_validation_without_production_claim(tmp_path, monkeypatch):
    db, target = setup(tmp_path, monkeypatch)
    plan_path, plan = complete_plan(tmp_path)
    plan.pop('production_validation')
    plan['reserved_resource_id'] = target['resource_id']
    plan['tpu_name'] = target['tpu_name']
    raw = rlvr.canonical(plan)
    artifacts = {name: Path(plan['deployment'][name]['path']).read_bytes()
                 for name in ('source', 'config', 'controller_launcher')}
    monkeypatch.setattr(rlvr, 'base_plan', lambda *args: (plan, raw, artifacts))
    monkeypatch.setattr(rlvr, 'validated_plan', lambda *args:
        (_ for _ in ()).throw(rlvr.Blocked('production validation absent')))
    monkeypatch.setattr(rlvr, 'capability', lambda resource: (rlvr.ADAPTER, None))
    calls = []
    monkeypatch.setattr(rlvr, 'validation_tick', lambda db, resource, adapter, launch, **kwargs:
        calls.append((resource['resource_id'], launch)) or dict(status='VALIDATING',
            reason='hardware validation started', observed_at=rlvr.time.time()))
    adapter = FakeAdapter()
    result = rlvr.tick(db, launch=True, adapter=adapter)
    assert result[0]['status'] == 'VALIDATING'
    assert calls == [('q:0', True)]
    assert adapter.probes == adapter.launches == 0
    assert ExternalRuns(db).rows() == []
    row = fleet.classify(target, dict(cloud_state='READY', observed_at=rlvr.time.time()), [])
    assert row['autostart_state'] == 'CHECKING_PREPARATION'
    assert row['adapter'] == rlvr.ADAPTER


def test_unknown_hosts_and_observe_only_never_launch(tmp_path, monkeypatch):
    db, target = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(rlvr, 'capability', lambda target: (rlvr.ADAPTER, None))
    for state, launch in [('UNKNOWN', True), ('RUNNING', True), ('ABSENT', False)]:
        adapter = FakeAdapter(state)
        rlvr.tick(db, launch=launch, adapter=adapter)
        assert adapter.launches == 0
        assert ExternalRuns(db).rows() == []


def test_uncertain_stage_launch_retains_exclusive_claim(tmp_path, monkeypatch):
    db, target = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(rlvr, 'capability', lambda target: (rlvr.ADAPTER, None))
    monkeypatch.setattr(rlvr, 'validated_plan', lambda *args: ({'production_validation': {}}, b'', {}))
    adapter = FakeAdapter(fail_launch=True)
    result = rlvr.tick(db, launch=True, adapter=adapter)
    assert result[0]['status'] == 'UNKNOWN'
    assert adapter.launches == 1
    assert ExternalRuns(db).rows()[0]['state'] == 'UNKNOWN'
    adapter.state = 'UNKNOWN'
    rlvr.tick(db, launch=True, adapter=adapter)
    assert adapter.launches == 1
    assert len(ExternalRuns(db).rows()) == 1


def test_completed_public_hf_receipt_closes_external_claim(tmp_path,monkeypatch):
    db,target=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(rlvr, 'validated_plan', lambda *args: ({'production_validation': {}}, b'', {}))
    db.register_experiment_shards(rlvr.EXPERIMENT,[rlvr.SHARD])
    run=ExternalRuns(db).claim(rlvr.EXPERIMENT,rlvr.SHARD,'q:0')
    final=dict(repo_id=rlvr.FINAL_REPO,revision='c'*40,plan_sha256='d'*64,
               resume=dict(start_step=0,checkpoint_path=None))
    adapter=FakeAdapter()
    adapter.observe=lambda *a,**k:dict(state='SUCCEEDED',observed_at=1234.0,progress=None,
                                      reports=[dict(hf_final=final),*([{}]*7)])
    rlvr.tick(db,launch=True,adapter=adapter)
    finished=ExternalRuns(db).rows()[0]
    assert finished['state']=='SUCCEEDED'
    assert finished['output_uri']==f'https://huggingface.co/{rlvr.FINAL_REPO}/tree/{"c"*40}'
    assert finished['output_checksum']==rlvr.sha(rlvr.canonical(final))


def test_positive_absence_releases_only_after_delay_and_never_cold_restarts(tmp_path, monkeypatch):
    import olmo_v6e64_partitions
    # This test mocks plan validation; compatibility is covered with real plans separately.
    monkeypatch.setattr(olmo_v6e64_partitions,'compatible_resume_plan',lambda *a:None)
    db, target = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(rlvr, 'capability', lambda target: (rlvr.ADAPTER, None))
    monkeypatch.setattr(rlvr,'validated_plan',lambda *args:({'production_validation':{}},b'',{}))
    now = [1000]
    monkeypatch.setattr(rlvr.time, 'time', lambda *args: now[0])
    adapter = FakeAdapter()
    rlvr.tick(db, launch=True, adapter=adapter)
    for moment in (1001, 1032):
        now[0] = moment
        rlvr.tick(db, launch=True, adapter=adapter)
        assert ExternalRuns(db).rows()[0]['state'] == 'UNKNOWN'
    now[0] = 1700
    rlvr.tick(db, launch=True, adapter=adapter)
    assert ExternalRuns(db).rows()[0]['state'] == 'LOST'
    result = rlvr.tick(db, launch=True, adapter=adapter)
    assert 'trustworthy progress' in result[0]['reason']
    assert adapter.launches == 1


def test_lost_attempt_with_trustworthy_progress_gets_one_recovery_claim(tmp_path,monkeypatch):
    import olmo_v6e64_partitions
    # This test mocks plan validation; compatibility is covered with real plans separately.
    monkeypatch.setattr(olmo_v6e64_partitions,'compatible_resume_plan',lambda *a:None)
    db,target=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(rlvr,'capability',lambda target:(rlvr.ADAPTER,None))
    monkeypatch.setattr(rlvr,'validated_plan',lambda *args:({'production_validation':{},'durability':{}},b'',{}))
    now=[1000];monkeypatch.setattr(rlvr.time,'time',lambda *args:now[0])
    adapter=FakeAdapter();rlvr.tick(db,launch=True,adapter=adapter)
    first=ExternalRuns(db).rows()[0]
    for moment in (1001,1032,1700):
        now[0]=moment;rlvr.tick(db,launch=True,adapter=adapter)
    assert ExternalRuns(db).rows()[0]['state']=='LOST'
    plan_sha=rlvr.sha(rlvr.canonical({'durability':{}}))
    adapter.progress[first['run_id']]=dict(run_id=first['run_id'],plan_sha256=plan_sha,
        completed=57,observed_at=1020)
    now[0]=1701;rlvr.tick(db,launch=True,adapter=adapter)
    assert adapter.launches==2 and len(ExternalRuns(db).rows())==2
    assert ExternalRuns(db).rows()[-1]['state'] in rlvr.ACTIVE
    rlvr.tick(db,launch=True,adapter=adapter)
    assert adapter.launches==2 and len(ExternalRuns(db).rows())==2


def test_guard_requires_capacity_hold_and_exact_cloud_identity(tmp_path, monkeypatch):
    db, target = setup(tmp_path, monkeypatch)
    adapter = rlvr.Adapter(db)
    adapter.guard(target)
    target['capacity_hold'] = False
    with pytest.raises(rlvr.Blocked, match='hold is not RUNNING'):
        adapter.guard(target)
    target['capacity_hold'] = True
    target['zone'] = 'europe-west4-a'
    with pytest.raises(rlvr.Blocked, match='identity changed'):
        adapter.guard(target)


def test_eight_host_activity_and_idle_are_not_inferred_from_partial_slice(tmp_path, monkeypatch):
    db, target = setup(tmp_path, monkeypatch)
    adapter = rlvr.Adapter(db)
    monkeypatch.setattr(adapter, 'cloud', lambda target: dict(
        state='READY', health='HEALTHY', networkEndpoints=[{}] * 8))
    monkeypatch.setattr(adapter, 'stage_state', lambda run: 'ABSENT')
    healthy = dict(observed_at=rlvr.time.time(), boot_id='boot', processes=[{'pid': 5}],
        assigned_work_active=True, idle=False, device_pids=[5],
        progress=dict(optimizer_updates=25, observed_at=rlvr.time.time(),
                      resume=dict(start_step=0,checkpoint_path=None)))
    reports = [copy.deepcopy(healthy) for _ in range(8)]
    monkeypatch.setattr(adapter, 'total_steps', lambda:1236)
    monkeypatch.setattr(adapter, 'probe_worker', lambda target, index, run: reports[index])
    run = dict(run_id='a' * 32)
    assert adapter.observe(target, run)['state'] == 'RUNNING'
    reports[7]['assigned_work_active'] = None
    assert adapter.observe(target, run)['state'] == 'UNKNOWN'
    assert adapter.observe(target, run)['progress'] is None
    for report in reports:
        report.update(assigned_work_active=False, processes=[], idle=True, device_pids=[])
    monkeypatch.setattr(adapter, 'stage_state', lambda run: 'ACTIVE')
    assert adapter.observe(target, run)['state'] == 'UNKNOWN'
    monkeypatch.setattr(adapter, 'stage_state', lambda run: 'ABSENT')
    assert adapter.observe(target, run)['state'] == 'ABSENT'


def test_remote_probe_source_is_valid_and_uses_rlvr_identity():
    compile('REQUEST={}\n' + rlvr.PROBE, '<rlvr-probe>', 'exec')
    assert 'JOBMAN_RLVR_RUN_ID' in rlvr.PROBE
    assert 'JOBMAN_SHARED_RUN_ID' not in rlvr.PROBE
    # An unrelated same-user process can deny /proc/environ under ptrace
    # restrictions. Exact device ownership still decides idleness, so this
    # must not abort the entire eight-host observation barrier.
    assert 'except (OSError,UnicodeError):continue' in rlvr.PROBE


def test_recovery_selector_uses_only_exact_objects_and_fails_without_receipt(tmp_path):
    compile('REQUEST={}\n'+rlvr.RECOVERY_SELECTOR,'<recovery-selector>','exec')
    lowered=rlvr.RECOVERY_SELECTOR.lower()
    assert 'list_blobs' not in lowered and '.list(' not in lowered and 'gcloud storage ls' not in lowered
    adapter=rlvr.Adapter.__new__(rlvr.Adapter)
    adapter.total_steps=lambda:1236
    adapter.ssh=lambda *a,**k:'no verified marker\n'
    with pytest.raises(rlvr.Blocked,match='did not return'):
        adapter.select_recovery_checkpoint(dict(zone='us-east5-b'),dict(previous_run_id='a'*32,last_trustworthy_progress=57,
            allowed_producer_run_ids=['a'*32]),
            'gs://rebecca_east5/x','b'*64,'/venv/bin/python')


def test_recovery_selector_rejects_ambiguous_present_marker(monkeypatch):
    class NotFound(Exception):pass
    raw=json.dumps(dict(version=1,status='COMPLETE',plan_sha256='b'*64,optimizer_updates=50,
        checkpoint_path='gs://rebecca_east5/x/attempts/'+'c'*32+'/run-50',
        marker_uri='gs://rebecca_east5/x/attempts/'+'c'*32+'/jobman-checkpoint-receipts/run-50.json',
        producer_run_id='c'*32)).encode()
    class Blob:
        generation=7
        def reload(self):return None
        def download_as_bytes(self,**kwargs):assert kwargs=={'if_generation_match':7};return raw
    bucket=SimpleNamespace(location='US-EAST5',blob=lambda name:Blob())
    storage=ModuleType('google.cloud.storage');storage.Client=lambda **kw:SimpleNamespace(get_bucket=lambda name:bucket)
    cloud=ModuleType('google.cloud');cloud.storage=storage
    google=ModuleType('google');google.cloud=cloud
    exceptions=ModuleType('google.api_core.exceptions');exceptions.NotFound=NotFound
    api_core=ModuleType('google.api_core');api_core.exceptions=exceptions
    for name,module in [('google',google),('google.cloud',cloud),('google.cloud.storage',storage),
                        ('google.api_core',api_core),('google.api_core.exceptions',exceptions)]:
        monkeypatch.setitem(sys.modules,name,module)
    monkeypatch.setattr('urllib.request.urlopen',lambda *a,**k:BytesIO(b'projects/p/zones/us-east5-b'))
    request=dict(zone='us-east5-b',checkpoint_dir='gs://rebecca_east5/x',plan_sha256='b'*64,candidates=[50,25],
        previous_run_id='a'*32,last_trustworthy_progress=57,allowed_producer_run_ids=['a'*32])
    with pytest.raises(RuntimeError,match='ambiguous or invalid'):
        exec('REQUEST='+repr(request)+'\n'+rlvr.RECOVERY_SELECTOR,{})


def test_recovery_selector_fails_closed_on_two_valid_ancestor_markers(monkeypatch):
    class NotFound(Exception):pass
    class Blob:
        generation=7
        def __init__(self,name):self.name=name
        def reload(self):return None
        def download_as_bytes(self,**kwargs):
            producer=self.name.split('/attempts/',1)[1].split('/',1)[0]
            checkpoint='gs://rebecca_east5/x/attempts/'+producer+'/run-50'
            marker='gs://rebecca_east5/'+self.name
            return json.dumps(dict(version=1,status='COMPLETE',plan_sha256='b'*64,
                optimizer_updates=50,checkpoint_path=checkpoint,marker_uri=marker,
                producer_run_id=producer)).encode()
    bucket=SimpleNamespace(location='US-EAST5',blob=lambda name:Blob(name))
    storage=ModuleType('google.cloud.storage');storage.Client=lambda **kw:SimpleNamespace(get_bucket=lambda name:bucket)
    cloud=ModuleType('google.cloud');cloud.storage=storage
    google=ModuleType('google');google.cloud=cloud
    exceptions=ModuleType('google.api_core.exceptions');exceptions.NotFound=NotFound
    api_core=ModuleType('google.api_core');api_core.exceptions=exceptions
    for name,module in [('google',google),('google.cloud',cloud),('google.cloud.storage',storage),
                        ('google.api_core',api_core),('google.api_core.exceptions',exceptions)]:
        monkeypatch.setitem(sys.modules,name,module)
    monkeypatch.setattr('urllib.request.urlopen',lambda *a,**k:BytesIO(b'projects/p/zones/us-east5-b'))
    request=dict(zone='us-east5-b',checkpoint_dir='gs://rebecca_east5/x',plan_sha256='b'*64,candidates=[50],
        previous_run_id='b'*32,last_trustworthy_progress=57,
        allowed_producer_run_ids=['a'*32,'b'*32])
    with pytest.raises(RuntimeError,match='multiple LOST ancestors'):
        exec('REQUEST='+repr(request)+'\n'+rlvr.RECOVERY_SELECTOR,{})


def test_stage_rechecks_all_hosts_after_prepare_and_never_replays_uncertain_prepare(tmp_path, monkeypatch):
    db, target = setup(tmp_path, monkeypatch)
    path, plan = complete_plan(tmp_path)
    db.register_experiment_shards(rlvr.EXPERIMENT, [rlvr.SHARD])
    run = ExternalRuns(db).claim(rlvr.EXPERIMENT, rlvr.SHARD, 'q:0')
    adapter = rlvr.Adapter(db)
    commands = []
    monkeypatch.setattr(rlvr.subprocess, 'run', lambda command, **kw: commands.append(command))
    adapter.launch(target, run, path)
    assert commands[0][0] == 'systemd-run'
    directory = adapter.run_dir(run)
    observed = iter([
        dict(state='ABSENT', reports=[{'boot_id': 'original'}] * 8),
        dict(state='ABSENT', reports=[{'boot_id': 'replacement'}] * 8),
    ])
    monkeypatch.setattr(adapter, 'observe', lambda resource: next(observed))
    monkeypatch.setattr(rlvr, 'Adapter', lambda db, **kwargs: adapter)
    with pytest.raises(rlvr.Blocked, match='Workers changed'):
        rlvr.stage(directory / 'context.json', db)
    assert [command[3] for command in commands[1:]] == ['prepare']
    with pytest.raises(rlvr.Blocked, match='already attempted'):
        rlvr.stage(directory / 'context.json', db)
    assert len(commands) == 2


def test_probe_finds_exact_current_user_token_pid_start_and_boot(tmp_path, monkeypatch, capsys):
    proc = tmp_path / 'proc'
    owner = proc / '4242'
    owner.mkdir(parents=True)
    token = 'a' * 32
    (owner / 'environ').write_bytes(('JOBMAN_RLVR_RUN_ID=' + token + '\0').encode())
    (owner / 'stat').write_text('4242 (python trainer) S ' + ' '.join(['0'] * 18 + ['123']))
    boot = proc / 'sys/kernel/random/boot_id'
    boot.parent.mkdir(parents=True)
    boot.write_text('original-boot')
    dev = tmp_path / 'vfio'
    dev.mkdir()
    for index in range(4):
        (dev / str(index)).touch()
    paths = {'/proc': proc, '/proc/sys/kernel/random/boot_id': boot, '/dev/vfio': dev,
             rlvr.REMOTE: tmp_path / 'remote'}
    monkeypatch.setattr(rlvr.subprocess, 'check_output', lambda *a, **k: 'ext4\n')
    import urllib.request
    monkeypatch.setattr(urllib.request, 'urlopen', lambda *a, **k: SimpleNamespace(read=lambda *args: b'projects/1/zones/us-east5-b'))
    namespace = dict(REQUEST=dict(zone='us-east5-b', family='vfio', chips=4, run_id=token,
                                 files={}, expected_identities=[]),
                     Path=lambda path: paths.get(str(path), Path(path)), device_pids=lambda *a: [4242])
    exec(rlvr.PROBE.replace('from pathlib import Path', ''), namespace)
    output = json.loads(capsys.readouterr().out.split('RLVR_PROBE=', 1)[1])
    assert output['processes'] == [{'pid': 4242, 'start_ticks': '123', 'kind': 'evaluator'}]
    assert output['boot_id'] == 'original-boot'
    assert output['assigned_work_active'] is True
    assert output['idle'] is False


def test_preparation_and_fresh_launch_barrier_have_separate_validated_deadlines(tmp_path, monkeypatch):
    now = [1000]
    monkeypatch.setattr(rlvr.time, 'time', lambda *args: now[0])
    db, target = setup(tmp_path, monkeypatch)
    path, plan = complete_plan(tmp_path)
    db.register_experiment_shards(rlvr.EXPERIMENT, [rlvr.SHARD])
    run = ExternalRuns(db).claim(rlvr.EXPERIMENT, rlvr.SHARD, 'q:0')
    adapter = rlvr.Adapter(db)
    commands = []
    def execute(command, **kwargs):
        commands.append(command)
        if '--phase' in command and command[3] == 'prepare':
            now[0] = 5000
    monkeypatch.setattr(rlvr.subprocess, 'run', execute)
    adapter.launch(target, run, path)
    directory = adapter.run_dir(run)
    monkeypatch.setattr(adapter, 'observe', lambda resource: dict(state='ABSENT', reports=[{'boot_id': 'same'}] * 8))
    monkeypatch.setattr(rlvr, 'Adapter', lambda db, **kwargs: adapter)
    rlvr.stage(directory / 'context.json', db)
    preparation = json.loads((directory / 'context.json').read_text())
    launch = json.loads((directory / 'launch-context.json').read_text())
    assert preparation['deadline'] == 8200
    assert launch['deadline'] == 5300
    assert launch['preparation_deadline'] == 8200
    assert commands[-1][-1] == str(directory / 'launch-context.json')


def test_recovery_rechecks_all_host_boots_after_marker_selection(tmp_path,monkeypatch):
    db,target=setup(tmp_path,monkeypatch)
    path,_=complete_plan(tmp_path)
    db.register_experiment_shards(rlvr.EXPERIMENT,[rlvr.SHARD])
    run=ExternalRuns(db).claim(rlvr.EXPERIMENT,rlvr.SHARD,'q:0')
    pending=dict(mode='recovery-pending',previous_run_id='b'*32,
                 last_trustworthy_progress=57,allowed_producer_run_ids=['b'*32])
    adapter=rlvr.Adapter(db);commands=[]
    monkeypatch.setattr(rlvr.subprocess,'run',lambda command,**kw:commands.append(command))
    adapter.launch(target,dict(run,_resume=pending),path)
    directory=adapter.run_dir(run)
    observations=iter([
        dict(state='ABSENT',reports=[{'boot_id':'same'}]*8),
        dict(state='ABSENT',reports=[{'boot_id':'same'}]*8),
        dict(state='ABSENT',reports=[{'boot_id':'replaced'}]*8),
    ])
    monkeypatch.setattr(adapter,'observe',lambda resource:next(observations))
    monkeypatch.setattr(adapter,'select_recovery_checkpoint',lambda *a,**k:dict(
        mode='resume',start_step=50,
        checkpoint_path='gs://rebecca_east5/afterpretraining/rlvr/run/attempts/'+'b'*32+'/run-50',
        marker_uri='gs://rebecca_east5/afterpretraining/rlvr/run/attempts/'+'b'*32+'/jobman-checkpoint-receipts/run-50.json',
        marker_generation=7,marker_sha256='c'*64,producer_run_id='b'*32,
        previous_run_id='b'*32,allowed_producer_run_ids=['b'*32,
        ],last_trustworthy_progress=57,selected_at=123.0))
    monkeypatch.setattr(rlvr,'Adapter',lambda db, **kwargs:adapter)
    with pytest.raises(rlvr.Blocked,match='changed after checkpoint selection'):
        rlvr.stage(directory/'context.json',db)
    phases=[command[3] for command in commands[1:] if '--phase' in command]
    assert phases==['prepare']
    assert not (directory/'launch-intent.json').exists()
