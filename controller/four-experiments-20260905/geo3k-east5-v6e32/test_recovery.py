"""Meaningful ownership, failure fencing, and regional restore checks."""
import importlib.util
import ast
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,'/home/rebecca/repo/jobman')
sys.path.insert(0,str(Path(__file__).parent))
spec=importlib.util.spec_from_file_location('geo3k_recovery_under_test',Path(__file__).with_name('recovery.py'))
recovery=importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)
from jobman.external import ExternalRuns
from tests.test_board import make_database


def receipt(step=20):
    return {'step':step,'rollout_step':step//4,'region':'us-east5','bucket':'rebecca_east5',
            'object':f'{recovery.PREFIX}/checkpoint-{step:06d}.tar','sha256':'a'*64,
            'generation':'123','bytes':19000000000}


class FakeAdapter:
    def __init__(self):
        self.state='RUNNING'
        self.fail=False
        self.started=[]
        self.probes=[]
        self.saved=receipt()
        self.plans={}

    def probe(self,resource,token=None):
        self.probes.append((resource['tpu_name'],token))
        if self.fail:raise RuntimeError('SSH timeout')
        state=self.state if token else 'ABSENT'
        return {'state':state,'detail':'Fresh probe','observed_at':recovery.time.time(),
                'reports':[{'host':f'worker-{i}','observed_at':recovery.time.time(),
                            'processes':[{'pid':1,'start_ticks':'100'}] if state=='RUNNING' else [],'idle':state=='ABSENT',
                            'locks_free':state=='ABSENT','complete':False,'optimizer_updates':12} for i in range(8)]}

    def restart_observation(self,*args):return None
    def retain(self,observation):pass
    def receipt(self):return self.saved
    def advance(self,*args):return None
    def plan(self,token):return self.plans.get(token)
    def bootstrap(self,resource,run,receipt):self.started.append(run)
    def mutation_guard(self,resource):pass


def context(tmp_path,monkeypatch):
    db=make_database(tmp_path)
    db.set_experiment_lifecycle('experiment','ACTIVE')
    db.register_experiment_shards('experiment',[recovery.SHARD])
    adapter=FakeAdapter()
    resource={'resource_id':'q:0','tpu_name':db.resource('q:0')['tpu_name'],
              'region':'us-east5','accelerator':'v6e-32','job_status':'RUNNING','job_id':'hold'}
    snapshot={'experiments':[{'experiment_id':'experiment','lifecycle':'ACTIVE',
              'assigned_resources':[resource], 'jobs':[{'job_id':'hold','role':'CAPACITY_REQUEST'}]}]}
    monkeypatch.setattr(recovery,'EXPERIMENT','experiment')
    monkeypatch.setattr(recovery,'Adapter',lambda d:adapter)
    monkeypatch.setattr(recovery,'load_registry',lambda p:None)
    monkeypatch.setattr(recovery,'build_snapshot',lambda *args:snapshot)
    return db,adapter,resource


def test_receipt_rejects_validation_other_region_and_corruption():
    assert recovery.receipt_valid(receipt())
    for fields in ({'step':1},{'step':True},{'region':'europe-west4'},
                   {'bucket':'rebecca_europe_west4'}, {'object':'other/production/checkpoint-000020.tar'},
                   {'sha256':'not-a-digest'}, {'rollout_step':None}):
        assert not recovery.receipt_valid(dict(receipt(),**fields))


def test_active_and_unknown_never_launch_duplicate(tmp_path,monkeypatch):
    db,adapter,_=context(tmp_path,monkeypatch)
    run=ExternalRuns(db).claim('experiment',recovery.SHARD,'q:0')
    recovery.tick(db,launch=True)
    assert ExternalRuns(db).rows()[0]['state']=='RUNNING'
    adapter.fail=True
    recovery.tick(db,launch=True)
    assert ExternalRuns(db).rows()[0]['state']=='UNKNOWN'
    assert not adapter.started
    assert ExternalRuns(db).rows()[0]['claim_token']==run['claim_token']


def test_loss_requires_two_positive_probes_and_age_then_one_new_claim(tmp_path,monkeypatch):
    db,adapter,_=context(tmp_path,monkeypatch)
    clock=[1000.0]
    monkeypatch.setattr(recovery.time,'time',lambda:clock[0])
    store=ExternalRuns(db)
    original=store.claim('experiment',recovery.SHARD,'q:0')
    adapter.state='ABSENT'
    recovery.tick(db,launch=True)
    clock[0]=1035
    recovery.tick(db,launch=True)
    assert not adapter.started
    clock[0]=1700
    recovery.tick(db,launch=True)
    assert len(adapter.started)==1
    assert adapter.started[0]['claim_token']!=original['claim_token']
    assert store.rows()[0]['state']=='LOST'
    assert store.rows()[1]['state']=='LAUNCHING'


def test_dry_run_confirms_loss_but_never_starts_or_prepares(tmp_path,monkeypatch):
    db,adapter,_=context(tmp_path,monkeypatch)
    clock=[1000.0]
    monkeypatch.setattr(recovery.time,'time',lambda:clock[0])
    ExternalRuns(db).claim('experiment',recovery.SHARD,'q:0')
    adapter.state='ABSENT'
    recovery.tick(db,launch=False)
    clock[0]=1700
    rows=recovery.tick(db,launch=False)
    assert any(r['status']=='READY_FOR_RECOVERY' for r in rows)
    assert not adapter.started


def test_no_receipt_never_restarts_from_pretrained(tmp_path,monkeypatch):
    db,adapter,_=context(tmp_path,monkeypatch)
    adapter.saved=None
    rows=recovery.tick(db,launch=True)
    assert rows[0]['status']=='BLOCKED_NO_RECOVERABLE_PRODUCTION_CHECKPOINT'
    assert not adapter.started

def test_explicit_fresh_request_allows_step_zero_without_old_receipt(tmp_path,monkeypatch):
    db,adapter,_=context(tmp_path,monkeypatch)
    adapter.saved=None
    adapter.fresh_requested=lambda: {'mode':'fresh','start_step':0}
    rows=recovery.tick(db,launch=True)
    assert len(adapter.started)==1
    assert next(r for r in rows if r['status']=='PREPARING')['resume_step']==0


def test_changed_slot_name_probes_original_claim_not_new_node(tmp_path,monkeypatch):
    db,adapter,resource=context(tmp_path,monkeypatch)
    run=ExternalRuns(db).claim('experiment',recovery.SHARD,'q:0')
    resource['tpu_name']='newly-requested-node'
    recovery.tick(db,launch=True)
    assert adapter.probes==[(run['tpu_name'],run['claim_token'])]
    assert not adapter.started


def test_bootstrap_transport_error_preserves_claim(tmp_path,monkeypatch):
    db,adapter,_=context(tmp_path,monkeypatch)
    clock=[1000.0]
    monkeypatch.setattr(recovery.time,'time',lambda:clock[0])
    ExternalRuns(db).claim('experiment',recovery.SHARD,'q:0')
    adapter.state='ABSENT'
    recovery.tick(db,launch=False)
    clock[0]=1700
    def uncertain(*args):raise RuntimeError('Remote may have started')
    adapter.bootstrap=uncertain
    recovery.tick(db,launch=True)
    assert ExternalRuns(db).rows()[-1]['state']=='UNKNOWN'
    assert len(ExternalRuns(db).rows())==2


def test_subprocess_error_reports_actionable_output_not_rendered_command():
    error = recovery.subprocess.CalledProcessError(
        75, ['gcloud', '--command=' + 'x' * 5000],
        output='NFS_DEPENDENCY={"state":"BLOCKED_DEPENDENCY"}',
        stderr='worker 3 package manager busy',
    )
    detail = recovery.error_detail(error)
    assert detail == ('Command exited 75; stderr: worker 3 package manager busy; '
                      'stdout: NFS_DEPENDENCY={"state":"BLOCKED_DEPENDENCY"}')
    assert '--command=' not in detail


def test_cloud_permission_failure_is_not_absence(monkeypatch):
    adapter=object.__new__(recovery.Adapter)
    adapter.db=SimpleNamespace(resource_observation_identity=lambda rid:dict(
        tpu_name='old-node',project='vision-mix',zone=recovery.ZONE,accelerator='v6e-32'))
    result=SimpleNamespace(returncode=1,stderr='PERMISSION_DENIED: requested node not found',stdout='')
    monkeypatch.setattr(recovery.subprocess,'run',lambda *a,**k:result)
    with pytest.raises(RuntimeError,match='unknown'):
        adapter.cloud({'resource_id':'q:0','tpu_name':'old-node'})


def test_cloud_old_node_never_refreshes_new_slot(monkeypatch):
    adapter=object.__new__(recovery.Adapter)
    writes=[]
    adapter.db=SimpleNamespace(resource_observation_identity=lambda rid:{'tpu_name':'new-node'},
                               record_resource_observation=lambda *a,**k:writes.append(k))
    info={'state':'READY','acceleratorType':'v6e-32','networkEndpoints':[{}]*8}
    monkeypatch.setattr(recovery.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout=json.dumps(info)))
    with pytest.raises(RuntimeError,match='identity changed before'):
        adapter.cloud({'resource_id':'q:0','tpu_name':'old-node'})
    assert not writes


@pytest.mark.parametrize('changed_field', ['generation', 'config_hash', 'queue_name'])
def test_cloud_generation_replacement_during_probe_never_returns_ready(monkeypatch, changed_field):
    adapter=object.__new__(recovery.Adapter)
    identity=dict(tpu_name='same-node',project='vision-mix',zone=recovery.ZONE,
                  accelerator='v6e-32',generation=1,config_hash='original',queue_name='q')
    current=dict(identity)
    writes=[]
    probes=[]
    def record(*args,**kwargs):
        writes.append(kwargs)
        return kwargs['expected_identity']==current
    adapter.db=SimpleNamespace(resource_observation_identity=lambda rid:dict(current),
                               record_resource_observation=record)
    def probe(*args,**kwargs):
        probes.append(args)
        current[changed_field]=2 if changed_field=='generation' else 'replacement'
        info=dict(name='projects/vision-mix/locations/'+recovery.ZONE+'/nodes/same-node',
                  state='READY',acceleratorType='v6e-32',networkEndpoints=[{}]*8)
        return SimpleNamespace(returncode=0,stdout=json.dumps(info))
    monkeypatch.setattr(recovery.subprocess,'run',probe)
    with pytest.raises(recovery.CloudResourceIdentityChanged,match='changed during'):
        adapter.cloud({'resource_id':'q:0','tpu_name':'same-node'})
    assert len(probes)==len(writes)==1
    assert writes[0]['expected_identity']==identity



def cloud_context(tmp_path):
    # Real monotonic observation storage; only the cloud transport is mocked.
    db=make_database(tmp_path,zone='europe-west4-a',accelerator='v6e-8')
    config=json.loads(db.queue('q')['config_json'])
    config['tpu']['project']='vision-mix'
    db.register_queue(name='q',config_path='/q.yaml',config_json=json.dumps(config),config_hash='geo3k-test')
    adapter=object.__new__(recovery.Adapter)
    adapter.db=db
    resource=dict(resource_id='q:0',tpu_name=db.resource('q:0')['tpu_name'],zone='europe-west4-a',accelerator='v6e-8')
    info=dict(name='projects/vision-mix/locations/europe-west4-a/nodes/'+resource['tpu_name'],
              state='READY',acceleratorType='v6e-8',networkEndpoints=[{}])
    return db,adapter,resource,info


@pytest.mark.parametrize('first_response', ['READY','NOT_FOUND'])
def test_cloud_superseded_probe_retries_fresh_without_overwriting_newer_evidence(tmp_path,monkeypatch,first_response):
    db,adapter,resource,info=cloud_context(tmp_path)
    identity=db.resource_observation_identity('q:0')
    clock=[1000.]
    calls=[]
    monkeypatch.setattr(recovery.time,'time',lambda:clock[0])
    def probe(*args,**kwargs):
        calls.append((args,kwargs))
        if len(calls)==1:
            assert db.record_resource_observation('q:0',vm_state='CREATING',queued_resource_state='UNKNOWN',
                observed_at=1001.,expected_identity=identity)
            clock[0]=1002.
            if first_response=='NOT_FOUND':
                return SimpleNamespace(returncode=1,stdout='',stderr=
                    '(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND: '+info['name'])
        else:
            # The rejected first response must not replace the newer evidence.
            retained=dict(db.resource_observations()['q:0'])
            assert retained['observed_at']==1001. and retained['vm_state']=='CREATING'
        return SimpleNamespace(returncode=0,stdout=json.dumps(info))
    monkeypatch.setattr(recovery.subprocess,'run',probe)
    assert adapter.cloud(resource)==info
    assert len(calls)==2 and calls[0]==calls[1]
    persisted=dict(db.resource_observations()['q:0'])
    assert persisted['observed_at']==1002. and persisted['vm_state']=='READY'
    assert json.loads(persisted['identity_json'])==identity


def test_cloud_three_timestamp_races_fail_closed_with_newer_evidence_retained(tmp_path,monkeypatch):
    db,adapter,resource,info=cloud_context(tmp_path)
    identity=db.resource_observation_identity('q:0')
    clock=[1000.]
    calls=[]
    monkeypatch.setattr(recovery.time,'time',lambda:clock[0])
    def probe(*args,**kwargs):
        calls.append(clock[0])
        assert db.record_resource_observation('q:0',vm_state='CREATING',queued_resource_state='UNKNOWN',
            observed_at=clock[0]+1,expected_identity=identity)
        clock[0]+=2
        return SimpleNamespace(returncode=0,stdout=json.dumps(info))
    monkeypatch.setattr(recovery.subprocess,'run',probe)
    with pytest.raises(recovery.CloudObservationSuperseded,match='all 3 fresh probes'):
        adapter.cloud(resource)
    assert calls==[1000.,1002.,1004.]
    retained=dict(db.resource_observations()['q:0'])
    assert retained['observed_at']==1005. and retained['vm_state']=='CREATING'


def test_cloud_identity_change_between_timestamp_retry_attempts_aborts_before_second_probe(monkeypatch):
    identity=dict(tpu_name='same-node',project='vision-mix',zone=recovery.ZONE,accelerator='v6e-32',generation=1)
    identities=iter([identity,identity,dict(identity,generation=2)])
    adapter=object.__new__(recovery.Adapter)
    adapter.db=SimpleNamespace(resource_observation_identity=lambda _:dict(next(identities)),
        record_resource_observation=lambda *args,**kwargs:False)
    info=dict(name='projects/vision-mix/locations/'+recovery.ZONE+'/nodes/same-node',
        state='READY',acceleratorType='v6e-32',networkEndpoints=[{}]*8)
    calls=[]
    def probe(*args,**kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=0,stdout=json.dumps(info))
    monkeypatch.setattr(recovery.subprocess,'run',probe)
    with pytest.raises(recovery.CloudResourceIdentityChanged,match='before retry'):
        adapter.cloud({'resource_id':'q:0','tpu_name':'same-node'})
    assert len(calls)==1


def test_partial_workers_and_failed_entry_are_unknown(monkeypatch,tmp_path):
    adapter=object.__new__(recovery.Adapter)
    adapter.state=tmp_path
    monkeypatch.setattr(adapter,'cloud',lambda r:{'state':'READY'})
    reports=[{'host':f'worker-{n}','observed_at':recovery.time.time(),'processes':[1],
                  'failed_entry':n==0,'idle':False,'locks_free':False,'progress_scan':{'cursor':None}} for n in range(8)]
    monkeypatch.setattr(adapter,'ssh',lambda *a,**k:'\n'.join('FLEET_GEO3K='+json.dumps(r) for r in reports))
    assert adapter.probe({'tpu_name':'node'},'token')['state']=='UNKNOWN'
    reports.pop()
    with pytest.raises(RuntimeError,match='Incomplete'):
        adapter.probe({'tpu_name':'node'},'token')


def test_resume_script_requires_claim_deadline_both_counters_and_full_state():
    script=Path(__file__).with_name('resume.sh').read_text()
    assert 'checkpoint.resume_from=' in script and 'checkpoint.resume_step=$step' in script
    assert 'GEO3K_RECOVERY_ROLLOUT_STEP' in script
    assert 'test "$(date +%s)" -lt "$deadline"' in script
    assert '/validation' not in script


def test_generated_bootstrap_pins_runtime_with_real_newlines_and_no_gcs_index(tmp_path,monkeypatch):
    adapter=object.__new__(recovery.Adapter)
    adapter.state=tmp_path/'controller'
    monkeypatch.setattr(adapter,'mutation_guard',lambda resource:None)
    commands=[]
    monkeypatch.setattr(adapter,'ssh',lambda r,command,**kwargs:commands.append(command))
    monkeypatch.setattr(recovery.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0))
    adapter.bootstrap({'tpu_name':'mock-node','resource_id':'q:0'},{'claim_token':'abc'},receipt())
    shell=shlex.split(commands[-1])[3]
    assert 'storage.googleapis.com' not in shell
    assert '--default-index https://pypi.org/simple' in shell
    # Parse the actual quoted Python payloads emitted to SSH, not a second
    # copy of the implementation. Compile all of them before using the first
    # local-only lock-generation script in an isolated temporary directory.
    tokens=shlex.split(shell)
    snippets=[tokens[i+1] for i,token in enumerate(tokens[:-1]) if token=='-c']
    for source in snippets:
        compile(source,'<generated-bootstrap>','exec')
    lock_code=next(source for source in snippets if 'fleet-runtime-constraints.txt' in source)
    lock_code=lock_code.replace(recovery.ROOT,str(tmp_path))
    (tmp_path/'deployed-versions.json').write_bytes((recovery.HERE/'deployed-versions.json').read_bytes())
    stale=tmp_path/('fleet-prepared-'+recovery.SOURCE+'.json')
    stale.write_text('{}')
    exec(compile(lock_code,'<isolated-lock-setup>','exec'),{})
    assert not stale.exists()
    expected=json.loads((tmp_path/'deployed-versions.json').read_text())
    lines=(tmp_path/'fleet-runtime-constraints.txt').read_text().splitlines()
    assert len(lines)==len(expected)
    assert 'orbax-checkpoint==0.12.4' in lines
    assert 'jax==0.9.2' in lines
    requirements=(tmp_path/'fleet-runtime-requirements.txt').read_text().splitlines()
    assert len(requirements)==len(expected)-2
    assert not any(line.startswith(('qwen3vl-tpu==','google-tunix==')) for line in requirements)

    import io,tarfile
    verify=next(source for source in snippets if 'Immutable source differs' in source).replace(recovery.ROOT,str(tmp_path))
    source_root=tmp_path/('source-'+recovery.SOURCE)
    source_root.mkdir()
    archive_path=tmp_path/('source-'+recovery.SOURCE+'.tar.gz')
    with tarfile.open(archive_path,'w:gz') as archive:
        for name,data in [('qwen3vl/model.py',b'original source'),('vendor/tunix/google_tunix.egg-info/SOURCES.txt',b'generated old')]:
            item=tarfile.TarInfo(name);item.size=len(data);archive.addfile(item,io.BytesIO(data))
            target=source_root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    (source_root/'vendor/tunix/google_tunix.egg-info/SOURCES.txt').write_text('generated new')
    exec(compile(verify,'<verify-packaging-only-change>','exec'),{})
    (source_root/'qwen3vl/model.py').write_text('tampered source')
    with pytest.raises(AssertionError,match='Immutable source differs'):
        exec(compile(verify,'<reject-source-change>','exec'),{})



def test_generated_restore_gates_bucket_and_exact_receipt_before_payload(monkeypatch,tmp_path):
    adapter=object.__new__(recovery.Adapter)
    adapter.state=tmp_path
    monkeypatch.setattr(adapter,'mutation_guard',lambda resource:None)
    commands=[]
    monkeypatch.setattr(adapter,'ssh',lambda r,command,**kwargs:commands.append(command))
    transfers=[]
    monkeypatch.setattr(recovery.subprocess,'run',lambda args,**k:(transfers.append(args) or SimpleNamespace(returncode=0)))
    plan={'stage':'PREPARING','receipt':receipt()}
    adapter.start_restore({'tpu_name':'mock-node'}, {'claim_token':'abc'}, plan)
    copied={Path(value).name for value in transfers[0]}
    assert {'grouped_state.py','grouped_decode.py','grouped_sampler.py','sampler_phases.py',
            'grouped_benchmark.py','grouped_tuning.py'} <= copied
    shell=shlex.split(commands[-1])[3]
    tokens=shlex.split(shell)
    code=tokens[tokens.index('-c')+1]
    compile(code,'<generated-restore>','exec')
    payload=[]
    archive=SimpleNamespace(region=lambda:'europe-west4',
                            restore=lambda *a:payload.append(a),checked_bucket=lambda *a:None)
    monkeypatch.setitem(sys.modules,'checkpoint_archive',archive)
    monkeypatch.setitem(sys.modules,'google',SimpleNamespace())
    monkeypatch.setitem(sys.modules,'google.cloud',SimpleNamespace(storage=SimpleNamespace(Client=lambda:None)))
    with pytest.raises(AssertionError):exec(code,{})
    assert not payload


def test_metadata_requires_all_eight_actual_device_owners_and_production():
    reports=[{'host':f'w-{i}','processes':[{'pid':10+i,'start_ticks':'100'}],
              'device_pids':[10+i],'assigned_work_active':True,'observed_at':1000+i,
              'optimizer_updates':12+i} for i in range(8)]
    observation={'state':'RUNNING','reports':reports,'observed_at':1000}
    run={'run_id':'claim'}
    detail=recovery.observation_detail(run,observation,'production')
    assert detail['run_id']=='claim' and detail['assigned_work_active'] is True
    assert detail['workers_observed']==8 and detail['progress']['completed']==12
    assert detail['progress_observed_at']==1000
    assert recovery.observation_detail(run,observation,'preparing')['assigned_work_active'] is False
    # Mere process presence or integer-PID overlap is not enough: remote
    # start-tick revalidation explicitly rejected this host's ownership.
    reports[0]['assigned_work_active']=False
    assert recovery.observation_detail(run,observation,'production')['assigned_work_active'] is False
    reports[0]['assigned_work_active']=None
    assert recovery.observation_detail(run,observation,'production')['assigned_work_active'] is None
    reports[0]['optimizer_updates']=None
    detail=recovery.observation_detail(run,observation,'production')
    assert detail['progress']['completed'] is None and detail['progress_observed_at'] is None
    reports.pop()
    assert recovery.observation_detail(run,observation,'production')['assigned_work_active'] is None


def test_incremental_progress_survives_verbose_rollouts_and_split_lines(tmp_path):
    log=tmp_path/'production.log'
    log.write_text('startup\n'*50+'INFO:qwen3vl.grpo.runner:[resume] restored total_updates=20 rollout_step=5\n'
                   +'INFO:qwen3vl.grpo.runner:[step 6] optimizer_step=24 loss=0.5\n')
    identity={'token':'claim','owners':[{'pid':1,'start_ticks':'10'}]}
    first=recovery.scan_optimizer_progress(log,None,identity)
    assert first['completed']==24
    with log.open('a') as stream:
        stream.write(('INFO:qwen3vl.sampler:verbose rollout\n'*5000)
                     +'INFO:qwen3vl.grpo.runner:[step 7] optimizer_step=25 iteration=1/4\n')
    later=recovery.scan_optimizer_progress(log,first['cursor'],identity)
    assert later['completed']==24  # completion no longer fits the old 128KiB tail
    with log.open('a') as stream:stream.write('INFO:qwen3vl.grpo.runner:[step 7] optimizer_step=28 lo')
    partial=recovery.scan_optimizer_progress(log,later['cursor'],identity)
    assert partial['completed']==24
    with log.open('a') as stream:stream.write('ss=0.4\n')
    final=recovery.scan_optimizer_progress(log,partial['cursor'],identity)
    assert final['completed']==28 and final['source']=='optimizer-completed'


def test_incremental_progress_catchup_rotation_and_owner_change(tmp_path):
    log=tmp_path/'production.log'
    log.write_text('startup\n'*50+'INFO:qwen3vl.grpo.runner:[step 6] optimizer_step=24 loss=0.5\n')
    identity={'owners':[1]}
    part=recovery.scan_optimizer_progress(log,None,identity,limit=300)
    assert part['completed'] is None and not part['caught_up']
    ready=recovery.scan_optimizer_progress(log,part['cursor'],identity)
    assert ready['completed']==24
    # A cursor format upgrade must rescan the same owner's existing evidence,
    # not mistake additional metadata for a new process and discard progress.
    old=dict(ready['cursor'],key={k:v for k,v in ready['cursor']['key'].items() if k!='schema_version'},completed=None)
    assert recovery.scan_optimizer_progress(log,old,identity)['completed']==24
    changed=recovery.scan_optimizer_progress(log,ready['cursor'],{'owners':[2]})
    assert changed['completed'] is None
    with log.open('a') as stream:stream.write('INFO:qwen3vl.grpo.runner:[resume] restored total_updates=20 rollout_step=5\n')
    restored=recovery.scan_optimizer_progress(log,changed['cursor'],{'owners':[2]})
    assert restored['completed']==20 and restored['source']=='restored-full-state'
    log.rename(tmp_path/'old.log')
    log.write_text('new log\n')
    assert recovery.scan_optimizer_progress(log,restored['cursor'],{'owners':[2]})['completed'] is None
    log.write_text('x\n')
    assert recovery.scan_optimizer_progress(log,ready['cursor'],identity)['completed'] is None


def test_incremental_progress_rejects_regression_and_symlink(tmp_path):
    log=tmp_path/'production.log'
    log.write_text('INFO:qwen3vl.grpo.runner:[step 6] optimizer_step=24 loss=0.5\n'
                   +'INFO:qwen3vl.grpo.runner:[step 7] optimizer_step=20 loss=0.5\n')
    with pytest.raises(RuntimeError,match='regressed'):
        recovery.scan_optimizer_progress(log,None,{})
    link=tmp_path/'link.log';link.symlink_to(log)
    with pytest.raises(OSError):recovery.scan_optimizer_progress(link,None,{})


def test_remote_device_ownership_rejects_pid_reuse(tmp_path):
    node=next(node for node in ast.parse(recovery.PROBE).body if isinstance(node,ast.FunctionDef) and node.name=='token_owns_device')
    namespace={'Path':lambda path:tmp_path}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual-remote-helper>','exec'),namespace)
    pid_path=tmp_path/'42';pid_path.mkdir()
    process={'pid':42,'start_ticks':'100'}
    (pid_path/'stat').write_text('42 (python) '+' '.join(['S']+['0']*18+['101']))
    assert namespace['token_owns_device']([process],[42]) is False
    (pid_path/'stat').write_text('42 (python) '+' '.join(['S']+['0']*18+['100']))
    assert namespace['token_owns_device']([process],[42]) is True
    assert namespace['token_owns_device']([process],None) is None


def test_inference_metadata_retains_source_time_and_unknown_counter():
    from inference_recovery import observation_detail
    observation={'state':'RUNNING','phase':'evaluation-process-running','manifest':None,
                 'generated_count':0,'observed_at':1000,'boot_id':'boot',
                 'processes':[{'pid':42,'kind':'evaluator','start_ticks':'100'}],
                 'device_pids':[42],'assigned_work_active':False}
    result=observation_detail({'run_id':'canonical'},observation,0)
    assert result['progress']['completed'] is None and result['progress_observed_at'] is None
    assert result['retained_count'] is None and result['assigned_work_active'] is False
    assert result['boot_id']=='boot' and result['observation_time']==1000
    observation.update(manifest={'chunks':[]},generated_count=80,assigned_work_active=True)
    result=observation_detail({'run_id':'replica'},observation,72,canonical=False)
    assert result['progress']=={'completed':80,'total':3840}
    assert result['retained_count']==72 and result['progress_observed_at']==1000
    assert result['canonical_progress'] is False and result['assigned_work_active'] is True


def test_latest_hf_receipt_prevents_cross_region_rewind(tmp_path):
    adapter=object.__new__(recovery.Adapter);adapter.state=tmp_path
    old=receipt(20)
    hf=dict(receipt(40),transport='huggingface',repo_id=recovery.hf_archive.REPO,revision='b'*40,
            filename='production/checkpoint-000040-'+'a'*64+'.tar')
    recovery.atomic_json(tmp_path/'latest-production-receipt.json',old)
    recovery.atomic_json(tmp_path/'latest-hf-production-receipt.json',hf)
    assert adapter.receipt()==hf


@pytest.mark.parametrize('zone',['asia-northeast1-b','europe-west4-a'])
def test_foreign_region_cannot_launch_without_pinned_hf_production_receipt(tmp_path,monkeypatch,zone):
    db,adapter,resource=context(tmp_path,monkeypatch)
    queue=db.queue('q');config=json.loads(queue['config_json']);config['tpu']['zone']=zone
    db.register_queue(name='q',config_path=queue['config_path'],config_json=json.dumps(config),config_hash=zone)
    rows=recovery.tick(db,launch=True)
    assert rows[0]['status']=='BLOCKED_HF_CHECKPOINT_PUBLICATION'
    assert not adapter.started


def test_assignment_removed_blocks_remote_mutation(tmp_path,monkeypatch):
    db=make_database(tmp_path)
    adapter=object.__new__(recovery.Adapter);adapter.db=db
    monkeypatch.setattr(recovery,'load_registry',lambda p:None)
    monkeypatch.setattr(recovery,'build_snapshot',lambda *a:{'experiments':[]})
    with pytest.raises(RuntimeError,match='assignment changed'):
        adapter.mutation_guard({'resource_id':'q:0','tpu_name':db.resource('q:0')['tpu_name']})


def test_wandb_credential_only_reaches_logging_rank_zero_without_command_exposure(monkeypatch):
    adapter = object.__new__(recovery.Adapter)
    resource = {'tpu_name':'test-tpu','zone':'us-east5-b'}
    monkeypatch.setattr(adapter,'logging_worker',lambda r:4)
    secret = 'test-secret-never-in-commands'
    events = []
    paths = []
    monkeypatch.setattr(adapter,'mutation_guard',lambda r:events.append('guard'))
    monkeypatch.setattr(recovery.netrc,'netrc',lambda:SimpleNamespace(authenticators=lambda host:('user',None,secret) if host=='api.wandb.ai' else None))
    def ssh(r,code,worker='all',**kwargs):
        assert worker == 4 or (worker == 'all' and 'rm -f' in code)
        assert secret not in code
        events.append('ssh')
    monkeypatch.setattr(adapter,'ssh',ssh)
    def scp(args,**kwargs):
        assert events[0]=='guard'
        assert '--worker=4' in args
        assert secret not in repr(args)
        path=Path(args[5]); paths.append(path)
        assert path.read_text()==secret
        assert path.stat().st_mode & 0o777 == 0o600
        assert args[6]=='test-tpu:'+recovery.ROOT+'/.wandb-auth/token'
    monkeypatch.setattr(recovery.subprocess,'run',scp)
    adapter.prepare_wandb(resource)
    assert paths and all(not p.exists() for p in paths)


def test_wandb_missing_credential_never_transfers(monkeypatch):
    adapter=object.__new__(recovery.Adapter)
    monkeypatch.setattr(adapter,'mutation_guard',lambda r:None)
    monkeypatch.setattr(adapter,'logging_worker',lambda r:4)
    monkeypatch.setattr(recovery.netrc,'netrc',lambda:SimpleNamespace(authenticators=lambda host:None))
    monkeypatch.setattr(adapter,'ssh',lambda *a,**k:pytest.fail('No remote write without credential'))
    with pytest.raises(RuntimeError,match='credential unavailable'):
        adapter.prepare_wandb({'tpu_name':'test-tpu'})


@pytest.mark.parametrize('ranks,valid', [([3,6,2,5,0,4,1,7],True),([0]*8,False),([0,1],False)])
def test_logging_rank_mapping_requires_complete_unique_observation(monkeypatch,ranks,valid):
    adapter=object.__new__(recovery.Adapter)
    monkeypatch.setattr(adapter,'mutation_guard',lambda r:None)
    monkeypatch.setattr(adapter,'probe',lambda r:{'state':'ABSENT','reports':[{}]*8,'info':{'networkEndpoints':[{'ipAddress':'10.0.0.1'}]}})
    monkeypatch.setattr(adapter,'ssh',lambda *a,**k:'\n'.join('GEO3K_LOGGING_RANK='+json.dumps({'worker':i,'rank':rank}) for i,rank in enumerate(ranks)))
    if valid:
        assert adapter.logging_worker({})==4
    else:
        with pytest.raises(RuntimeError,match='ambiguous'):
            adapter.logging_worker({})


def test_single_host_topology_and_progress_require_complete_device_evidence():
    assert recovery.topology({'accelerator':'v6e-8','zone':'us-east5-b'})==(1,8)
    assert recovery.topology({'accelerator':'v6e-8','zone':'europe-west4-a'})==(1,8)
    with pytest.raises(RuntimeError):recovery.topology({'accelerator':'v6e-8','zone':'asia-northeast1-b'})
    with pytest.raises(RuntimeError):recovery.topology({'accelerator':'v6e-64'})
    report={'optimizer_updates':21,'assigned_work_active':True,'observed_at':100}
    obs={'state':'RUNNING','reports':[report],'expected_workers':1,'observed_at':100}
    detail=recovery.observation_detail({'run_id':'single'},obs,'production')
    assert detail['progress']['completed']==21 and detail['assigned_work_active']
    obs['reports']=[]
    detail=recovery.observation_detail({'run_id':'single'},obs,'production')
    assert detail['progress']['completed'] is None and detail['assigned_work_active'] is None


def test_single_host_recipe_preserves_global_prompts_and_resume_counters():
    import re
    root=Path(__file__).parent
    multi=(root/'resume.sh').read_text();single=(root/'resume_v6e8.sh').read_text()
    prompts=lambda s:int(re.search(r'rollout.prompts_per_process=(\d+)',s)[1])
    assert 8*prompts(multi)==prompts(single)==512
    for setting in ('training.prompt_micro_batch_size=128','training.max_steps=248','checkpoint.resume_step=$step','GEO3K_RECOVERY_ROLLOUT_STEP="$rollout_step"'):
        assert setting in single and setting in multi
    assert 'training.completion_micro_batch_size=2' in single
    assert 'runtime.mesh_shape=[1,8]' in single and 'rollout.fsdp=true' in single
    assert 'checkpoint.every_n_steps=4' in single
    assert 'GEO3K_BENCHMARK_GROUPED=0' in single
    entry=(root/'multihost_entry.py').read_text()
    assert entry.index('from grouped_tuning import install') < entry.index('from kv_tuning import install')


@pytest.mark.parametrize('step,accepted', [(20, True), (24, True), (40, True),
    (244, True), (248, True), (4, False), (16, False), (22, False), (252, False)])
def test_recovery_accepts_completed_rollout_checkpoints(step, accepted):
    assert recovery.receipt_valid(receipt(step)) is accepted


def native_hf_receipt(step=24):
    sha = 'a' * 64
    return {'step': step, 'rollout_step': step // 4, 'region': 'europe-west4',
            'bytes': 19000000000, 'sha256': sha, 'transport': 'huggingface',
            'repo_id': recovery.hf_archive.REPO, 'revision': 'b' * 40,
            'filename': f'production/checkpoint-{step:06d}-{sha}.tar'}


def capture_resume_launch(monkeypatch, saved_receipt, fresh_prefix=None):
    adapter = object.__new__(recovery.Adapter)
    events = []
    resource = {'tpu_name': 'test-tpu', 'zone': 'europe-west4-a', 'accelerator': 'v6e-8'}
    plan = {'stage': 'RESTORING', 'receipt': dict(saved_receipt)}
    monkeypatch.setattr(adapter, 'mutation_guard', lambda r: events.append(('guard',)))
    def fresh_request():
        events.append(('fresh_request',))
        return {'checkpoint_prefix': fresh_prefix} if fresh_prefix else None
    monkeypatch.setattr(adapter, 'fresh_requested', fresh_request)
    def probe(r, token):
        events.append(('probe', token))
        return {'state': 'ABSENT', 'reports': [{'restore_ready': True}],
                'info': {'networkEndpoints': [{'ipAddress': '10.0.0.1'}]}}
    monkeypatch.setattr(adapter, 'probe', probe)
    monkeypatch.setattr(adapter, 'prepare_wandb', lambda r: events.append(('auth',)) or 0)
    monkeypatch.setattr(adapter, 'save_plan', lambda token, p: events.append(('save', token, dict(p))))
    monkeypatch.setattr(adapter, 'ssh', lambda r, command, worker: events.append(('launch', command, worker)))
    monkeypatch.setattr(recovery.subprocess, 'run', lambda *a, **kw: pytest.fail('No cloud actions in regression tests'))
    return adapter, resource, plan, events


@pytest.mark.parametrize('kind,fresh_prefix,expected_prefix,transport', [
    ('native_hf', None, recovery.PREFIX, 'huggingface'),
    ('native_hf', recovery.FRESH_PREFIX, recovery.FRESH_PREFIX, 'huggingface'),
    ('gcs', None, recovery.PREFIX, 'gcs'),
    ('gcs_fresh', None, recovery.FRESH_PREFIX, 'gcs'),
    ('gcs', recovery.FRESH_PREFIX, recovery.PREFIX, 'gcs'),
    ('hf_with_source', None, recovery.PREFIX, 'huggingface'),
])
def test_resume_launch_handles_native_hf_without_changing_gcs_namespace(monkeypatch, kind, fresh_prefix, expected_prefix, transport):
    saved = native_hf_receipt() if kind == 'native_hf' else receipt(24)
    if kind == 'gcs_fresh':
        saved['object'] = f'{recovery.FRESH_PREFIX}/checkpoint-000024.tar'
    elif kind == 'hf_with_source':
        saved.update(native_hf_receipt())
    original = dict(saved)
    adapter, resource, plan, events = capture_resume_launch(monkeypatch, saved, fresh_prefix)
    adapter.start_training(resource, {'claim_token': 'same-claim'}, plan, {})
    launches = [event for event in events if event[0] == 'launch']
    assert len(launches) == 1 and launches[0][2] == 0
    words = shlex.split(launches[0][1])
    bash = words.index('bash')
    env = dict(word.split('=', 1) for word in words[2:bash])
    assert env['GEO3K_CHECKPOINT_PREFIX'] == expected_prefix
    assert env['GEO3K_WANDB_WORKER'] == '0'
    if expected_prefix == recovery.FRESH_PREFIX:
        assert env['GEO3K_WANDB_RUN_ID'] == recovery.FRESH_WANDB_RUN_ID
        assert env['GEO3K_WANDB_RUN_NAME'] == recovery.FRESH_WANDB_RUN_NAME
    else:
        assert 'GEO3K_WANDB_RUN_ID' not in env
    args = words[bash + 1:]
    assert args[0] == recovery.ROOT + '/fleet-same-claim/resume_v6e8.sh'
    assert args[1:6] == ['0', recovery.ROOT + '/fleet-same-claim', '10.0.0.1', 'same-claim', '24']
    assert args[7:10] == ['6', 'europe-west4-a', transport]
    assert plan['stage'] == 'TRAINING' and plan['receipt'] == original
    assert saved == original
    if kind != 'native_hf':
        assert not any(event[0] == 'fresh_request' for event in events)
    assert [event[0] for event in events].index('save') < [event[0] for event in events].index('launch')


def test_no_prefix_invalid_hf_fails_before_remote_setup_or_plan_change(monkeypatch):
    saved = native_hf_receipt()
    saved['revision'] = 'not-pinned'
    adapter, resource, plan, events = capture_resume_launch(monkeypatch, saved)
    with pytest.raises(RuntimeError, match='valid private HF identity'):
        adapter.start_training(resource, {'claim_token': 'same-claim'}, plan, {})
    assert plan == {'stage': 'RESTORING', 'receipt': saved}
    assert events == [('guard',)]


def restart_context(tmp_path, monkeypatch, phase='STOP_REQUESTED'):
    import copy
    db, adapter, resource, info = cloud_context(tmp_path)
    monkeypatch.setattr(recovery, 'EXPERIMENT', 'experiment')
    db.set_experiment_lifecycle('experiment', 'ACTIVE')
    db.register_experiment_shards('experiment', [recovery.SHARD])
    clock = [2000.0]
    monkeypatch.setattr(recovery.time, 'time', lambda: clock[0])
    run = ExternalRuns(db).claim('experiment', recovery.SHARD, 'q:0', now=1000)
    run = ExternalRuns(db).observe(run['claim_token'], 'RUNNING', now=1900)
    adapter.state = tmp_path / 'restart-state'
    adapter.state.mkdir()
    plan = {'stage': 'TRAINING', 'mode': 'resume', 'receipt': receipt()}
    adapter.save_plan(run['claim_token'], plan)
    snapshot = {'experiments': [{'experiment_id': 'experiment', 'lifecycle': 'ACTIVE',
                'assigned_resources': [resource], 'jobs': []}]}
    monkeypatch.setattr(recovery, 'load_registry', lambda _: None)
    monkeypatch.setattr(recovery, 'build_snapshot', lambda *a: snapshot)
    token, request_id = run['claim_token'], 'c' * 32
    log = dict(path=recovery.ROOT+'/fleet-production-'+token+'.log',device=10,inode=11,prefix_sha256='d'*64)
    intent = dict(schema=1, request_id=request_id,claim_token=token,experiment_id='experiment',
        shard_id=recovery.SHARD,resource_id='q:0',resource_identity=db.resource_observation_identity('q:0'),
        created_at=2000.0,expires_at=2900.0,phase='PREPARED',
        old_owner=dict(pid=123,start_ticks=456,boot_id='5b384776-220a-491f-be6d-063ac977412a',
                       entrypoint=recovery.ROOT+'/fleet-'+token+'/multihost_entry.py',log=log),
        replacement=dict(entrypoint=recovery.ROOT+'/fleet-'+token+'/restart-'+request_id+'/multihost_entry.py',
                         log_path=log['path'],log_epoch=request_id),
        receipt=native_hf_receipt(),evidence_sha256='e'*64,plan_sha256=recovery.restart_digest(plan),
        launch_deadline=None,new_owner=None)
    digest = adapter.save_restart_intent(intent)
    for target in recovery.RESTART_PHASES[1:recovery.RESTART_PHASES.index(phase)+1]:
        intent = dict(intent, phase=target)
        if target == 'LAUNCH_REQUESTED':
            intent['launch_deadline'] = 2800.0
        if target == 'TRAINING_VERIFIED':
            intent['new_owner'] = dict(pid=124,start_ticks=457,boot_id=intent['old_owner']['boot_id'],
                entrypoint=intent['replacement']['entrypoint'],log=dict(log,inode=12,prefix_sha256='f'*64))
        digest = adapter.save_restart_intent(intent, expected_sha256=digest)
    observation = dict(state='ABSENT', expected_workers=1, info=info,observed_at=clock[0],
        detail='Fresh all-worker process/device/lock evidence',reports=[dict(host='host-w-0',
        observed_at=clock[0],boot_id=intent['old_owner']['boot_id'],processes=[],device_pids=[],
        assigned_work_active=False,idle=True,locks_free=True,complete=False,failed_entry=False,
        receipt=None,optimizer_updates=None,trainer_entries={},log_identity=None)])
    actions = []
    def probe(*args, **kwargs):
        result = copy.deepcopy(observation)
        result['observed_at'] = result['reports'][0]['observed_at'] = clock[0]
        return result
    monkeypatch.setattr(adapter, 'probe', probe)
    monkeypatch.setattr(adapter, 'advance', lambda *args: actions.append('advance'))
    monkeypatch.setattr(adapter, 'bootstrap', lambda *args: pytest.fail('Restart tests must not launch'))
    monkeypatch.setattr(recovery, 'Adapter', lambda _: adapter)
    monkeypatch.setattr(recovery.subprocess, 'run', lambda *a, **kw: pytest.fail('No cloud/process actions'))
    return db, adapter, resource, run, intent, observation, clock, actions


@pytest.mark.parametrize('launch', [False, True])
def test_valid_restart_intent_keeps_intentional_absence_same_claim_for_both_ticks(tmp_path, monkeypatch, launch):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch)
    first = recovery.tick(db, launch=launch)
    clock[0] += 35
    second = recovery.tick(db, launch=launch)
    row = ExternalRuns(db).rows()[0]
    assert first[0]['status'] == second[0]['status'] == 'RESTART_STOP_REQUESTED'
    assert row['state'] == 'UNKNOWN' and row['absent_since'] is None
    assert json.loads(row['detail'])['assigned_work_active'] is None
    assert len(ExternalRuns(db).rows()) == 1 and row['claim_token'] == run['claim_token']
    assert not actions


@pytest.mark.parametrize('launch', [False, True])
def test_expired_unresolved_launch_remains_unknown_even_when_all_devices_idle(tmp_path, monkeypatch, launch):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch, 'LAUNCH_REQUESTED')
    clock[0] = 3000
    assert recovery.tick(db, launch=launch)[0]['status'] == 'EXPIRED_RESTART_NEEDS_RECONCILIATION'
    clock[0] += 35
    assert recovery.tick(db, launch=launch)[0]['status'] == 'EXPIRED_RESTART_NEEDS_RECONCILIATION'
    assert ExternalRuns(db).rows()[0]['state'] == 'UNKNOWN'
    assert ExternalRuns(db).rows()[0]['absent_since'] is None
    assert not actions


def closed_restart_record(intent, **changes):
    return dict(dict(schema=1,request_id=intent['request_id'],claim_token=intent['claim_token'],
        intent_sha256=recovery.restart_digest(intent),boot_id=intent['old_owner']['boot_id'],
        entrypoint=intent['replacement']['entrypoint'],kind='geo3k_restart_closed',
        stop_outcome='EXITED',stop_permit_closed=True,launch_permit_closed=True,
        launch_outcome='NEVER_STARTED',closed_at=2950.0,launch_deadline=intent['launch_deadline']),**changes)


def test_exact_terminal_reconciliation_allows_normal_two_probe_loss_after_expiry(tmp_path, monkeypatch):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch, 'LAUNCH_REQUESTED')
    observation['reports'][0]['restart_reconciliation'] = closed_restart_record(intent)
    clock[0] = 3000
    assert recovery.tick(db, launch=False)[0]['status'] == 'RESTART_EXPIRED_RECONCILED'
    assert ExternalRuns(db).rows()[0]['state'] == 'UNKNOWN'
    clock[0] += 35
    recovery.tick(db, launch=False)
    assert ExternalRuns(db).rows()[0]['state'] == 'LOST'
    assert not actions


@pytest.mark.parametrize('change', [
    {'intent_sha256': '0'*64}, {'claim_token': '0'*32}, {'boot_id': 'changed'},
    {'stop_outcome': 'KILL_SENT_EXIT_UNCERTAIN'}, {'launch_permit_closed': False},
    {'launch_outcome': 'STARTED'}, {'closed_at': float('nan')}, {'closed_at': 4000.0},
])
def test_bad_terminal_record_cannot_release_expired_claim(tmp_path, monkeypatch, change):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch, 'LAUNCH_REQUESTED')
    observation['reports'][0]['restart_reconciliation'] = closed_restart_record(intent, **change)
    clock[0] = 3000
    result = adapter.restart_observation(resource, run, dict(observation, observed_at=3000))
    assert result['state'] == 'UNKNOWN' and result['status'] == 'EXPIRED_RESTART_NEEDS_RECONCILIATION'


@pytest.mark.parametrize('foreign', [
    {'processes': [{'pid': 999, 'start_ticks': '1'}]}, {'device_pids': [999]},
    {'locks_free': False}, {'assigned_work_active': None}, {'idle': False},
])
def test_terminal_record_never_overrides_surviving_process_device_or_lock(tmp_path, monkeypatch, foreign):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch, 'LAUNCH_REQUESTED')
    observation['reports'][0].update(foreign, restart_reconciliation=closed_restart_record(intent))
    clock[0] = 3000
    assert adapter.restart_observation(resource, run, dict(observation, observed_at=3000))['state'] == 'UNKNOWN'


def test_exact_cloud_not_found_not_masked_by_even_invalid_restart_metadata(tmp_path, monkeypatch):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch)
    (adapter.state/(run['claim_token']+'.restart-intent.json')).write_text('{corrupt')
    absent = dict(state='ABSENT',reports=[],observed_at=2000,detail='Exact TPU API NOT_FOUND')
    assert adapter.restart_observation(resource,run,absent) is None
    monkeypatch.setattr(adapter,'probe',lambda *args:dict(absent,observed_at=clock[0]))
    recovery.tick(db,launch=False)
    clock[0]+=35
    recovery.tick(db,launch=False)
    assert ExternalRuns(db).rows()[0]['state']=='LOST'


@pytest.mark.parametrize('field', ['claim_token','resource_id','generation','config_hash','queue_name'])
def test_restart_exact_claim_resource_and_generation_mismatch_blocks_advance(tmp_path, monkeypatch, field):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch)
    import copy
    altered=copy.deepcopy(intent)
    if field in {'generation','config_hash','queue_name'}:
        altered['resource_identity'][field]=42 if field=='generation' else 'replacement'
    elif field=='claim_token':
        altered[field]='0'*32
    else:
        altered[field]='other:0'
    path=adapter.state/(run['claim_token']+'.restart-intent.json')
    path.write_text(json.dumps(altered))
    rows=recovery.tick(db,launch=True)
    assert rows[0]['status']=='UNKNOWN'
    assert ExternalRuns(db).rows()[0]['state']=='UNKNOWN'
    assert not actions


def live_restart_observation(observation, owner, optimizer=24):
    import copy
    result=copy.deepcopy(observation)
    result['state']='RUNNING'
    result['reports'][0].update(processes=[{'pid':owner['pid'],'start_ticks':str(owner['start_ticks'])}],
        device_pids=[owner['pid']],assigned_work_active=True,idle=False,locks_free=False,
        trainer_entries={str(owner['pid']):owner['entrypoint']},log_identity=owner['log'],optimizer_updates=optimizer,
        restored_full_state=dict(total_updates=24,rollout_step=6))
    return result


def test_launched_owner_not_accepted_until_full_state_transition_verified(tmp_path, monkeypatch):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch,'LAUNCH_REQUESTED')
    owner=dict(intent['old_owner'],pid=124,start_ticks=457,entrypoint=intent['replacement']['entrypoint'],
               log=dict(intent['old_owner']['log'],inode=12,prefix_sha256='f'*64))
    updated=dict(intent,new_owner=owner)
    adapter.save_restart_intent(updated,expected_sha256=recovery.restart_digest(intent))
    live=live_restart_observation(observation,owner)
    result=adapter.restart_observation(resource,run,live)
    assert result['status']=='RESTART_LAUNCH_OWNER_OBSERVED' and result['state']=='UNKNOWN'
    verified=dict(updated,phase='TRAINING_VERIFIED')
    adapter.save_restart_intent(verified,expected_sha256=recovery.restart_digest(updated))
    assert adapter.restart_observation(resource,run,live) is None
    assert adapter.restart_observation(resource,run,observation) is None
    with pytest.raises(RuntimeError,match='full-state progress'):
        adapter.restart_observation(resource,run,live_restart_observation(observation,owner,20))
    altered=live_restart_observation(observation,dict(owner,entrypoint=intent['old_owner']['entrypoint']))
    with pytest.raises(RuntimeError,match='owner/entry/log'):
        adapter.restart_observation(resource,run,altered)


def test_restart_record_create_once_cas_fences_and_fixed_deadline(tmp_path, monkeypatch):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch,'PREPARED')
    digest=recovery.restart_digest(intent)
    assert adapter.save_restart_intent(intent)==digest
    assert (adapter.state/(run['claim_token']+'.restart-intent.json')).stat().st_mode & 0o777 == 0o600
    with pytest.raises(RuntimeError,match='compare-and-swap'):
        adapter.save_restart_intent(dict(intent,phase='STOP_REQUESTED'),expected_sha256='0'*64)
    with pytest.raises(RuntimeError,match='immutable fence'):
        adapter.save_restart_intent(dict(intent,expires_at=2800.0),expected_sha256=digest)
    with pytest.raises(RuntimeError,match='skipped or regressed'):
        adapter.save_restart_intent(dict(intent,phase='STOPPED_VERIFIED'),expected_sha256=digest)
    assert adapter.restart_intent(run['claim_token'])==intent
    clock[0]=3000
    with pytest.raises(RuntimeError,match='authority expired'):
        adapter.save_restart_intent(dict(intent,phase='STOP_REQUESTED'),expected_sha256=digest)


def test_restart_exact_metadata_symlink_and_size_are_rejected(tmp_path, monkeypatch):
    db, adapter, resource, run, intent, observation, clock, actions = restart_context(tmp_path, monkeypatch)
    path=adapter.state/(run['claim_token']+'.restart-intent.json')
    path.unlink()
    target=tmp_path/'outside.json';target.write_text(json.dumps(intent))
    path.symlink_to(target)
    with pytest.raises(OSError):adapter.restart_intent(run['claim_token'])
    path.unlink();path.write_bytes(b' '* (recovery.RESTART_LIMIT+1))
    with pytest.raises(RuntimeError,match='size bound'):adapter.restart_intent(run['claim_token'])


@pytest.mark.parametrize('changes', [{'schema':True},{'expires_at':float('inf')},
    {'launch_deadline':2800.0},{'phase':'UNRECOGNIZED'}])
def test_restart_intent_rejects_invalid_schema_and_premature_launch_metadata(tmp_path,monkeypatch,changes):
    db,adapter,resource,run,intent,observation,clock,actions=restart_context(tmp_path,monkeypatch,'PREPARED')
    with pytest.raises(RuntimeError,match='Invalid restart intent'):
        recovery.validate_restart_intent(dict(intent,**changes))


def test_prepared_intent_from_future_does_not_override_a_live_owner(tmp_path,monkeypatch):
    db,adapter,resource,run,intent,observation,clock,actions=restart_context(tmp_path,monkeypatch,'PREPARED')
    live=live_restart_observation(observation,intent['old_owner'],20)
    clock[0]=1999
    live['observed_at']=1999
    with pytest.raises(RuntimeError,match='from the future'):
        adapter.restart_observation(resource,run,live)


def test_restart_probe_source_compiles_and_uses_exact_digest_path():
    compile(recovery.PROBE,'<geo3k-probe>','exec')
    assert "('reconciliation-'+context['intent_sha256']+'.json')" in recovery.PROBE
    assert "os.open(path,os.O_RDONLY|os.O_NOFOLLOW)" in recovery.PROBE
    assert 'restart_fields' in recovery.PROBE


@pytest.mark.parametrize('failure', ['missing_plan','non_training','regressed_receipt','same_step_conflict'])
def test_restart_creation_requires_current_training_plan_and_monotonic_checkpoint(tmp_path,monkeypatch,failure):
    db,adapter,resource,run,intent,observation,clock,actions=restart_context(tmp_path,monkeypatch,'PREPARED')
    (adapter.state/(run['claim_token']+'.restart-intent.json')).unlink()
    plan=adapter.plan(run['claim_token'])
    if failure=='missing_plan':
        (adapter.state/(run['claim_token']+'.json')).unlink()
        intent['plan_sha256']=recovery.restart_digest(None)
    else:
        if failure=='non_training':plan['stage']='RESTORING'
        if failure=='regressed_receipt':plan['receipt']=native_hf_receipt(28)
        if failure=='same_step_conflict':plan['receipt']=native_hf_receipt(24);plan['receipt']['rollout_step']=7
        adapter.save_plan(run['claim_token'],plan)
        intent['plan_sha256']=recovery.restart_digest(plan)
    with pytest.raises(RuntimeError,match='TRAINING plan|regresses or conflicts'):
        adapter.save_restart_intent(intent)
    assert not (adapter.state/(run['claim_token']+'.restart-intent.json')).exists()



def replacement_owner(intent):
    return dict(intent['old_owner'],pid=124,start_ticks=457,entrypoint=intent['replacement']['entrypoint'],
        log=dict(intent['old_owner']['log'],inode=12,prefix_sha256='f'*64))


def test_expired_launch_can_finalize_only_from_fresh_exact_owner_and_restore(tmp_path,monkeypatch):
    db,adapter,resource,run,intent,observation,clock,actions=restart_context(tmp_path,monkeypatch,'LAUNCH_REQUESTED')
    owner=replacement_owner(intent)
    observation.update(live_restart_observation(observation,owner,25))
    clock[0]=3300
    before=recovery.restart_digest(intent)
    result=adapter.reconcile_restart_training(resource,run,expected_sha256=before,owner=owner)
    final=adapter.restart_intent(run['claim_token'])
    assert result['status']==final['phase']=='TRAINING_VERIFIED'
    assert (final['expires_at'],final['launch_deadline'])==(2900,2800)
    assert final['new_owner']==owner
    assert ExternalRuns(db).rows()[0]['claim_token']==run['claim_token']
    assert not actions
    # Repeated evidence reconciliation is idempotent after expiry too.
    assert adapter.reconcile_restart_training(resource,run,expected_sha256=result['intent_sha256'])['intent_sha256']==result['intent_sha256']
    assert recovery.tick(db,launch=False)[0]['status']=='RUNNING'


@pytest.mark.parametrize('change', [
    {'restored_full_state':None}, {'restored_full_state':{'total_updates':24,'rollout_step':5}},
    {'restored_full_state':{'total_updates':20,'rollout_step':5}}, {'optimizer_updates':20},
    {'device_pids':[124,999]}, {'failed_entry':True}, {'assigned_work_active':False},
    {'boot_id':'different'}, {'trainer_entries':{'124':'wrong-entry'}},
    {'log_identity':None}, {'processes':[{'pid':124,'start_ticks':'457'},{'pid':123,'start_ticks':'456'}]},
])
def test_expired_reconciliation_cannot_accept_wrong_or_incomplete_evidence(tmp_path,monkeypatch,change):
    db,adapter,resource,run,intent,observation,clock,actions=restart_context(tmp_path,monkeypatch,'LAUNCH_REQUESTED')
    owner=replacement_owner(intent)
    observation.update(live_restart_observation(observation,owner,28))
    observation['reports'][0].update(change)
    clock[0]=3300
    with pytest.raises(RuntimeError,match='Reconciliation'):
        adapter.reconcile_restart_training(resource,run,expected_sha256=recovery.restart_digest(intent),owner=owner)
    assert adapter.restart_intent(run['claim_token'])==intent and not actions


def test_evidence_finalization_cannot_create_new_action_phase_or_extend_deadline(tmp_path,monkeypatch):
    db,adapter,resource,run,intent,observation,clock,actions=restart_context(tmp_path,monkeypatch,'STOP_REQUESTED')
    clock[0]=3300
    with pytest.raises(RuntimeError,match='No existing launch'):
        adapter.reconcile_restart_training(resource,run,expected_sha256=recovery.restart_digest(intent),owner=replacement_owner(intent))
    with pytest.raises(RuntimeError,match='authority expired'):
        adapter.save_restart_intent(dict(intent,phase='STOPPED_VERIFIED'),expected_sha256=recovery.restart_digest(intent))
    assert adapter.restart_intent(run['claim_token'])==intent


def test_reconciliation_probe_race_cannot_persist_over_changed_intent(tmp_path,monkeypatch):
    db,adapter,resource,run,intent,observation,clock,actions=restart_context(tmp_path,monkeypatch,'LAUNCH_REQUESTED')
    owner=replacement_owner(intent)
    live=live_restart_observation(observation,owner)
    clock[0]=3300
    def race(*args):
        altered=dict(intent,phase='LOCAL_RESTORE_READY',launch_deadline=None)
        (adapter.state/(run['claim_token']+'.restart-intent.json')).write_text(json.dumps(altered))
        return dict(live,observed_at=clock[0])
    monkeypatch.setattr(adapter,'probe',race)
    with pytest.raises(RuntimeError,match='existing launch request|compare-and-swap'):
        adapter.reconcile_restart_training(resource,run,expected_sha256=recovery.restart_digest(intent),owner=owner)
    assert adapter.restart_intent(run['claim_token'])['phase']=='LOCAL_RESTORE_READY'


def test_optional_restore_pair_tracking_is_incremental_and_owner_bound(tmp_path):
    log=tmp_path/'production.log'
    log.write_text('startup\n'*50+'INFO:qwen3vl.grpo.runner:[resume] restored total_updates=24 rollout_step=6\n'
        +'INFO:qwen3vl.grpo.runner:[step 7] optimizer_step=25 loss=0.5\n')
    identity={'owners':[{'pid':124,'start_ticks':'457'}]}
    normal=recovery.scan_optimizer_progress(log,None,identity)
    assert 'restored_full_state' not in normal and normal['completed']==25
    upgraded=recovery.scan_optimizer_progress(log,normal['cursor'],identity,track_restore=True)
    assert upgraded['restored_full_state']==dict(total_updates=24,rollout_step=6)
    with log.open('a') as stream:stream.write('more generation\n')
    later=recovery.scan_optimizer_progress(log,upgraded['cursor'],identity,track_restore=True)
    assert later['restored_full_state']==upgraded['restored_full_state']
    changed=recovery.scan_optimizer_progress(log,later['cursor'],{'owners':[{'pid':125,'start_ticks':'458'}]},track_restore=True)
    assert changed['restored_full_state'] is None
    # A different restore within one bound process/log is a conflict, even if
    # both have reached the same later optimizer counter.
    with log.open('a') as stream:stream.write('INFO:qwen3vl.grpo.runner:[resume] restored total_updates=28 rollout_step=7\n')
    with pytest.raises(RuntimeError,match='restore identity changed'):
        recovery.scan_optimizer_progress(log,later['cursor'],identity,track_restore=True)



def test_v5p128_replica_recipe_preserves_global_batch_and_topology():
    root = Path(__file__).parent
    script = (root/'fresh_v5p128.sh').read_text()
    assert recovery.topology(dict(accelerator='v5p-128', zone='us-east5-a')) == (16, 4)
    with pytest.raises(RuntimeError, match='zone'):
        recovery.topology(dict(accelerator='v5p-128', zone='us-east5-b'))
    assert 'JAX_PROCESS_COUNT=16' in script
    assert 'runtime.mesh_shape=[16,4]' in script
    assert 'rollout.prompts_per_process=32' in script
    assert 'training.completion_micro_batch_size=2' in script
    assert 'data.shuffle_seed=$seed' in script
    assert 'GEO3K_TOPOLOGY=v5p-128' in script
    assert "'v5p-128': (16,4,64)" in (root/'multihost_entry.py').read_text()
    assert "'v5p-128': 16" in (root/'setup_shared.py').read_text()
