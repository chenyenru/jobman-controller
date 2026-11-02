"""Loss fencing, launch races, and cross-generation cache safety; no cloud calls."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,'/home/rebecca/repo/jobman')
import v4_recovery as recovery
import inference_worker as worker
from jobman.external import ExternalRuns
from tests.test_board import make_database
from test_inference_recovery import manifest, chunk


class Adapter:
    def __init__(self):
        self.active={'state':'RUNNING','generated_count':8}
        self.candidate={'state':'ABSENT','idle':True,'runtime_fingerprint':'a'*64}
        self.launches=[]
        self.fail_launch=False

    def probe(self, resource, step):
        result=self.active if resource.get('claim_token') else self.candidate
        if isinstance(result,Exception):raise result
        return result

    def remember(self,*args):return 8
    def fingerprint(self,*args):return 'a'*64
    def launch(self,resource,step,run,history,fingerprint):
        self.launches.append(run)
        if self.fail_launch:raise RuntimeError('SSH reply lost after launch')


@pytest.fixture
def context(tmp_path,monkeypatch):
    db=make_database(tmp_path,accelerator='v4-8')
    db.ensure_resources('q',3,user='test')
    clock=[1000.0]
    monkeypatch.setattr(recovery.time,'time',lambda:clock[0])
    monkeypatch.setattr(recovery,'SPECS',{20:'experiment'})
    monkeypatch.setattr(recovery,'load_registry',lambda path:None)
    config={'experiment_id':'experiment','lifecycle':'ACTIVE',
        'assigned_resources':[dict(resource_id=f'q:{i}',tpu_name=db.resource(f'q:{i}')['tpu_name'],
            region='us-central2',accelerator='v4-8',job_status='RUNNING',job_id=f'hold-{i}') for i in range(3)],
        'jobs':[dict(job_id=f'hold-{i}',role='CAPACITY_REQUEST') for i in range(3)]}
    monkeypatch.setattr(recovery,'build_snapshot',lambda *args:{'experiments':[config]})
    db.register_experiment_shards('experiment',[recovery.SHARD,'seed-0'])
    store=ExternalRuns(db)
    run=store.claim('experiment',recovery.SHARD,'q:0')
    return db,store,run,Adapter(),clock,config


def lost(context):
    db,store,run,adapter,clock,_=context
    adapter.active={'state':'ABSENT'}
    for moment in (1601,1640):
        clock[0]=moment
        recovery.tick(db,launch=True,adapter=adapter)
    # Canonical and replica claims can share the fake timestamp; UUID sort
    # order is not ownership. Inspect the exact replica under test.
    assert next(row for row in store.rows() if row['claim_token']==run['claim_token'])['state']=='LOST'
    assert not adapter.launches
    clock[0]=1650


def test_fresh_live_owner_prevents_duplicate_despite_cached_idle(context):
    db,store,run,adapter,clock,_=context
    clock[0]=99999
    result=recovery.tick(db,launch=True,adapter=adapter)
    assert result[0]['status']=='RUNNING'
    assert store.rows()[0]['claim_token']==run['claim_token']
    assert not adapter.launches


def test_uncertainty_never_releases_and_breaks_absence_sequence(context):
    db,store,run,adapter,clock,_=context
    for at,state in [(1601,{'state':'ABSENT'}),(1640,RuntimeError('SSH unavailable')),(1700,{'state':'ABSENT'})]:
        clock[0]=at;adapter.active=state
        recovery.tick(db,launch=True,adapter=adapter)
    assert store.rows()[0]['state']=='UNKNOWN'
    assert store.rows()[0]['absent_since']==1700
    assert not adapter.launches


def test_confirmed_loss_claims_once_and_preserves_canonical(context):
    db,store,run,adapter,clock,_=context
    canonical=store.claim('experiment','seed-0','q:1')
    lost(context)
    recovery.tick(db,launch=True,adapter=adapter)
    assert len(adapter.launches)==1
    assert adapter.launches[0]['shard_id']==recovery.SHARD
    assert adapter.launches[0]['claim_token']!=run['claim_token']
    assert next(r for r in store.rows() if r['claim_token']==canonical['claim_token'])['state']=='LAUNCHING'
    # Even another apparently idle node cannot receive this claimed shard.
    adapter.active=RuntimeError('uncertain launch observation')
    clock[0]=2000
    recovery.tick(db,launch=True,adapter=adapter)
    assert len(adapter.launches)==1
    with pytest.raises(ValueError,match='superseded'):
        store.observe(run['claim_token'],'RUNNING')


def test_unknown_launch_outcome_fences_all_other_candidates(context):
    db,store,run,adapter,clock,_=context
    lost(context);adapter.fail_launch=True
    result=recovery.tick(db,launch=True,adapter=adapter)
    assert result[-1]['status']=='UNKNOWN'
    assert len(adapter.launches)==1
    assert len([r for r in store.rows() if r['state'] in recovery.ACTIVE])==1


@pytest.mark.parametrize('change,expected',[
    ({'state':'UNKNOWN','idle':True},'NOT_FRESH_IDLE'),
    ({'state':'ABSENT','idle':False},'NOT_FRESH_IDLE'),
    ({'runtime_fingerprint':'b'*64},'BLOCKED_RUNTIME'),
])
def test_candidate_cached_ready_cannot_override_fresh_failure(context,change,expected):
    db,store,run,adapter,clock,_=context
    lost(context);adapter.candidate.update(change)
    rows=recovery.tick(db,launch=True,adapter=adapter)
    assert all(row['status']==expected for row in rows)
    assert not adapter.launches


def test_dry_run_never_launches_and_completed_canonical_does_not_restart(context):
    db,store,run,adapter,clock,config=context
    lost(context)
    assert recovery.tick(db,adapter=adapter)[0]['status']=='READY_TO_RESUME'
    assert not adapter.launches
    config['lifecycle']='COMPLETED'
    assert recovery.tick(db,launch=True,adapter=adapter)==[]
    assert not adapter.launches


def test_no_existing_replica_never_creates_more_full_runs(context):
    db,store,run,adapter,clock,config=context
    config['experiment_id']='different-experiment'
    assert recovery.tick(db,launch=True,adapter=adapter)==[]
    assert not adapter.launches


def test_missing_capacity_hold_cannot_be_used(context):
    db,store,run,adapter,clock,config=context
    lost(context)
    config['jobs']=[]
    rows=recovery.tick(db,launch=True,adapter=adapter)
    assert all(row['status']=='WAITING_CAPACITY_HOLD' for row in rows)
    assert not adapter.launches


def test_resume_bundle_refuses_cross_generation_or_corrupt_predictions(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'local',lambda p:Path(p).resolve())
    adapter=object.__new__(recovery.Adapter)
    adapter.artifacts=tmp_path
    runs=[dict(claim_token='a'*32,experiment_id='experiment'),dict(claim_token='b'*32,experiment_id='experiment')]
    m=manifest();generation=worker.checkpoint_manifest(m,20)
    for run in runs:
        root=adapter.root(run)
        worker.immutable(root/'generation',generation.encode())
        worker.immutable(root/generation/'manifest.json',json.dumps(m).encode())
        worker.immutable(root/generation/'predictions-000000.jsonl',chunk(m))
    files=adapter.bundle(20,runs)
    assert len(files)==2
    bad=adapter.root(runs[1])/generation/'predictions-000000.jsonl'
    # Test fixture corruption deliberately bypasses immutable publication.
    bad.write_bytes(chunk(m).replace(b'answer',b'different'))
    with pytest.raises(RuntimeError,match='conflicting immutable'):
        adapter.bundle(20,runs)
    bad.write_bytes(b'{}\n')
    with pytest.raises((RuntimeError,KeyError)):
        adapter.bundle(20,runs)


def test_cloud_not_found_requires_exact_authenticated_api_identity(context,monkeypatch):
    db,store,run,_,_,_=context
    adapter=object.__new__(recovery.Adapter);adapter.db=db
    run=dict(run,zone=recovery.ZONE)
    from types import SimpleNamespace
    errors=['permission denied: not found',
        '(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND: projects/vision-mix/locations/us-central2-b/nodes/another-node']
    for error in errors:
        monkeypatch.setattr(recovery.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=1,stderr=error))
        with pytest.raises(RuntimeError,match='cloud observation failed'):adapter.probe(run,20)
    exact='(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND: projects/vision-mix/locations/us-central2-b/nodes/'+run['tpu_name']
    monkeypatch.setattr(recovery.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=1,stderr=exact))
    assert adapter.probe(run,20)['state']=='ABSENT'


def test_worker_protocols_compile():
    compile(recovery.remote_source(),'v4-probe','exec')
    compile(recovery.runner_source(),'v4-runner','exec')


def test_unprepared_runtime_returns_none_without_dependency_or_file_reads(tmp_path):
    import re
    import subprocess
    namespace={'Path':Path,'local':lambda p:p,'subprocess':subprocess,'re':re}
    exec(recovery.SUPPORT,namespace)
    namespace['SOURCE']=tmp_path/'missing-runtime'
    namespace['PYTHON']=tmp_path/'missing-venv/bin/python'
    assert namespace['runtime_fingerprint']() is None


def test_old_owner_probe_cannot_overwrite_replacement_slot_observation(context,monkeypatch):
    from types import SimpleNamespace
    db,store,run,_,_,_=context
    adapter=object.__new__(recovery.Adapter);adapter.db=db
    run=dict(run,zone=recovery.ZONE,tpu_name='old-owner-node')
    info={'name':'projects/vision-mix/locations/'+recovery.ZONE+'/nodes/old-owner-node',
          'acceleratorType':'v4-8','networkEndpoints':[{}],'state':'STOPPED'}
    monkeypatch.setattr(recovery.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0,stdout=json.dumps(info)))
    calls=[]
    monkeypatch.setattr(db,'record_resource_observation',lambda *a,**kw:calls.append((a,kw)))
    assert adapter.probe(run,20)['state']=='UNKNOWN'
    assert calls==[]


def progress_detail(completed,at,**overrides):
    return dict(run_id='replica-claim',boot_id='same-boot',phase='replica-running',
                progress={'completed':completed,'total':3840},progress_observed_at=at,**overrides)


def test_measured_progress_preserves_event_time_without_freshening_unchanged_count():
    before=progress_detail(80,1000)
    current=progress_detail(104,1060)
    event=recovery.progress_change_evidence(json.dumps(before),current,now=1065)
    assert event=={'last_progress_change_at':1060,'progress_delta':24,
                   'previous_progress':{'completed':80,'total':3840,'observed_at':1000}}
    previous=dict(current,**event)
    # Multiple healthy, unchanged observations do not manufacture advancement
    # or reset the age of the last real increase, even past the UI's TTL.
    for at in (1120,1240,1360,1420):
        current=progress_detail(104,at)
        preserved=recovery.progress_change_evidence(previous,current,now=at+2)
        assert preserved==event
        previous=dict(current,**preserved)
    current=progress_detail(112,1480)
    later=recovery.progress_change_evidence(previous,current,now=1485)
    assert later['last_progress_change_at']==1480 and later['progress_delta']==8
    assert later['previous_progress']['observed_at']==1420


@pytest.mark.parametrize('change',[
    {'run_id':'different-claim'}, {'boot_id':'different-boot'}, {'boot_id':None},
    {'phase':'replica-launching'}, {'progress':{'completed':104,'total':4000}},
    {'progress':{'completed':None,'total':3840}}, {'progress':{'completed':72,'total':3840}},
    {'progress':{'completed':True,'total':3840}}, {'progress_observed_at':1401},
    {'progress_observed_at':999}, {'progress_observed_at':1000},
    {'progress_observed_at':float('nan')}, {'progress_observed_at':True},
])
def test_progress_identity_reset_unknown_or_nonchronological_samples_clear_evidence(change):
    before=progress_detail(80,1000)
    current=progress_detail(104,1060);current.update(change)
    result=recovery.progress_change_evidence(before,current,now=1070)
    assert result=={'last_progress_change_at':None,'progress_delta':None,'previous_progress':None}


def test_progress_rejects_missing_baseline_stale_or_forged_preserved_event():
    current=progress_detail(104,1060)
    assert recovery.progress_change_evidence('old plain-text detail',current,now=1065)['progress_delta'] is None
    assert recovery.progress_change_evidence(progress_detail(80,1000),current,now=1400)['progress_delta'] is None
    assert recovery.progress_change_evidence(progress_detail(80,1000),progress_detail(104,1401),now=1402)['progress_delta'] is None
    previous=dict(current,last_progress_change_at=1100,progress_delta=24,
                  previous_progress={'completed':80,'total':3840,'observed_at':1000})
    # The claimed event cannot postdate its own recorded source observation.
    assert recovery.progress_change_evidence(previous,progress_detail(104,1120),now=1125)['progress_delta'] is None


def test_replica_tick_persists_measured_change_without_relaunch(context):
    db,store,run,adapter,clock,_=context
    for at,count in ((1700,80),(1760,104),(1820,104)):
        clock[0]=at
        adapter.active={'state':'RUNNING','manifest':{'chunks':[]},'generated_count':count,
                        'observed_at':at,'boot_id':'same-boot'}
        recovery.tick(db,launch=False,adapter=adapter)
    current=next(row for row in store.rows() if row['run_id']==run['run_id'])
    detail=json.loads(current['detail'])
    assert detail['progress']['completed']==104
    assert detail['progress_observed_at']==1820
    assert detail['last_progress_change_at']==1760 and detail['progress_delta']==24
    assert detail['previous_progress']=={'completed':80,'total':3840,'observed_at':1700}
    assert current['state']=='RUNNING' and not adapter.launches
