import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,'/home/rebecca/repo/jobman')
import inference_worker as worker
import inference_recovery as recovery
from jobman.external import ExternalRuns
from tests.test_board import make_database


def manifest():
    return {'version':2,'request_count':3840,'checkpoint_identity':{
        'model_revision':worker.REVISIONS[20],'generation_seed':0,
        'olmo3_fp32_rmsnorm_compatibility_patch':'easydel-0.3-olmo3-rmsnorm-fp32-20260818-v1'},
        'chunks':[list(range(i,i+8)) for i in range(0,3840,8)],
        'request_sha256':['a'*64]*3840}


def chunk(m,number=0):
    return b''.join(json.dumps({'index':i,'request_sha256':m['request_sha256'][i],
                               'response':{'continuation':'answer'}}).encode()+b'\n'
                    for i in m['chunks'][number])


def test_cache_identity_and_corruption():
    m = manifest()
    assert worker.checkpoint_manifest(m,20).startswith('generation-')
    worker.validate_chunk(chunk(m),m,0)
    with pytest.raises(RuntimeError): worker.validate_chunk(chunk(m)+chunk(m),m,0)
    with pytest.raises(RuntimeError): worker.validate_chunk(chunk(m).replace(b'"index": 0',b'"index": true'),m,0)
    m['checkpoint_identity']['model_revision'] = 'f'*40
    with pytest.raises(RuntimeError): worker.checkpoint_manifest(m,20)


def test_overlapping_chunk_manifest_rejected():
    m = manifest(); m['chunks'][1]=m['chunks'][0]
    with pytest.raises(RuntimeError): worker.checkpoint_manifest(m,20)


def test_immutable_artifacts_never_overwrite(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'local',lambda p:Path(p).resolve())
    path = tmp_path/'file'
    worker.immutable(path,b'first'); worker.immutable(path,b'first')
    with pytest.raises(RuntimeError): worker.immutable(path,b'second')
    assert path.read_bytes()==b'first'


def test_nonlocal_mount_refused(tmp_path,monkeypatch):
    monkeypatch.setattr(worker.subprocess,'check_output',lambda *a,**k:'fuse.gcsfuse\n')
    with pytest.raises(RuntimeError,match='non-local'): worker.local(tmp_path)


class FakeAdapter:
    def __init__(self):
        self.observation={'state':'RUNNING','generated_count':8,'manifest':True}
        self.launches=[]
        self.fail=False
    def probe(self,*args):
        if self.fail: raise RuntimeError('SSH unavailable')
        return self.observation
    def retain(self,*args): return 8
    def compatible(self,*args): return self.observation['state']=='ABSENT'
    def launch(self,resource,step,run): self.launches.append(run)


def context(tmp_path,monkeypatch):
    db=make_database(tmp_path,accelerator='v6e-8')
    monkeypatch.setattr(recovery,'SPECS',{20:{'id':'experiment','initial':'q:0'}})
    monkeypatch.setattr(recovery,'load_registry',lambda p:None)
    monkeypatch.setattr(recovery,'build_snapshot',lambda *a:{'experiments':[{
        'experiment_id':'experiment','lifecycle':'ACTIVE',
        'assigned_resources':[{'resource_id':'q:0','tpu_name':db.resource('q:0')['tpu_name'],'accelerator':'v6e-8',
                               'region':'us-east5','job_status':'RUNNING','job_id':'hold'}],
        'jobs':[{'job_id':'hold','role':'CAPACITY_REQUEST'}]}]})
    return db,FakeAdapter()


def test_adoption_and_ssh_failure_never_launch(tmp_path,monkeypatch):
    db,adapter=context(tmp_path,monkeypatch)
    recovery.tick(db,adapter,adopt_only=True)
    assert ExternalRuns(db).rows()[0]['state']=='RUNNING'
    adapter.fail=True
    recovery.tick(db,adapter)
    assert ExternalRuns(db).rows()[0]['state']=='UNKNOWN'
    assert not adapter.launches


def test_replaced_slot_probes_frozen_owner_not_new_node(tmp_path,monkeypatch):
    db,adapter=context(tmp_path,monkeypatch)
    recovery.tick(db,adapter,adopt_only=True)
    owner=ExternalRuns(db).rows()[0]
    original_snapshot=recovery.build_snapshot(db,None)
    original_snapshot['experiments'][0]['assigned_resources'][0]['tpu_name']='new-unrelated-node'
    monkeypatch.setattr(recovery,'build_snapshot',lambda *a:original_snapshot)
    seen=[]
    def probe(resource,step,token=None):
        seen.append((resource['tpu_name'],token))
        return {'state':'RUNNING'}
    adapter.probe=probe
    recovery.tick(db,adapter)
    assert seen==[(owner['tpu_name'],owner['claim_token'])]
    assert not adapter.launches


def test_confirmed_loss_recovers_once_with_new_token(tmp_path,monkeypatch):
    db,adapter=context(tmp_path,monkeypatch)
    clock=[1000.0]
    monkeypatch.setattr(recovery.time,'time',lambda:clock[0])
    recovery.tick(db,adapter,adopt_only=True)
    original=ExternalRuns(db).rows()[0]['claim_token']
    adapter.observation={'state':'ABSENT'}
    clock[0]=1601; recovery.tick(db,adapter)
    clock[0]=1640; recovery.tick(db,adapter)
    assert ExternalRuns(db).rows()[0]['state']=='LOST'
    clock[0]=1650; recovery.tick(db,adapter)
    assert len(adapter.launches)==1
    assert adapter.launches[0]['claim_token']!=original
    clock[0]=1660; recovery.tick(db,adapter)
    assert len(adapter.launches)==1


def test_adopt_only_does_not_restart_lost_work(tmp_path,monkeypatch):
    db,adapter=context(tmp_path,monkeypatch)
    adapter.observation={'state':'ABSENT'}
    recovery.tick(db,adapter,adopt_only=True)
    assert not adapter.launches


@pytest.mark.parametrize('replica_state', ['RUNNING', 'SUCCEEDED'])
def test_newer_replica_does_not_redirect_canonical_observation(tmp_path,monkeypatch,replica_state):
    db,adapter=context(tmp_path,monkeypatch)
    db.ensure_resources('q',2,user='test')
    recovery.tick(db,adapter,adopt_only=True)
    store=ExternalRuns(db)
    canonical=store.rows()[0]
    db.register_experiment_shards('experiment',['seed-0-v4-replica'])
    replica=store.claim('experiment','seed-0-v4-replica','q:1',now=canonical['created_at']+1)
    store.observe(replica['run_id'],replica_state,output_uri='/replica',output_checksum='abc')
    probes=[]
    monkeypatch.setattr(adapter,'probe',lambda *args: probes.append(args) or adapter.observation)
    recovery.tick(db,adapter)
    assert [(args[0]['resource_id'],args[2]) for args in probes]==[('q:0',canonical['claim_token'])]
    assert not adapter.launches
    assert db.experiment_states()['experiment']['lifecycle']=='ACTIVE'
    assert next(r for r in store.rows() if r['run_id']==replica['run_id'])['state']==replica_state


def test_completed_replica_does_not_complete_or_block_canonical_recovery(tmp_path,monkeypatch):
    db,adapter=context(tmp_path,monkeypatch)
    db.ensure_resources('q',2,user='test')
    db.register_experiment_shards('experiment',['seed-0','seed-0-v4-replica'])
    store=ExternalRuns(db)
    canonical=store.claim('experiment','seed-0','q:0',now=1000)
    store.observe(canonical['run_id'],'ABSENT',now=1601)
    store.observe(canonical['run_id'],'ABSENT',now=1640)
    replica=store.claim('experiment','seed-0-v4-replica','q:1',now=1650)
    store.observe(replica['run_id'],'SUCCEEDED',output_uri='/replica',output_checksum='abc',now=1700)
    adapter.observation={'state':'ABSENT'}
    recovery.tick(db,adapter)
    assert db.experiment_states()['experiment']['lifecycle']=='ACTIVE'
    assert len(adapter.launches)==1
    assert adapter.launches[0]['shard_id']=='seed-0'
    assert adapter.launches[0]['resource_id']=='q:0'


def test_restore_then_launch_preserves_cache_and_holds_lock(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'local',lambda p:Path(p).resolve())
    monkeypatch.setattr(worker,'ROOT',tmp_path/'worker')
    monkeypatch.setattr(worker,'PRIOR',tmp_path/'prior')
    (worker.PRIOR/'code').mkdir(parents=True)
    worker.ROOT.mkdir()
    monkeypatch.setattr(worker,'process_state',lambda *a:[])
    monkeypatch.setattr(worker,'device_idle',lambda:True)
    token='a'*32
    m=manifest(); gen=worker.checkpoint_manifest(m,20)
    archive=worker.ROOT/('incoming-'+token+'.tar')
    data={'launch.sh':b'exit 0',f'resume/{gen}/manifest.json':json.dumps(m).encode(),
          f'resume/{gen}/predictions-000000.jsonl':chunk(m)}
    with tarfile.open(archive,'w:') as tar:
        for name,payload in data.items():
            member=tarfile.TarInfo(name); member.size=len(payload)
            tar.addfile(member,io.BytesIO(payload))
    calls=[]
    def run(*a,**k):
        assert worker.locked(worker.ROOT/'external-recovery.lock')
        calls.append(a); return SimpleNamespace(returncode=0)
    monkeypatch.setattr(worker.subprocess,'run',run)
    request={'step':20,'token':token,'deadline':worker.time.time()+300,
             'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
    assert worker.execute(request)=={'exit_code':0}
    assert len(calls)==1
    assert (worker.ROOT/'step-20/checkpoints-corrected/seed-0'/gen/'predictions-000000.jsonl').read_bytes()==chunk(m)


def test_expired_launch_never_executes(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'local',lambda p:Path(p).resolve())
    monkeypatch.setattr(worker,'ROOT',tmp_path)
    with pytest.raises(RuntimeError,match='expired'):
        worker.execute({'step':20,'token':'a'*32,'deadline':0})


@pytest.mark.parametrize('suffix,absent',[
    ('projects/vision-mix/locations/us-east5-b/nodes/test-tpu was not found',True),
    ('projects/vision-mix was not found',False),
    ('projects/vision-mix/locations/us-east5-b/nodes/test-tpu-2 was not found',False)])
def test_cloud_not_found_must_identify_exact_node(tmp_path,monkeypatch,suffix,absent):
    db=make_database(tmp_path,accelerator='v6e-8')
    monkeypatch.setattr(worker,'local',lambda path:Path(path).resolve())
    adapter=recovery.Adapter(db)
    monkeypatch.setattr(recovery.subprocess,'run',lambda *a,**k:SimpleNamespace(
        returncode=1,stderr='(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND: '+suffix))
    resource={'resource_id':'q:0','tpu_name':'test-tpu'}
    if absent: assert adapter.cloud(resource)=='NOT_FOUND'
    else:
        with pytest.raises(RuntimeError,match='observation failed'): adapter.cloud(resource)


def test_low_controller_disk_does_not_fetch_more_prediction_payloads(tmp_path,monkeypatch):
    db=make_database(tmp_path,accelerator='v6e-8')
    monkeypatch.setattr(worker,'local',lambda path:Path(path).resolve())
    monkeypatch.setattr(recovery.shutil,'disk_usage',lambda path:SimpleNamespace(free=0))
    adapter=recovery.Adapter(db)
    monkeypatch.setattr(adapter,'call',lambda *a,**k:pytest.fail('payload fetch must be blocked'))
    m=manifest()
    with pytest.raises(RuntimeError,match='headroom'):
        adapter.retain({},20,{'manifest':m,'generation':worker.checkpoint_manifest(m,20)},'claim')
