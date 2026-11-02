"""Recover existing v4 hardware replicas, never create extra full evaluations.

The caller holds external-inference-controller.lock and replaces the old v4
observer timer. All payloads are verified local-disk SSH transfers; no GCS.
Only already installed, fingerprint-matching central2 v4 runtimes are supported.
Missing pinned public models are downloaded directly from Hugging Face.
"""
import base64
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import time

from jobman.board import build_snapshot, load_registry
from jobman.external import ExternalRuns
import inference_worker as worker
import v4_evaluations as evaluation
import v4_observe as observation
from prefetch_v4 import ADAPT as PREFETCH
from inference_recovery import observation_detail

ACTIVE = {'LAUNCHING', 'RUNNING', 'UNKNOWN'}
SPECS = {step: evaluation.experiment(step) for step in (20, 40)}
ZONE = evaluation.ZONE
SHARD = evaluation.SHARD


def progress_change_evidence(previous_detail, detail, *, now=None):
    """Record an actual same-run counter increase, never a refreshed guess."""
    now = time.time() if now is None else now
    empty = dict(last_progress_change_at=None,progress_delta=None,previous_progress=None)
    try:
        previous = json.loads(previous_detail) if isinstance(previous_detail,str) else previous_detail
        if not isinstance(previous,dict):return empty
        def timestamp(value):
            return type(value) in (int,float) and math.isfinite(value) and 0 < value <= now
        def counter(value):
            return type(value) is int and value >= 0
        if any(not isinstance(detail.get(key),str) or not detail[key]
               or previous.get(key)!=detail[key] for key in ('run_id','boot_id','phase')):
            return empty
        current_count=detail['progress']['completed'];previous_count=previous['progress']['completed']
        total=detail['progress']['total']
        at=detail['progress_observed_at'];before=previous['progress_observed_at']
        if (not all(counter(value) for value in (current_count,previous_count,total,previous['progress']['total']))
                or total==0 or max(current_count,previous_count)>total
                or previous['progress']['total']!=total
                or not timestamp(at) or not timestamp(before)
                or not 0 <= at-before <= 300 or now-at > 300):
            return empty
        if current_count > previous_count and at > before:
            return dict(last_progress_change_at=at,progress_delta=current_count-previous_count,
                        previous_progress=dict(completed=previous_count,total=total,observed_at=before))
        if current_count != previous_count:return empty
        # An unchanged observation retains the *original* positive event. Its
        # timestamp is never replaced with this controller cycle's time.
        event=previous.get('last_progress_change_at');delta=previous.get('progress_delta')
        baseline=previous.get('previous_progress')
        if (not timestamp(event) or not counter(delta) or delta<=0 or not isinstance(baseline,dict)
                or baseline.get('total')!=total or not counter(baseline.get('completed'))
                or baseline['completed']+delta!=current_count
                or not timestamp(baseline.get('observed_at'))
                or not 0 < event-baseline['observed_at'] <= 300 or event>before):
            return empty
        return dict(last_progress_change_at=event,progress_delta=delta,previous_progress=dict(baseline))
    except (KeyError,TypeError,ValueError):
        return empty

SUPPORT = r'''
import fcntl,importlib.metadata
SOURCE=Path('/home/rebecca/olmo3-step118-aime2225-v4-20260904')
PYTHON=Path('/home/rebecca/.venvs/posttraining8k-sft/bin/python')
def lock_busy(path):
    path=local(path)
    if not path.exists():return False
    with path.open('rb') as held:
        try:fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False
def runtime_fingerprint():
    paths=[SOURCE/'run_checkpoint.py',SOURCE/'prefetch_model.py',
           SOURCE/'code/workflow/run.py',SOURCE/'code/workflow/task_configs.py',
           SOURCE/'code/repo/eval/engine.py',SOURCE/'code/repo/eval/backend.py',
           SOURCE/'code/olmes/REVISION',PYTHON]
    if not all(local(p).is_file() for p in paths):return None
    assert local(SOURCE/'code/olmes/REVISION').read_text().strip()=='5a51f502d463b8cdc4a2dcad7d7096c41ff1197e'
    versions=subprocess.check_output([str(PYTHON),'-c',
        'import importlib.metadata,json;print(json.dumps({n:importlib.metadata.version(n) for n in ("jax","jaxlib","libtpu","easydel","transformers","orbax-checkpoint")},sort_keys=True))'],text=True,timeout=30)
    return hashlib.sha256(b''.join(local(p).read_bytes() for p in paths)+versions.encode()).hexdigest()
def device_idle():
    return device_pids('accel',4)==[]
'''


def remote_source():
    source = observation.remote_source()
    source = source.replace(observation.REMOTE, SUPPORT + observation.REMOTE)
    marker = "boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),observed_at=time.time())"
    replacement = ("boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),observed_at=time.time(),"
        "runtime_fingerprint=runtime_fingerprint(),idle=device_idle(),"
        "lock_busy=lock_busy(root.parent/'v4-replica.lock') or "
        "lock_busy(root.parent.parent/'fleet-v4-device.lock'))")
    assert marker in source
    return source.replace(marker, replacement)


def runner_source():
    """Hold device and step locks throughout restore, HF fetch, and inference."""
    source = evaluation.RUNNER
    marker = "held=(root/'v4-replica.lock').open('a');fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)"
    source = source.replace(marker,
        "device_held=(root.parent/'fleet-v4-device.lock').open('a');fcntl.flock(device_held,fcntl.LOCK_EX|fcntl.LOCK_NB)\n" + marker)
    preparation = r'''
import hashlib,json,re,subprocess,tarfile
LOCAL_FS={'ext4','xfs','btrfs'}
'''+inspect.getsource(worker.local)+inspect.getsource(worker.immutable)+inspect.getsource(worker.device_pids)+SUPPORT+r'''
assert runtime_fingerprint()==os.environ['JOBMAN_V4_RUNTIME_FINGERPRINT'],'runtime changed after claim'
assert device_idle(),'TPU occupied; no process stopped'
local(root)
work=local(root/'v4-replica-20260905')
assert not (work/'outputs/seed-0/finalize/protocol-manifest.json').exists(),'existing final result needs observation'
bundle=local(work/('resume-'+TOKEN+'.tar'))
assert hashlib.sha256(bundle.read_bytes()).hexdigest()==os.environ['JOBMAN_V4_RESUME_SHA256']
with tarfile.open(bundle,'r:') as archive:
    members=archive.getmembers()
    assert len({m.name for m in members})==len(members)
    for member in members:
        assert member.isfile() and member.size<=16*1024*1024
        assert re.fullmatch(r'generation-[0-9a-f]{24}/(?:manifest.json|predictions-[0-9]{6}.jsonl)',member.name)
        data=archive.extractfile(member).read()
        immutable(work/'checkpoints/seed-0'/member.name,data)
if not local(root/'model-manifest.json').is_file():
    # Public pinned model, direct HF -> this worker's verified local disk.
    exec(PREFETCH_SOURCE)
assert time.time()<=DEADLINE,'launch deadline expired during preparation'
'''
    preparation = preparation.replace('exec(PREFETCH_SOURCE)', 'exec('+repr(PREFETCH)+')')
    return source.replace(evaluation.PREFIX, preparation+evaluation.PREFIX, 1)


class Adapter(observation.Observer):
    def call(self, run, step, action, **extra):
        request = dict(step=step, token=run.get('claim_token', '0'*32), action=action, **extra)
        result = self.ssh(run, 'python3 -c '+shlex.quote(remote_source())+' '+shlex.quote(json.dumps(request)))
        return json.loads(result.stdout.strip().splitlines()[-1])

    def ssh(self, resource, command, timeout=90):
        result = subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',resource['tpu_name'],
            '--project=vision-mix','--zone='+ZONE,'--worker=0','--command='+command],
            capture_output=True,text=True,timeout=timeout)
        if result.returncode:
            raise RuntimeError('worker observation/action failed: '+result.stderr[-1200:])
        return result

    def probe(self, resource, step):
        if resource.get('zone', ZONE) != ZONE:
            raise RuntimeError('replica owner zone mismatch')
        result = subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',resource['tpu_name'],
            '--project=vision-mix','--zone='+ZONE,'--format=json'],capture_output=True,text=True,timeout=40)
        if result.returncode:
            node=f'projects/vision-mix/locations/{ZONE}/nodes/{resource["tpu_name"]}'
            if ('(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND:' in result.stderr
                    and re.search(re.escape(node)+r'(?:[^a-zA-Z0-9-]|$)',result.stderr)):
                return {'state':'ABSENT','detail':'Cloud API explicitly reports exact node NOT_FOUND'}
            raise RuntimeError('cloud observation failed: '+result.stderr[-600:])
        info=json.loads(result.stdout)
        assert info['name'].endswith('/locations/'+ZONE+'/nodes/'+resource['tpu_name'])
        assert info['acceleratorType']=='v4-8' and len(info['networkEndpoints'])==1
        current=self.db.resource(resource['resource_id'])
        if current and current['tpu_name']==resource['tpu_name']:
            self.db.record_resource_observation(resource['resource_id'],vm_state=info['state'],
                queued_resource_state='UNKNOWN',observed_at=time.time())
        if info['state']!='READY':return {'state':'UNKNOWN','detail':'TPU state '+info['state']}
        result=self.call(resource,step,'probe')
        result['state']=('RUNNING' if result['processes'] or result['lock_busy']
                         else 'ABSENT' if result['idle'] else 'UNKNOWN')
        if result['final']:result['state']='SUCCEEDED'
        return result

    def remember(self, run, step, result):
        if result.get('runtime_fingerprint'):
            worker.immutable(self.root(run)/'runtime-fingerprint',result['runtime_fingerprint'].encode())
        return self.retain(run,step,result) if result.get('manifest') else 0

    def fingerprint(self, history):
        fingerprints={path.read_text() for run in history
                      if (path:=self.root(run)/'runtime-fingerprint').is_file()}
        if len(fingerprints)!=1:
            raise RuntimeError('no single verified replica runtime fingerprint retained')
        return fingerprints.pop()

    def bundle(self, step, history):
        """Merge only the exact v4 generation, never canonical v6e caches."""
        files={}; generation=None
        for run in history:
            root=self.root(run)
            index=root/'generation'
            if not index.is_file():continue
            name=index.read_text()
            if not re.fullmatch('generation-[0-9a-f]{24}',name):raise RuntimeError('invalid retained generation')
            if generation is not None and generation!=name:raise RuntimeError('replica generation changed')
            generation=name
            cache=worker.local(root/name)
            manifest=json.loads((cache/'manifest.json').read_text())
            if worker.checkpoint_manifest(manifest,step)!=name:raise RuntimeError('retained generation digest mismatch')
            data={name+'/manifest.json':json.dumps(manifest,sort_keys=True).encode()}
            for i in range(len(manifest['chunks'])):
                path=worker.local(cache/f'predictions-{i:06d}.jsonl')
                if path.is_file():
                    payload=path.read_bytes();worker.validate_chunk(payload,manifest,i)
                    data[name+'/'+path.name]=payload
            for key,value in data.items():
                if key in files and files[key]!=value:raise RuntimeError('conflicting immutable replica predictions')
                files[key]=value
        return files

    def launch(self, resource, step, run, history, fingerprint):
        files=self.bundle(step,history)
        if shutil.disk_usage(self.artifacts).free < 1536*1024**2+sum(map(len,files.values())):
            raise RuntimeError('controller disk headroom below 1.5 GiB plus replica resume bundle')
        root=self.root(run);root.mkdir(parents=True,exist_ok=True)
        worker.immutable(root/'runtime-fingerprint',fingerprint.encode())
        payload=root/'resume.tar'
        with tarfile.open(payload,'x:') as archive:
            for name,data in sorted(files.items()):
                member=tarfile.TarInfo(name);member.size=len(data);member.mode=0o600
                archive.addfile(member,io.BytesIO(data))
        source=runner_source();digest=hashlib.sha256(source.encode()).hexdigest()
        runner=root/('runner-'+digest+'.py');worker.immutable(runner,source.encode())
        remote=f'{evaluation.ROOT}/step-{step}/v4-replica-20260905'
        # Verify locality before staging and repeat READY, idle, lock and runtime
        # checks immediately before dispatch. Cached board freshness is unused.
        fresh=self.probe(resource,step)
        if fresh['state']!='ABSENT' or not fresh.get('idle') or fresh.get('runtime_fingerprint')!=fingerprint:
            raise RuntimeError('fresh launch preflight no longer matches idle compatible worker')
        guard='import subprocess;from pathlib import Path\n'+inspect.getsource(worker.local)
        guard='LOCAL_FS='+repr(worker.LOCAL_FS)+'\n'+guard
        guard+=f'local({remote!r}).mkdir(parents=True,exist_ok=True)\n'
        self.ssh(resource,'python3 -c '+shlex.quote(guard))
        for source_path,destination in [(payload,remote+'/resume-'+run['claim_token']+'.tar'),(runner,remote+'/'+runner.name)]:
            subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',str(worker.local(source_path)),
                resource['tpu_name']+':'+destination,'--project=vision-mix','--zone='+ZONE,'--worker=0'],
                check=True,capture_output=True,text=True,timeout=180)
        command=('nohup env JOBMAN_V4_REPLICA_TOKEN='+run['claim_token']+
            ' JOBMAN_V4_RUNTIME_FINGERPRINT='+fingerprint+
            ' JOBMAN_V4_RESUME_SHA256='+hashlib.sha256(payload.read_bytes()).hexdigest()+
            ' /home/rebecca/.venvs/posttraining8k-sft/bin/python -u '+shlex.quote(remote+'/'+runner.name)+
            f' {step} {worker.REVISIONS[step]} {run["claim_token"]} {run["created_at"]+300}'+
            ' >>'+shlex.quote(remote+'/evaluation.log')+' 2>&1 </dev/null & echo EVALUATOR_PID=$!')
        self.ssh(resource,command)


def tick(database, *, launch=False, adapter=None):
    from shared_inference_controller import enabled, transitioning
    if enabled(database) or transitioning(database):return []
    """Observe + retain; launch only replacements of existing confirmed-lost replicas."""
    adapter=adapter or Adapter(database)
    store=ExternalRuns(database)
    snapshot=build_snapshot(database,load_registry(database.root/'control-board.yaml'))
    experiments={row['experiment_id']:row for row in snapshot['experiments']}
    diagnostics=[]
    for step,experiment_id in SPECS.items():
        experiment=experiments.get(experiment_id)
        if not experiment:continue
        history=[r for r in store.rows(experiment_id) if r['shard_id']==SHARD]
        if not history:continue  # Never turn every newly granted TPU into another duplicate full run.
        active=[r for r in history if r['state'] in ACTIVE]
        for run in active:
            row=dict(experiment_id=experiment_id,resource_id=run['resource_id'],run_id=run['run_id'],adapter='v4-replica')
            try:
                result=adapter.probe(run,step)
                count=adapter.remember(run,step,result)
                state=result['state'];final={}
                if state=='SUCCEEDED':
                    if count==3840:
                        uri,checksum=adapter.finish(run,step)
                        final=dict(output_uri=uri,output_checksum=checksum)
                    else:state='RUNNING'
                detail=observation_detail(run,result,count,canonical=False,phase='replica-'+state.lower())
                detail.update(progress_change_evidence(run.get('detail'),detail))
                current=store.observe(run['claim_token'],state,detail=json.dumps(detail,sort_keys=True),**final)
                row.update(status=current['state'],retained_count=count)
            except Exception as exc:
                current=next(r for r in store.rows(experiment_id) if r['claim_token']==run['claim_token'])
                if current['state'] in ACTIVE:
                    store.observe(run['claim_token'],'UNKNOWN',detail=str(exc)[-1600:])
                row.update(status='UNKNOWN',reason=str(exc)[-1600:])
            diagnostics.append(row)
        # Confirmed loss and dispatch occur on separate cycles. Completion of
        # canonical work never causes a new replica to be launched.
        if active or experiment['lifecycle']!='ACTIVE' or history[-1]['state']=='SUCCEEDED':continue
        assigned=[r for r in experiment['assigned_resources']
                  if r['region']=='us-central2' and r['accelerator']=='v4-8']
        owners={r['resource_id'] for r in store.rows() if r['state'] in ACTIVE}
        for resource in assigned:
            row=dict(experiment_id=experiment_id,resource_id=resource['resource_id'],adapter='v4-replica')
            if resource['resource_id'] in owners:
                diagnostics.append({**row,'status':'BUSY','reason':'Another external claim owns this resource'});continue
            capacity=resource.get('job_status')=='RUNNING' and any(
                j['job_id']==resource.get('job_id') and j['role']=='CAPACITY_REQUEST' for j in experiment['jobs'])
            if not capacity:
                diagnostics.append({**row,'status':'WAITING_CAPACITY_HOLD'});continue
            try:
                fresh=adapter.probe(resource,step)
                if fresh['state']!='ABSENT' or not fresh.get('idle'):
                    diagnostics.append({**row,'status':'NOT_FRESH_IDLE','reason':fresh.get('detail',fresh['state'])});continue
                fingerprint=adapter.fingerprint(history)
                if fresh.get('runtime_fingerprint')!=fingerprint:
                    diagnostics.append({**row,'status':'BLOCKED_RUNTIME','reason':'Matching prepared regional v4 runtime required'});continue
                if not launch:
                    diagnostics.append({**row,'status':'READY_TO_RESUME'});break
                run=store.claim(experiment_id,SHARD,resource['resource_id'],expected_tpu_name=resource['tpu_name'])
                try:
                    adapter.launch(resource,step,run,history,fingerprint)
                    diagnostics.append({**row,'status':'LAUNCHING','run_id':run['run_id']})
                except Exception as exc:
                    store.observe(run['claim_token'],'UNKNOWN',detail='Launch outcome requires fresh observation: '+str(exc)[-1400:])
                    diagnostics.append({**row,'status':'UNKNOWN','run_id':run['run_id'],'reason':str(exc)[-1400:]})
                break  # A claim fences every remaining candidate, even on uncertain SSH failure.
            except Exception as exc:
                diagnostics.append({**row,'status':'BLOCKED','reason':str(exc)[-1600:]})
    return diagnostics
