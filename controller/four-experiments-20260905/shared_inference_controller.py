"""Controller for shared OLMo chunks. No TPU lifecycle or GCS operations.

The authenticated broker is loopback-only, reached by each evaluator through
its own SSH reverse tunnel. Workload ownership survives transport uncertainty.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

from jobman.board import build_snapshot, load_registry
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_observations import begin_worker_observation, publish_worker_observations
import inference_worker as common
from sft_assignment_policy import REASSIGNED_RESOURCES, effective_assignments

HERE = Path(__file__).resolve().parent
REMOTE = '/home/rebecca/four-experiments-20260905/shared-olmo'
ADAPTER = 'shared-olmo-inference'
ACTIVE = {'LAUNCHING', 'RUNNING', 'UNKNOWN'}
TERMINAL = {'LOST', 'SUCCEEDED'}
SPECS = {step: f'olmo3-posttraining8k-step{step}-aime2022-2025-seed0-20260905' for step in (20, 40)}
INITIAL = {20: 'olmo3-v6e8-retry4-east5b-20260826:2', 40: 'olmo3-v6e8-retry4-east5b-20260826:0'}
ADOPTED = set(INITIAL.values()) | {'qwen3vl-visualprobe-v4x5-track-20260902:0', 'qwen3vl-visualprobe-v4x5-track-20260902:3'}
CAPSULE_SHA = '6a91f934dfb8256d81b8ed09578d5621d45d6ea358b61c3f90b30272e22622b9'
BACKEND_SHA = 'd664d41c2650bfc742f9aeadc0db61b2cd5fad8f6c466e6b873ba187590a63b5'


def atomic(path, value, mode=0o600):
    path = common.local(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    with temporary.open('w') as stream:
        os.chmod(temporary, mode)
        json.dump(value, stream, sort_keys=True)
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def control_root(db):
    return common.local(db.root / 'shared-inference-controller')


def enabled(db):
    path = control_root(db) / 'control.json'
    return path.is_file() and json.loads(path.read_text()).get('enabled') is True


def transitioning(db):
    path=control_root(db)/'migration.json'
    return path.is_file() and json.loads(path.read_text()).get('phase') in {'STOPPING','STOPPED','RELEASING'}


def topology(resource):
    pair = resource['zone'], resource['accelerator']
    if pair == ('us-east5-b', 'v6e-8'):
        return dict(workers=1, chips=8, family='vfio', prior=str(common.PRIOR))
    if pair == ('us-central2-b', 'v4-8'):
        return dict(workers=1, chips=4, family='accel', prior='/home/rebecca/olmo3-step118-aime2225-v4-20260904')
    if pair in {('asia-northeast1-b', 'v6e-32'),('us-east5-b','v6e-32'),('europe-west4-a','v6e-32')}:
        return dict(workers=8, chips=4, family='vfio', prior=str(common.PRIOR))
    raise ValueError('No validated shared worker runtime for topology')


def shard_id(step, resource_id):
    return 'seed-0' if resource_id == INITIAL[step] else 'shared-worker-' + hashlib.sha256(resource_id.encode()).hexdigest()[:16]


def require_no_ambiguous_legacy_install(root,resource,index):
    """Pre-lock SSH timeouts cannot be repaired by assuming the TPU is idle."""
    runs=common.local(Path(root)/'runs')
    if not runs.exists():return
    for directory in runs.iterdir():
        request=directory/'run.json'
        if not request.is_file():continue
        previous=json.loads(request.read_text())['resource']
        if any(previous.get(k)!=resource.get(k) for k in ('tpu_name','zone')):continue
        guarded=directory/str(index)/'runtime-installation-attempt.json'
        if guarded.is_file() and json.loads(guarded.read_text()).get('guard_version')==1:continue
        log=directory/'stage.log'
        if not log.is_file():continue
        for line in log.read_text(errors='replace').splitlines():
            try:record=json.loads(line)
            except ValueError:continue
            error=record.get('error','')
            if (record.get('worker_index')==index and 'inference_runtime' in error
                    and 'install' in error and 'timed out' in error):
                raise RuntimeError('Legacy runtime installation timeout requires explicit reconciliation; idle TPU does not prove installer absence')


def assignments(db):
    snapshot = build_snapshot(db, load_registry(db.root / 'control-board.yaml'))
    holds = {j['job_id'] for e in snapshot['experiments'] for j in e['jobs'] if j['role'] == 'CAPACITY_REQUEST'}
    overrides = effective_assignments(db)
    result = {}
    for experiment in snapshot['experiments']:
        if experiment['lifecycle'] != 'ACTIVE' or experiment['experiment_id'] not in SPECS.values():
            continue
        step = next(s for s, eid in SPECS.items() if eid == experiment['experiment_id'])
        resources = {r['resource_id']: r for r in experiment['assigned_resources']}
        resources.update({r['resource_id']: r for r in snapshot.get('resources', [])
                          if overrides.get(r['resource_id']) == experiment['experiment_id']})
        for resource in resources.values():
            # This explicit handoff survives stale board-editor saves. The SFT
            # adapter performs its own fresh positive ownership checks.
            if (resource['resource_id'] in overrides
                    and overrides[resource['resource_id']] != experiment['experiment_id']):
                continue
            try: topology(resource)
            except ValueError: continue
            if resource['resource_id'] not in ADOPTED and not (resource.get('job_status') == 'RUNNING' and resource.get('job_id') in holds):
                continue
            result[resource['resource_id']] = dict(resource, step=step, experiment_id=experiment['experiment_id'])
    result.update(borrowed_spares(db, snapshot, overrides, result, holds))
    return result


def borrowed_spares(db, snapshot, overrides, assigned, holds):
    """Let unfinished shared inference use spares of an already-running trainer.

    This is eligibility only: the launch path still checks fresh cloud identity,
    every device idle, and a transactional claim. Recovery reservations win.
    """
    training = {e['experiment_id'] for e in snapshot['experiments']
                if e.get('task_kind') == 'training' and e['lifecycle'] == 'ACTIVE'}
    pending = [e['experiment_id'] for e in snapshot['experiments']
               if e['lifecycle'] == 'ACTIVE' and e['experiment_id'] in SPECS.values()]
    if not pending or not training:
        return {}
    runs = ExternalRuns(db).rows()
    occupied = {r['resource_id']:r for r in runs if r['state'] in ACTIVE}
    running = {r['experiment_id'] for r in runs if r['state'] == 'RUNNING'} & training
    if not running:
        return {}
    path = db.root/'training-takeover-assignments.json'
    # A handoff reservation must not be borrowed while its inference is draining.
    reserved = set(json.loads(path.read_text())) if path.is_file() else set()
    owners = {r['resource_id']: e['experiment_id'] for e in snapshot['experiments']
              for r in e['assigned_resources']}
    owners.update(overrides)
    queues = {q['name']:q for q in snapshot['queues']}
    counts = {eid:sum(r['experiment_id']==eid for r in assigned.values()) for eid in pending}
    result = {}
    for raw in sorted(snapshot['resources'], key=lambda r:r['resource_id']):
        rid = raw['resource_id']
        if (rid in reserved or rid in assigned
                or owners.get(rid) not in running
                or raw.get('job_status') != 'RUNNING' or raw.get('job_id') not in holds):
            continue
        queue = queues[raw['queue']]
        resource = dict(raw, zone=queue['zone'], project=queue['project'])
        try:
            topology(resource)
        except ValueError:
            continue
        owner = occupied.get(rid)
        if owner:
            # Preserve our exact post-claim assignment during staging; never
            # reinterpret another owner's claim as a free spare.
            eid = owner['experiment_id']
            if eid not in pending:
                continue
            step = next(s for s,value in SPECS.items() if value == eid)
            if (owner.get('tpu_name') != resource['tpu_name']
                    or owner.get('zone') != resource['zone']
                    or owner.get('shard_id') != shard_id(step, rid)):
                continue
        else:
            eid = min(pending, key=lambda e:(counts[e],e))
        step = next(s for s,value in SPECS.items() if value == eid)
        result[rid] = dict(resource, experiment_id=eid, step=step, borrowed_from_training=owners[rid])
        counts[eid] += 1
    return result


def live_assignment(db, run):
    resource = assignments(db).get(run['resource_id'])
    if not resource or resource['tpu_name'] != run['tpu_name'] or resource['zone'] != run['zone'] or resource['experiment_id'] != run['experiment_id']:
        raise RuntimeError('Shared worker assignment changed')
    current = next((r for r in ExternalRuns(db).rows(run['experiment_id']) if r['run_id'] == run['run_id']), None)
    if not current or current['state'] not in ACTIVE:
        raise RuntimeError('Shared resource claim no longer active')
    return resource


def observe_failure_as_unknown(database, store, run, detail):
    """Fail closed unless a fresh public read proves this claim is no owner."""
    try:
        store.observe(run['claim_token'], 'UNKNOWN', detail=detail)
        return 'UNKNOWN'
    except ValueError:
        current = next((row for row in store.rows(run['experiment_id'])
                        if row['claim_token'] == run['claim_token']), None)
        if current is not None and current['state'] in TERMINAL:
            return current['state']
        shard = next((dict(row) for row in database.experiment_shards(run['experiment_id'])
                      if row['shard_id'] == run['shard_id']), None)
        if shard is not None and shard['current_claim_token'] != run['claim_token']:
            return 'SUPERSEDED'
        # Invalid observations and failures against a still-current claim are
        # programming/state errors, not evidence that ownership disappeared.
        raise


PROBE = r'''
import hashlib,json,os,re,subprocess,time,urllib.request
from pathlib import Path
q=REQUEST
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().rsplit('/',1)[-1]==q['zone']
assert subprocess.check_output(['findmnt','-T','/home/rebecca','-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
directory=Path('/dev/vfio') if q['family']=='vfio' else Path('/dev')
devices=[str(p) for p in directory.iterdir() if (p.name.isdecimal() if q['family']=='vfio' else re.fullmatch('accel[0-9]+',p.name))]
assert len(devices)==q['chips']
processes=[]
run_id=q.get('run_id')
assert run_id is None or isinstance(run_id,str) and re.fullmatch('[0-9a-f]{32}',run_id)
for p in Path('/proc').iterdir():
 if not p.name.isdecimal():continue
 try:
  env=(p/'environ').read_bytes().split(b'\0');stat=(p/'stat').read_text().rsplit(')',1)[1].split()
 except (OSError,UnicodeError):continue
 matches=any(v.startswith(b'JOBMAN_SHARED_RUN_ID=') and re.fullmatch(b'[0-9a-f]{32}',v.split(b'=',1)[1]) for v in env) if run_id is None else ('JOBMAN_SHARED_RUN_ID='+run_id).encode() in env
 if stat[0]!='Z' and matches:
  processes.append({'pid':int(p.name),'start_ticks':stat[19],'kind':'evaluator'})
users=device_pids(q['family'],q['chips'])
verified=[]
for p in processes:
 try:
  stat=(Path('/proc')/str(p['pid'])/'stat').read_text().rsplit(')',1)[1].split()
 except (OSError,IndexError):continue
 if stat[0]!='Z' and stat[19]==p['start_ticks']:verified.append(p)
processes=verified
boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
expected=[]
for identity in q.get('expected_identities',[]):
 assert type(identity['pid']) is int and identity['pid']>0 and isinstance(identity['pid_start_ticks'],str)
 state='UNKNOWN'
 if boot_id!=identity['boot_id']:state='ABSENT'
 else:
  try:
   stat=(Path('/proc')/str(identity['pid'])/'stat').read_text().rsplit(')',1)[1].split()
   state='PRESENT' if stat[0]!='Z' and stat[19]==identity['pid_start_ticks'] else 'ABSENT'
  except (FileNotFoundError,ProcessLookupError):state='ABSENT'
  except (OSError,IndexError,UnicodeError):pass
 expected.append(dict(identity=identity,state=state))
files={}
for name,path in q.get('files',{}).items():
 p=Path(path)
 if p.is_file():files[name]=hashlib.sha256(p.read_bytes()).hexdigest()
print('SHARED_PROBE='+json.dumps(dict(observed_at=time.time(),boot_id=boot_id,processes=processes,device_pids=users,assigned_work_active=any(p['pid'] in users for p in processes) if users is not None else None,expected_processes=expected,idle=users==[] and not processes and all(p['state']=='ABSENT' for p in expected),files=files)))
'''


class Adapter:
    _cloud_locks_guard=threading.Lock()
    _cloud_locks={}

    def __init__(self, db):
        from shared_chunks import SharedChunks
        self.db = db
        self.ledger = SharedChunks(db.root / 'shared-inference')
        self.root = control_root(db)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def run_dir(self, run):
        return common.local(self.root / 'runs' / run['run_id'])

    def ssh(self, resource, index, command, timeout=120):
        result = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', resource['tpu_name'],
            '--project=vision-mix', '--zone=' + resource['zone'], '--worker=' + str(index), '--command=' + command],
            capture_output=True, text=True, timeout=timeout)
        if result.returncode: raise RuntimeError('Worker SSH failed: ' + result.stderr[-1000:])
        return result.stdout

    def scp(self, resource, index, path, destination, timeout=180):
        result = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(common.local(path)),
            resource['tpu_name'] + ':' + destination, '--project=vision-mix', '--zone=' + resource['zone'],
            '--worker=' + str(index)], capture_output=True, text=True, timeout=timeout)
        if result.returncode: raise RuntimeError('Worker staging failed: ' + result.stderr[-1000:])

    def cloud(self, resource):
        # The eight local-host preparation threads share one cloud resource.
        # Serialize their probes so a slower sibling cannot overwrite newer
        # evidence or spuriously fail staging on the monotonic database guard.
        with self._cloud_locks_guard:
            lock=self._cloud_locks.setdefault(resource['resource_id'],threading.Lock())
        with lock:return self._cloud(resource)

    def record_cloud(self, resource, identity, state, observed_at):
        accepted=self.db.record_resource_observation(resource['resource_id'],vm_state=state,
            queued_resource_state='UNKNOWN',observed_at=observed_at,expected_identity=identity)
        if accepted:return
        # A fleet probe may finish after this probe started and win the
        # monotonic write. Accept only its newer, error-free evidence for this
        # exact resource incarnation and exact VM state.
        current_identity=self.db.resource_observation_identity(resource['resource_id'])
        current=self.db.resource_observations().get(resource['resource_id'])
        now=time.time()
        if (current_identity!=identity or current is None
                or json.loads(current['identity_json'])!=identity
                or current['vm_state']!=state or current['error'] is not None
                or type(current['observed_at']) not in (int,float)
                or not observed_at<current['observed_at']<=now
                or now-current['observed_at']>=120):
            raise RuntimeError('Cloud observation rejected because resource identity changed or newer evidence is not an exact fresh match')

    def _cloud(self, resource):
        identity=self.db.resource_observation_identity(resource['resource_id'])
        if identity is None:raise RuntimeError('Cloud observation resource no longer exists')
        identity=dict(identity)
        expected=dict(project='vision-mix',tpu_name=resource['tpu_name'],zone=resource['zone'],accelerator=resource['accelerator'])
        if any(identity.get(key)!=value for key,value in expected.items()):
            raise RuntimeError('Cloud observation identity differs from assigned TPU topology/project')
        observed_at=time.time()
        result = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', resource['tpu_name'],
            '--project=vision-mix', '--zone=' + resource['zone'], '--format=json'], capture_output=True, text=True, timeout=40)
        node = f'projects/vision-mix/locations/{resource["zone"]}/nodes/{resource["tpu_name"]}'
        if result.returncode:
            if '(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND:' in result.stderr and re.search(re.escape(node)+r'(?:[^a-zA-Z0-9-]|$)',result.stderr):
                self.record_cloud(resource,identity,'NOT_FOUND',observed_at)
                return {'state':'NOT_FOUND'}
            raise RuntimeError('Cloud observation uncertain: '+result.stderr[-700:])
        info=json.loads(result.stdout)
        assert info['name']==node
        assert info['acceleratorType']==resource['accelerator']
        if info['state']=='READY':assert len(info['networkEndpoints'])==topology(resource)['workers']
        self.record_cloud(resource,identity,info['state'],observed_at)
        return info

    def probe(self, resource, index, run_id=None, files=None, expected_identities=None):
        shape=topology(resource)
        board_identity = begin_worker_observation(self.db, resource,
            workers_expected=shape["workers"], indexes=[index])
        request=dict(zone=resource['zone'],family=shape['family'],chips=shape['chips'],run_id=run_id,files=files or {},expected_identities=expected_identities or [])
        output=self.ssh(resource,index,'python3 -c '+shlex.quote('REQUEST='+repr(request)+'\n'+inspect.getsource(common.device_pids)+'\n'+PROBE))
        result=json.loads(next(line.split('=',1)[1] for line in output.splitlines() if line.startswith('SHARED_PROBE=')))
        if not 0<=time.time()-result['observed_at']<120:raise RuntimeError('Stale worker observation')
        publish_worker_observations(self.db, resource["resource_id"], board_identity,
            workers_expected=shape["workers"], workers=[dict(result, index=index)])
        return result

    def launch(self, resource, run):
        live_assignment(self.db,run)
        directory=self.run_dir(run);directory.mkdir(parents=True,exist_ok=True,mode=0o700)
        atomic(directory/'run.json',dict(resource=resource,run=run))
        # A timer's oneshot cgroup must not kill its long-lived SSH tunnels.
        subprocess.run(['systemd-run','--collect','--user','--unit=jobman-shared-'+run['run_id'],
            '--property=Type=exec','--property=UMask=0077',
            '--property=StandardOutput=append:'+str(directory/'stage.log'),
            '--property=StandardError=append:'+str(directory/'stage.log'),
            sys.executable,str(Path(__file__)),'--stage',str(directory/'run.json')],
            check=True,capture_output=True,text=True,timeout=30)

    def stage_alive(self, run):
        if (self.run_dir(run)/'preparation-complete.json').is_file():return False
        path=self.run_dir(run)/'stage-process.json'
        if not path.is_file():return False
        value=json.loads(path.read_text())
        try:
            stat=(Path('/proc')/str(value['pid'])/'stat').read_text().rsplit(')',1)[1].split()
            return stat[0]!='Z' and stat[19]==value['start_ticks']
        except OSError:return False

    def prepare_worker(self, resource, run, index):
        live_assignment(self.db,run)
        shape=topology(resource)
        if type(index) is not int or not 0<=index<shape['workers']:raise RuntimeError('Invalid local worker index')
        require_no_ambiguous_legacy_install(self.root,resource,index)
        if self.cloud(resource)['state']!='READY':raise RuntimeError('TPU not READY at preparation')
        if not self.probe(resource,index)['idle']:raise RuntimeError('Worker occupied or unknown; not stopped')
        files=[HERE/'shared_inference_worker.py',HERE/'shared_chunks.py',HERE/'inference_worker.py',HERE/'inference_runtime.py',HERE/'olmo/run_checkpoint.py',HERE/'olmo/prefetch_model.py']
        digest=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
        source=REMOTE+'/source-'+digest
        self.ssh(resource,index,'mkdir -p '+shlex.quote(source)+'; chmod 700 '+shlex.quote(source))
        staged=subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',*[str(common.local(path)) for path in files],
            resource['tpu_name']+':'+source+'/', '--project=vision-mix','--zone='+resource['zone'],'--worker='+str(index)],
            capture_output=True,text=True,timeout=180)
        if staged.returncode:raise RuntimeError('Shared source staging failed: '+staged.stderr[-1000:])
        expected_source={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        verify_source='import hashlib,subprocess;from pathlib import Path;root=Path('+repr(source)+');expected='+repr(expected_source)+';assert subprocess.check_output(["findmnt","-T",str(root),"-n","-o","FSTYPE"],text=True).strip() in {"ext4","xfs","btrfs"};assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in expected.items())'
        self.ssh(resource,index,'python3 -c '+shlex.quote(verify_source))
        preparation_check=('import sys;sys.path.insert(0,'+repr(source)+');'
            'from shared_inference_worker import runtime_preparation_guard,require_device_idle\n'
            'with runtime_preparation_guard():\n require_device_idle('+repr(shape['family'])+','+repr(shape['chips'])+')')
        self.ssh(resource,index,'python3 -c '+shlex.quote(preparation_check))
        model_root=str(common.ROOT/f'step-{resource["step"]}')
        runtime_files={'backend':shape['prior']+'/code/repo/eval/backend.py','engine':shape['prior']+'/code/repo/eval/engine.py','workflow':shape['prior']+'/code/workflow/run.py','python':str(common.PYTHON)}
        observed=self.probe(resource,index,files=runtime_files)
        if len(observed['files'])!=len(runtime_files):
            if resource['zone'] not in {'asia-northeast1-b','us-east5-b','europe-west4-a'}:raise RuntimeError('Existing validated regional runtime missing')
            capsule=self.db.root/'external-runtime/capsule.tar.gz'
            attempt_receipt=self.run_dir(run)/str(index)/'runtime-installation-attempt.json'
            if attempt_receipt.exists():
                raise RuntimeError('This attempt already started runtime installation; do not overwrite or duplicate an uncertain installer')
            # A new attempt never overwrites bytes a surviving installer may
            # still be reading after its controller's SSH timeout.
            remote_capsule=source+'/capsule-'+run['run_id']+'.tar.gz'
            self.scp(resource,index,capsule,remote_capsule,timeout=900)
            atomic(attempt_receipt,dict(
                guard_version=1,tpu_name=resource['tpu_name'],zone=resource['zone'],worker_index=index,
                capsule_sha256=CAPSULE_SHA,remote_capsule=remote_capsule))
            install=('import sys;sys.path.insert(0,'+repr(source)+');from inference_runtime import install;'
                'from shared_inference_worker import runtime_preparation_guard,require_device_idle\n'
                'with runtime_preparation_guard():\n'
                ' require_device_idle('+repr(shape['family'])+','+repr(shape['chips'])+')\n'
                ' install('+repr(remote_capsule)+','+repr(CAPSULE_SHA)+')')
            self.ssh(resource,index,'python3 -c '+shlex.quote(install),timeout=900)
            observed=self.probe(resource,index,files=runtime_files)
            if len(observed['files'])!=len(runtime_files):raise RuntimeError('Runtime installation incomplete')
        if observed['files']['backend']!=BACKEND_SHA:
            raise RuntimeError('Backend differs from the pinned, audited producer runtime')
        if resource['zone'] in {'us-east5-b','asia-northeast1-b','europe-west4-a'}:
            expected_runtime=(self.db.root/'external-artifacts'/resource['experiment_id']/'runtime-fingerprint').read_text().strip()
            fingerprint_paths=[shape['prior']+'/code/'+part for part in ('workflow/run.py','workflow/task_configs.py','repo/eval/engine.py','repo/eval/backend.py')]
            verify_runtime='import hashlib,sys;sys.path.insert(0,'+repr(source)+');from inference_worker import local;paths='+repr(fingerprint_paths)+';assert hashlib.sha256(b"".join(local(p).read_bytes() for p in paths)).hexdigest()=='+repr(expected_runtime)
            self.ssh(resource,index,'python3 -c '+shlex.quote(verify_runtime))
        prefetch=[str(common.PYTHON),source+'/prefetch_model.py','--repo',f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{resource["step"]}',
                  '--revision',common.REVISIONS[resource['step']],'--step',str(resource['step']),'--root',model_root]
        prefetch_code=('import sys,runpy;sys.path.insert(0,'+repr(source)+');'
            'from shared_inference_worker import runtime_preparation_guard,require_device_idle,local\n'
            'from inference_runtime import mount_guard\n'
            'with runtime_preparation_guard():\n'
            ' require_device_idle('+repr(shape['family'])+','+repr(shape['chips'])+')\n'
            ' mount_guard(local('+repr(model_root)+'))\n'
            ' sys.argv='+repr(prefetch[1:])+'\n'
            ' runpy.run_path(sys.argv[0],run_name="__main__")')
        self.ssh(resource,index,'env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 '
            +shlex.join([str(common.PYTHON),'-c',prefetch_code]),timeout=900)
        live_assignment(self.db,run)
        if not self.probe(resource,index)['idle']:raise RuntimeError('Worker became occupied during preparation')
        directory=self.run_dir(run)/str(index);directory.mkdir(parents=True,exist_ok=True,mode=0o700)
        remote_dir=REMOTE+'/'+run['run_id']+'/'+str(index)
        self.ssh(resource,index,'mkdir -p '+shlex.quote(remote_dir)+'; chmod 700 '+shlex.quote(remote_dir))
        manifest=self.db.root/'external-artifacts'/resource['experiment_id']
        generation=(manifest/'generation').read_text().strip();manifest=manifest/generation/'manifest.json'
        self.scp(resource,index,manifest,remote_dir+'/canonical-manifest.json')
        finalize_dir=None
        if resource.get('mode')=='finalizer':
            if index!=0 or resource['resource_id']!=INITIAL[resource['step']]:
                raise RuntimeError('Finalizer is restricted to one canonical worker')
            from shared_inference_finalize import prepare
            prepared=prepare(self.ledger,resource['experiment_id'],self.db.root/'shared-inference-final'/resource['experiment_id'])
            if prepared['state']!='AWAITING_METRIC_FINALIZATION':
                raise RuntimeError('Finalizer requires all retained chunks')
            self.scp(resource,index,Path(prepared['bundle']),remote_dir+'/assembly.tar.gz',timeout=900)
            finalize_dir=remote_dir+'/assembly'
            extract="""
import hashlib,json,sys,tarfile
from pathlib import Path
sys.path.insert(0,SOURCE)
from shared_inference_worker import local,finalizer_provenance
archive=local(ARCHIVE);destination=local(DESTINATION)
assert not destination.exists(),'Never overwrite a finalizer assembly'
checksum=hashlib.sha256()
with archive.open('rb') as stream:
 for block in iter(lambda:stream.read(1024*1024),b''):checksum.update(block)
assert checksum.hexdigest()==CHECKSUM,'Finalizer bundle checksum mismatch'
with tarfile.open(archive,'r:gz') as tar:
 members=tar.getmembers()
 assert len(members)<=1000 and all(m.isfile() and not m.issym() and not m.islnk() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members)
 assert len({m.name for m in members})==len(members)
 destination.mkdir(mode=0o700)
 for member in members:
  path=local(destination/member.name)
  assert destination in path.parents
  path.parent.mkdir(parents=True,exist_ok=True)
  stream=tar.extractfile(member)
  with path.open('xb') as output:
   import shutil
   shutil.copyfileobj(stream,output)
manifest=json.loads((destination/'manifest.json').read_text())
finalizer_provenance(destination,EXPERIMENT,manifest)
print('FINALIZER_ASSEMBLY_VERIFIED')
"""
            values=dict(SOURCE=source,ARCHIVE=remote_dir+'/assembly.tar.gz',DESTINATION=finalize_dir,
                        CHECKSUM=prepared['bundle_sha256'],EXPERIMENT=resource['experiment_id'])
            self.ssh(resource,index,'python3 -c '+shlex.quote('\n'.join(k+'='+repr(v) for k,v in values.items())+'\n'+extract),timeout=900)
        live_assignment(self.db,run)
        if self.cloud(resource)['state']!='READY' or not self.probe(resource,index)['idle']:
            raise RuntimeError('Fresh READY and idle proof required immediately before bootstrap')
        deadline=time.time()+300
        command='exec env JOBMAN_SHARED_RUN_ID='+run['run_id']+' '+shlex.join([str(common.PYTHON),'-u',source+'/shared_inference_worker.py','wait',
            '--config',remote_dir+'/config.json','--run-id',run['run_id'],'--zone',resource['zone'],'--device-family',shape['family'],
            '--chips',str(shape['chips']),'--device-count',str(shape['chips']),'--lock',REMOTE+'/device.lock','--deadline',str(deadline)])
        tunnel=['gcloud','compute','tpus','tpu-vm','ssh',resource['tpu_name'],'--project=vision-mix','--zone='+resource['zone'],'--worker='+str(index),
                '--ssh-flag=-R127.0.0.1:8791:127.0.0.1:8791','--ssh-flag=-oExitOnForwardFailure=yes','--ssh-flag=-oServerAliveInterval=30',
                '--ssh-flag=-oServerAliveCountMax=3','--command='+command]
        with (directory/'worker.log').open('ab') as log:
            child=subprocess.Popen(tunnel,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        handshake=None
        while time.time()<deadline:
            tail=common.tail(directory/'worker.log')
            lines=[line for line in tail.splitlines() if line.startswith('BOOTSTRAP_READY ')]
            if lines:handshake=json.loads(lines[-1].split(' ',1)[1]);break
            if child.poll() is not None:raise RuntimeError('Worker tunnel exited before bootstrap: '+tail[-1200:])
            time.sleep(1)
        if not handshake:raise RuntimeError('Worker bootstrap handshake timed out')
        proof=self.probe(resource,index,run['run_id'])
        if proof['boot_id']!=handshake['boot_id'] or not any(p['pid']==handshake['pid'] and p['start_ticks']==handshake['start_ticks'] for p in proof['processes']):
            raise RuntimeError('Bootstrap process identity mismatch')
        identity=dict(resource_id=resource['resource_id'],tpu_name=resource['tpu_name'],zone=resource['zone'],worker_index=index,
                      boot_id=handshake['boot_id'],pid=handshake['pid'],pid_start_ticks=handshake['start_ticks'],external_run_id=run['run_id'],
                      engine_sha256=observed['files']['engine'],backend_sha256=observed['files']['backend'],
                      shared_worker_sha256=expected_source['shared_inference_worker.py'],
                      runtime_identity_adapter='pinned-v4-explicit-null-tool-parser-identity-v1' if observed['files']['engine']=='6fddc3f9fe6470165a12719936d317320375ef95d8917ce5fda390f814f0a6c5' else None)
        live_assignment(self.db,run)
        registration=self.ledger.register_worker(resource['experiment_id'],identity)
        config=dict(broker_url='http://127.0.0.1:8791',bearer_token=registration['bearer_token'],worker_id=registration['worker_id'],
                    experiment_id=resource['experiment_id'],external_run_id=run['run_id'],zone=resource['zone'],chips=shape['chips'],
                    producer_identity=identity,work_dir=remote_dir+'/work',manifest_path=remote_dir+'/canonical-manifest.json',
                    runner_path=source+'/run_checkpoint.py',runner_sha256=hashlib.sha256((HERE/'olmo/run_checkpoint.py').read_bytes()).hexdigest(),
                    backend_sha256=observed['files']['backend'],repo_root=shape['prior']+'/code/repo',olmes_dir=shape['prior']+'/code/olmes',
                    workflow_dir=shape['prior']+'/code/workflow',model_root=model_root,step=resource['step'],model_revision=common.REVISIONS[resource['step']],
                    expected_process_count=shape['workers'],expected_device_count=shape['workers']*shape['chips'],
                    extra_sys_path=([shape['prior']+'/runtime',shape['prior']+'/venv/lib/python3.12/site-packages']
                        if resource['zone'] in {'us-east5-b','asia-northeast1-b','europe-west4-a'} else [shape['prior']+'/runtime']),
                    jax_cache_dir=model_root+'/jax-cache')
        if finalize_dir is not None:config['finalize_dir']=finalize_dir
        atomic(directory/'config.json',config)
        atomic(directory/'identity.json',dict(identity=identity,worker_id=registration['worker_id'],remote_dir=remote_dir))
        self.scp(resource,index,directory/'config.json',remote_dir+'/config.json.partial')
        live_assignment(self.db,run)
        self.ssh(resource,index,'chmod 600 '+shlex.quote(remote_dir+'/config.json.partial')+'; mv -n '+shlex.quote(remote_dir+'/config.json.partial')+' '+shlex.quote(remote_dir+'/config.json'))
        print(json.dumps(dict(resource_id=run['resource_id'],worker_index=index,worker_id=registration['worker_id'],state='BOOTSTRAPPED')),flush=True)
        return child

    def observe_run(self, resource, run):
        """Never release chunk ownership on elapsed heartbeat/SSH failure."""
        store=ExternalRuns(self.db)
        workers=[w for w in self.ledger.worker_rows(run['experiment_id'])
                 if w['identity']['external_run_id']==run['run_id']]
        preparing=self.stage_alive(run)
        if preparing and not workers:
            seen=time.time()
            detail=dict(run_kind='shared-shard-worker',run_id=run['run_id'],canonical_progress=False,
                phase='shared-worker-preparing',assigned_work_active=None,observation_time=seen,
                observation_scope='exact-local-stage-only',cloud_observation='not-probed',
                remote_observation='not-probed',workers=[],processes=[],errors=[])
            store.observe(run['claim_token'],'UNKNOWN',detail=json.dumps(detail,sort_keys=True),now=seen)
            return dict(resource_id=resource['resource_id'],tpu_name=resource['tpu_name'],
                observed_at=seen,state='UNKNOWN',reason=detail['phase'])
        cloud=self.cloud(resource)
        proofs={}
        errors=[]
        if cloud['state']=='READY':
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures={i:pool.submit(self.probe,resource,i,run['run_id'],expected_identities=[
                    w['identity'] for w in workers if w['state']!='FENCED' and w['identity']['worker_index']==i])
                    for i in range(topology(resource)['workers'])}
                for index,future in futures.items():
                    try:proofs[index]=future.result()
                    except Exception as exc:errors.append(str(exc)[-700:])
        elif cloud['state']!='NOT_FOUND':
            errors.append('Cloud state is not affirmative process absence: '+cloud['state'])
        active=False
        present=False
        observations=[]
        for worker in workers:
            if worker['state']=='FENCED':continue
            identity=worker['identity'];proof=proofs.get(identity['worker_index'])
            exact_state=next((p['state'] for p in proof.get('expected_processes',[]) if p['identity']==identity),'UNKNOWN') if proof else 'UNKNOWN'
            exact=exact_state=='PRESENT'
            if exact:
                present=True
                active=active or (proof.get('assigned_work_active') is True and identity['pid'] in (proof.get('device_pids') or []))
            # Matching boot + process-table absence, or a changed boot, proves
            # this exact actor gone; unrelated device owners are never killed.
            absent=cloud['state']=='NOT_FOUND' or exact_state=='ABSENT'
            if exact_state=='UNKNOWN' and cloud['state']!='NOT_FOUND':
                errors.append('Exact registered worker process absence is unverified')
            evidence_path=self.run_dir(run)/('absence-'+worker['worker_id']+'.json')
            previous=json.loads(evidence_path.read_text()) if evidence_path.is_file() else {}
            now=proof['observed_at'] if proof else time.time()
            if absent and not preparing:
                first=previous.get('first',now)
                atomic(evidence_path,dict(first=first,last=now,identity=identity))
                if now-first>=30 and previous.get('identity')==identity:
                    self.ledger.fence_worker(worker['worker_id'],dict(proven_absence=True,identity=identity,
                        reason='Two fresh exact-process absence observations at least 30 seconds apart',first_observed_at=first,observed_at=now))
            else:
                atomic(evidence_path,dict(last=now,identity=identity))
            if proof:observations.append(proof['observed_at'])
        # Bootstrap processes have no ledger identity until their handshake.
        any_process=any(p['processes'] for p in proofs.values())
        all_idle=(len(proofs)==topology(resource)['workers'] and all(p['idle'] for p in proofs.values()))
        if active or present or any_process:
            state='RUNNING'
        elif preparing or errors:
            state='UNKNOWN'
        elif cloud['state']=='NOT_FOUND' or all_idle:
            state='ABSENT'
        else:state='UNKNOWN'
        latest=self.ledger.worker_rows(run['experiment_id'])
        completed=sum(w['completed'] for w in latest if w['identity']['external_run_id']==run['run_id'])
        seen=min(observations) if observations else min((p['observed_at'] for p in proofs.values()),default=time.time())
        detail=dict(run_kind='shared-shard-worker',run_id=run['run_id'],canonical_progress=False,
            phase='inference-running' if active else 'shared-worker-preparing' if preparing else 'shared-worker-observation',
            assigned_work_active=active if not errors else None,observation_time=seen,
            progress_observed_at=seen,progress=dict(completed=completed,total=3840),retained_count=completed,
            workers=[dict(worker_index=i,**p) for i,p in proofs.items()],errors=errors)
        detail['processes']=[dict(worker_index=i,**p) for i,proof in proofs.items() for p in proof['processes']]
        store.observe(run['claim_token'],state,detail=json.dumps(detail,sort_keys=True),now=seen)
        return dict(resource_id=resource['resource_id'],tpu_name=resource['tpu_name'],observed_at=seen,state=state,reason=detail['phase'])


def finalize_tick(database, *, launch=False, adapter=None):
    """Automate replay on one proven-idle canonical TPU; metrics gate success."""
    import base64
    from shared_inference_finalize import prepare, validate
    adapter=adapter or Adapter(database)
    store=ExternalRuns(database)
    diagnostics=[]
    assigned=assignments(database)
    lifecycles=database.experiment_states()
    for step,experiment_id in SPECS.items():
        if experiment_id in lifecycles and lifecycles[experiment_id]['lifecycle']=='COMPLETED':continue
        status=adapter.ledger.status(experiment_id)
        if status['completed']!=3840:continue
        destination=database.root/'shared-inference-final'/experiment_id
        active_run=None
        try:
            prepared=prepare(adapter.ledger,experiment_id,destination)
            runs=[]
            for run in store.rows(experiment_id):
                path=adapter.run_dir(run)/'run.json'
                if path.is_file() and json.loads(path.read_text())['resource'].get('mode')=='finalizer':
                    runs.append(run)
            active=[run for run in runs if run['state'] in ACTIVE]
            succeeded=[run for run in runs if run['state']=='SUCCEEDED']
            if succeeded:
                validate(destination,adapter.run_dir(succeeded[-1])/'final',experiment_id,step)
                database.set_experiment_lifecycle(experiment_id,'COMPLETED',
                    note='All 480 unique inference chunks retained and shared-schedule metric finalization verified')
                continue
            if active:
                run=active[-1]
                active_run=run
                resource=json.loads((adapter.run_dir(run)/'run.json').read_text())['resource']
                if adapter.cloud(resource)['state']!='READY':
                    adapter.observe_run(resource,run)
                    continue
                identities=[w['identity'] for w in adapter.ledger.worker_rows(experiment_id)
                    if w['identity']['external_run_id']==run['run_id'] and w['identity']['worker_index']==0]
                proof=adapter.probe(resource,0,run['run_id'],expected_identities=identities)
                # Original backend creates metrics before protocol-manifest.
                # Wait for an affirmative actor exit and idle TPU before taking
                # immutable artifacts; unknown/process presence never means done.
                if (not identities or not proof['idle'] or len(proof.get('expected_processes',[]))!=len(identities)
                        or any(p['state']!='ABSENT' for p in proof.get('expected_processes',[]))):
                    adapter.observe_run(resource,run)
                    continue
                remote_dir=REMOTE+'/'+run['run_id']+'/0/work/outputs'
                collect="""
import base64,json,subprocess
from pathlib import Path
root=Path(ROOT).resolve()
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
names=('protocol-manifest.json','metrics.json','metrics-all.jsonl')
result={}
for name in names:
 path=(root/name).resolve()
 assert root in path.parents
 assert subprocess.check_output(['findmnt','-T',str(path),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
 if not path.is_file():
  print('FINALIZER_FILES='+json.dumps({'ready':False}));raise SystemExit(0)
 assert path.stat().st_size<=16*1024*1024
 result[name]=base64.b64encode(path.read_bytes()).decode()
print('FINALIZER_FILES='+json.dumps({'ready':True,'files':result}))
"""
                output=adapter.ssh(resource,0,'python3 -c '+shlex.quote('ROOT='+repr(remote_dir)+'\n'+collect))
                retained=json.loads(next(line.split('=',1)[1] for line in output.splitlines() if line.startswith('FINALIZER_FILES=')))
                if not retained['ready']:
                    adapter.observe_run(resource,run)
                    continue
                final=adapter.run_dir(run)/'final'
                for name in ('protocol-manifest.json','metrics.json','metrics-all.jsonl'):
                    common.immutable(final/name,base64.b64decode(retained['files'][name],validate=True))
                verified=validate(destination,final,experiment_id,step)
                atomic(final/'validated-completion.json',verified)
                for worker in adapter.ledger.worker_rows(experiment_id):
                    if worker['identity'] in identities and worker['state']!='FENCED':
                        if worker.get('current_claim') is not None:
                            raise RuntimeError('Finalizer unexpectedly holds generation work')
                        adapter.ledger.fence_worker(worker['worker_id'],dict(proven_absence=True,
                            identity=worker['identity'],reason='Verified generation-free finalizer exited; all 480 chunks and metrics durably validated',
                            observed_at=proof['observed_at']))
                manifest_path=final/'protocol-manifest.json'
                store.observe(run['claim_token'],'SUCCEEDED',detail=json.dumps(dict(verified,
                    run_kind='shared-shard-finalizer',phase='completed',assigned_work_active=False,
                    observation_time=proof['observed_at'],progress=dict(completed=3840,total=3840))),
                    output_uri=str(manifest_path),output_checksum=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),now=proof['observed_at'])
                database.set_experiment_lifecycle(experiment_id,'COMPLETED',
                    note='All 480 unique inference chunks retained and shared-schedule metric finalization verified')
                diagnostics.append(dict(experiment_id=experiment_id,state='SUCCEEDED',observed_at=proof['observed_at'],reason='Metric artifacts and original producer provenance verified'))
                continue
            if not launch:continue
            resource=assigned.get(INITIAL[step])
            if not resource:continue
            if any(run['state'] in ACTIVE and run['resource_id']==resource['resource_id'] for run in store.rows()):continue
            if adapter.cloud(resource)['state']!='READY':continue
            if not adapter.probe(resource,0)['idle']:continue
            current=assignments(database).get(resource['resource_id'])
            fields=('resource_id','tpu_name','zone','accelerator','experiment_id','step')
            if current is None or any(current.get(k)!=resource.get(k) for k in fields):
                raise RuntimeError('Finalizer assignment changed during idle checks')
            database.register_experiment_shards(experiment_id,['seed-0-shared-finalizer'])
            run=store.claim(experiment_id,'seed-0-shared-finalizer',resource['resource_id'],expected_tpu_name=resource['tpu_name'])
            adapter.launch(dict(resource,mode='finalizer'),run)
            diagnostics.append(dict(experiment_id=experiment_id,resource_id=resource['resource_id'],state='FINALIZER_LAUNCH_REQUESTED',observed_at=time.time(),reason='One idle canonical TPU reserved for generation-free metric replay'))
        except Exception as exc:
            if active_run is not None:
                try:store.observe(active_run['claim_token'],'UNKNOWN',detail=json.dumps(dict(run_kind='shared-shard-finalizer',error=str(exc)[-1200:])))
                except ValueError:pass
            diagnostics.append(dict(experiment_id=experiment_id,state='BLOCKED_FINALIZATION',observed_at=time.time(),reason=str(exc)[-1200:]))
    return diagnostics


def tick(database, *, launch=False, adapter=None):
    if not enabled(database):return []
    adapter=adapter or Adapter(database)
    store=ExternalRuns(database)
    assigned=assignments(database)
    diagnostics=[]
    # Read only our persisted run manifests, never assume canonical means ours.
    for run in store.rows():
        if run['state'] not in ACTIVE or not (adapter.run_dir(run)/'run.json').is_file():continue
        request=json.loads((adapter.run_dir(run)/'run.json').read_text())
        if request['resource'].get('mode')=='finalizer':continue
        resource=dict(request['resource'],tpu_name=run['tpu_name'],zone=run['zone'])
        try:
            diagnostics.append(adapter.observe_run(resource,run))
        except Exception as exc:
            for worker in adapter.ledger.worker_rows(run['experiment_id']):
                if worker['identity']['external_run_id']==run['run_id']:
                    atomic(adapter.run_dir(run)/('absence-'+worker['worker_id']+'.json'),dict(last=time.time(),identity=worker['identity']))
            state=observe_failure_as_unknown(database,store,run,
                json.dumps(dict(run_kind='shared-shard-worker',error=str(exc)[-1200:])))
            diagnostics.append(dict(resource_id=run['resource_id'],tpu_name=run['tpu_name'],state=state,
                observed_at=time.time(),reason=str(exc)[-1200:]))
    aggregate={}
    lifecycles=database.experiment_states()
    for experiment_id in SPECS.values():
        status=adapter.ledger.status(experiment_id)
        status.pop('chunks');status.pop('workers')
        status.update(observed_at=time.time(),sampling_schedule_version='shared-chunk-seed-v1')
        if status['completed']==3840:
            lifecycle=lifecycles.get(experiment_id)
            status['phase']='completed' if lifecycle is not None and lifecycle['lifecycle']=='COMPLETED' else 'predictions-retained-awaiting-metrics'
        aggregate[experiment_id]=status
    atomic(database.root/'shared-inference-status.json',dict(schema_version=1,observed_at=time.time(),experiments=aggregate))
    diagnostics.extend(finalize_tick(database,launch=launch,adapter=adapter))
    if not launch:return diagnostics
    for resource in assigned.values():
        if adapter.ledger.status(resource['experiment_id'])['pending_chunks']==0:continue
        if any(r['state'] in ACTIVE and r['resource_id']==resource['resource_id'] for r in store.rows()):continue
        try:
            if adapter.cloud(resource)['state']!='READY':continue
            with ThreadPoolExecutor(max_workers=8) as pool:
                idle=list(pool.map(lambda i:adapter.probe(resource,i)['idle'],range(topology(resource)['workers'])))
            if not all(idle):continue
            # Registry/Jobman identity rechecked after potentially slow probes.
            current=assignments(database).get(resource['resource_id'])
            identity_fields=('resource_id','experiment_id','tpu_name','zone','accelerator','job_id','job_status')
            if not current or any(current.get(k)!=resource.get(k) for k in identity_fields):
                raise RuntimeError('Assignment changed during idle checks')
            shard=shard_id(resource['step'],resource['resource_id'])
            database.register_experiment_shards(resource['experiment_id'],[shard])
            run=store.claim(resource['experiment_id'],shard,resource['resource_id'],expected_tpu_name=resource['tpu_name'])
            adapter.launch(resource,run)
            diagnostics.append(dict(resource_id=resource['resource_id'],tpu_name=resource['tpu_name'],state='LAUNCH_REQUESTED',observed_at=time.time(),reason='Shared unfinished-chunk worker bootstrap issued'))
        except Exception as exc:
            diagnostics.append(dict(resource_id=resource['resource_id'],tpu_name=resource['tpu_name'],state='BLOCKED_PREPARATION',observed_at=time.time(),reason=str(exc)[-1200:]))
    return diagnostics


def stage(path):
    db=Database()
    path=common.local(path)
    request=json.loads(path.read_text());resource,run=request['resource'],request['run']
    if not isinstance(resource,dict) or not isinstance(run,dict) or not re.fullmatch(r'[0-9a-f]{32}',run.get('run_id','')):
        raise RuntimeError('Invalid staging request identity')
    directory=common.local(control_root(db)/'runs'/run['run_id'])
    if path!=directory/'run.json':raise RuntimeError('Staging request is outside its exact run directory')
    if any(resource.get(key)!=run.get(key) for key in ('resource_id','tpu_name','zone','experiment_id')):
        raise RuntimeError('Staging resource differs from claimed run')
    topology(resource)
    stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
    atomic(directory/'stage-process.json',dict(pid=os.getpid(),start_ticks=stat[19]))
    print(json.dumps(dict(state='STAGE_AUDIT',phase='validating-shared-ledger',resource_id=resource['resource_id'])),flush=True)
    # The full retained-ledger audit may be slow. Publish exact process
    # ownership first so observers cannot treat its live staging owner as lost.
    adapter=Adapter(db)
    print(json.dumps(dict(state='STAGE_PREPARATION',phase='preparing-workers',resource_id=resource['resource_id'])),flush=True)
    children=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(adapter.prepare_worker,resource,run,index) for index in range(topology(resource)['workers'])]
        for index,future in enumerate(futures):
            try:
                child=future.result()
                children.append(child)
            except Exception as exc:print(json.dumps(dict(worker_index=index,state='BLOCKED',error=str(exc)[-1600:])),flush=True)
    atomic(adapter.run_dir(run)/'preparation-complete.json',dict(observed_at=time.time()))
    for child in children:child.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',type=Path,required=True)
    stage(parser.parse_args().stage)
