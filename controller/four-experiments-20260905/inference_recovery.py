"""External OLMo seed-0 recovery. No TPU lifecycle or GCS operations.

The current seed is one deterministic shard; its existing eight-prediction
chunks are retained locally and resumed without changing sampling identity.
"""
import argparse
import base64
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import time

from jobman.board import build_snapshot, load_registry
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_observations import begin_worker_observation, publish_worker_observations
import inference_worker as worker

HERE = Path(__file__).resolve().parent
SPECS = {step:{'id':f'olmo3-posttraining8k-step{step}-aime2022-2025-seed0-20260905',
               'initial':'olmo3-v6e8-retry4-east5b-20260826:'+('2' if step==20 else '0')}
         for step in (20,40)}


def observation_detail(run, observation, retained_count, *, canonical=True, phase=None):
    """Persist evidence attribution without treating missing counters as zero."""
    manifest_present = observation.get('manifest') is not None
    generated = observation.get('generated_count') if manifest_present else None
    processes = observation.get('processes', [])
    devices = observation.get('device_pids')
    # Worker probes revalidate /proc start ticks after fuser. Do not replace
    # that PID-reuse guard with a controller-side integer intersection.
    active = observation.get('assigned_work_active')
    return dict(run_id=run['run_id'],phase=phase or observation.get('phase','external-observation'),
        progress={'completed':generated,'total':3840},generated_count=generated,
        progress_observed_at=observation.get('observed_at') if manifest_present else None,
        retained_count=retained_count if manifest_present else None,canonical_progress=canonical,
        processes=processes,boot_id=observation.get('boot_id'),device_pids=devices,
        observation_time=observation.get('observed_at'),assigned_work_active=active,
        detail=observation.get('detail'))


class Adapter:
    def __init__(self, database):
        self.db = database
        self.artifacts = worker.local(database.root/'external-artifacts')
        self.artifacts.mkdir(exist_ok=True,mode=0o700)

    def cloud(self, resource):
        cmd = ['gcloud','compute','tpus','tpu-vm','describe',resource['tpu_name'],
               '--project=vision-mix','--zone=us-east5-b','--format=json']
        r = subprocess.run(cmd,capture_output=True,text=True,timeout=40)
        if r.returncode:
            # Never infer deletion from generic "not found", permission errors,
            # unavailable gcloud/SSH, or a transient transport failure.
            node=f'projects/vision-mix/locations/us-east5-b/nodes/{resource["tpu_name"]}'
            if ('(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND:' in r.stderr
                and re.search(re.escape(node)+r'(?:[^a-zA-Z0-9-]|$)',r.stderr)):
                state = 'NOT_FOUND'
            else:
                raise RuntimeError('cloud observation failed: '+r.stderr[-500:])
        else:
            value = json.loads(r.stdout)
            state = value['state']
            if value.get('acceleratorType') != 'v6e-8' or len(value.get('networkEndpoints',[])) != 1:
                raise RuntimeError('unexpected TPU accelerator')
        # The old claim may outlive a slot's TPU name. Probe that frozen
        # identity for loss, but never attribute its state to the new node.
        if self.db.resource(resource['resource_id'])['tpu_name'] == resource['tpu_name']:
            self.db.record_resource_observation(resource['resource_id'],vm_state=state,
                queued_resource_state='UNKNOWN',observed_at=time.time())
        return state

    def call(self, resource, step, action, **fields):
        request = dict(step=step,zone='us-east5-b',action=action,**fields)
        source = (HERE/'inference_worker.py').read_text()
        command = 'python3 -c '+shlex.quote(source)+' '+shlex.quote(json.dumps(request))
        r = subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',resource['tpu_name'],
             '--project=vision-mix','--zone=us-east5-b','--worker=0','--command='+command],
             capture_output=True,text=True,timeout=90)
        if r.returncode:
            raise RuntimeError('worker observation/action failed: '+r.stderr[-500:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def probe(self, resource, step, token=None):
        cloud = self.cloud(resource)
        if cloud == 'NOT_FOUND':
            return {'state':'ABSENT','detail':'Cloud API explicitly reports NOT_FOUND'}
        if cloud != 'READY':
            return {'state':'UNKNOWN','detail':'TPU state '+cloud}
        board_identity = begin_worker_observation(self.db, resource, workers_expected=1, indexes=[0])
        result = self.call(resource,step,'probe',token=token)
        publish_worker_observations(self.db, resource['resource_id'], board_identity,
            workers_expected=1, workers=[dict(result, index=0)])
        return result

    def root(self, step):
        root = self.artifacts/SPECS[step]['id']
        root.mkdir(exist_ok=True,mode=0o700)
        return root

    def retain(self, resource, step, observation, token):
        root = self.root(step)
        fingerprint = observation.get('runtime_fingerprint')
        if fingerprint:
            worker.immutable(root/'runtime-fingerprint',fingerprint.encode())
        manifest, generation = observation.get('manifest'), observation.get('generation')
        if not manifest:
            return 0
        if worker.checkpoint_manifest(manifest,step) != generation:
            raise RuntimeError('generation digest mismatch')
        # A changed identity is a hard stop, not an invitation to silently
        # regenerate under a new benchmark configuration.
        worker.immutable(root/'generation',generation.encode())
        cache = root/generation
        worker.immutable(cache/'manifest.json',json.dumps(manifest,sort_keys=True).encode())
        missing = [i for i in range(len(manifest['chunks'])) if not (cache/f'predictions-{i:06d}.jsonl').exists()]
        # Bounded incremental fetch; immutable files are never re-uploaded or
        # rediscovered by directory listing. At most 32 chunks per observation.
        if missing:
            if shutil.disk_usage(root).free < 1536*1024**2:
                raise RuntimeError('controller disk headroom below 1.5 GiB; prediction retention paused')
            fetched = self.call(resource,step,'export',generation=generation,numbers=missing[:32])
            for number,value in fetched.items():
                i = int(number)
                if i not in missing[:32]:
                    raise RuntimeError('unrequested chunk returned')
                data = base64.b64decode(value,validate=True)
                worker.validate_chunk(data,manifest,i)
                worker.immutable(cache/f'predictions-{i:06d}.jsonl',data)
                worker.immutable(cache/f'predictions-{i:06d}.provenance.json',json.dumps({
                    'run_id':token,'tpu_name':resource['tpu_name'],'region':'us-east5',
                    'sha256':hashlib.sha256(data).hexdigest(),'retained_at':time.time()},sort_keys=True).encode())
        count = sum(len(indices) for i,indices in enumerate(manifest['chunks'])
                    if (cache/f'predictions-{i:06d}.jsonl').exists())
        return count

    def finish(self, resource, step):
        root = self.root(step)
        files = self.call(resource,step,'final')
        expected = {'protocol-manifest.json','metrics.json','metrics-all.jsonl'}
        if set(files) != expected:
            raise RuntimeError('incomplete final artifacts')
        for name,value in files.items():
            worker.immutable(root/'final'/name,base64.b64decode(value,validate=True))
        path = root/'final/protocol-manifest.json'
        return str(path),hashlib.sha256(path.read_bytes()).hexdigest()

    def compatible(self, step, observation):
        expected = self.root(step)/'runtime-fingerprint'
        if not observation.get('idle') or observation['state']!='ABSENT' or not expected.is_file():
            return False
        if observation.get('prepared'):
            return observation.get('runtime_fingerprint')==expected.read_text()
        receipt=self.db.root/'external-runtime/capsule.json'
        return receipt.is_file() and json.loads(receipt.read_text()).get('runtime_fingerprint')==expected.read_text()

    def launch(self, resource, step, run):
        root = self.root(step)
        token = run['claim_token']
        attempt = worker.ROOT/'external-attempts'/token
        launch = (HERE/'olmo/launch-v2.sh').read_text()
        # The worker wrapper already owns BOTH locks for the entire lifetime,
        # including cache restore. Do not try to reacquire the same flock in
        # another open file description inside the child shell.
        old_lock = 'exec 9>"$work/launch.lock"\nflock -n 9 || { echo \'Evaluator already owns the launch lock; retry later\' >&2; exit 75; }'
        if old_lock not in launch:
            raise RuntimeError('launcher locking contract changed')
        launch = launch.replace(old_lock,'# launch.lock held by external recovery wrapper')
        # Preserve EVAL_WORK and model paths, hence exact cache identity;
        # change only executable source paths to this immutable attempt.
        launch = launch.replace('"$root/prefetch_model.py"',shlex.quote(str(attempt/'prefetch_model.py')))
        launch = launch.replace('"$root/run_checkpoint.py"',shlex.quote(str(attempt/'run_checkpoint.py')))
        files = {name:(HERE/'olmo'/name).read_bytes() for name in ('run_checkpoint.py','prefetch_model.py')}
        files.update({'launch.sh':launch.encode(),'inference_worker.py':(HERE/'inference_worker.py').read_bytes(),
                      'inference_runtime.py':(HERE/'inference_runtime.py').read_bytes()})
        if (root/'generation').is_file():
            generation = (root/'generation').read_text()
            cache = root/generation
            manifest = json.loads((cache/'manifest.json').read_text())
            files[f'resume/{generation}/manifest.json'] = (cache/'manifest.json').read_bytes()
            for i in range(len(manifest['chunks'])):
                name = f'predictions-{i:06d}.jsonl'
                if (cache/name).is_file():
                    data = (cache/name).read_bytes()
                    worker.validate_chunk(data,manifest,i)
                    files[f'resume/{generation}/{name}'] = data
        archive = root/(token+'.tar')
        with tarfile.open(archive,'x:') as tar:
            for name,data in sorted(files.items()):
                member = tarfile.TarInfo(name); member.size=len(data); member.mode=0o600
                tar.addfile(member,io.BytesIO(data))
        # Receiver already proved local storage and matching region. The
        # controller source is also explicitly checked as local disk.
        worker.local(archive)
        self.call(resource,step,'stage')
        capsule_receipt=self.db.root/'external-runtime/capsule.json'
        receipt=json.loads(capsule_receipt.read_text()) if capsule_receipt.is_file() else None
        state=self.call(resource,step,'probe',runtime_sha256=receipt['sha256'] if receipt else None)
        runtime_sha=None
        if receipt and not state.get('runtime_installed'):
            from inference_runtime import digest
            runtime=worker.local(self.db.root/'external-runtime/capsule.tar.gz')
            if receipt['region']!='us-east5' or digest(runtime)!=receipt['sha256']:
                raise RuntimeError('runtime capsule locality/integrity mismatch')
            runtime_sha=receipt['sha256']
            subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',str(runtime),
                resource['tpu_name']+':'+str(worker.ROOT/('incoming-runtime-'+token+'.tar.gz')),
                '--project=vision-mix','--zone=us-east5-b','--worker=0'],check=True,
                capture_output=True,text=True,timeout=180)
        subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',str(archive),
            resource['tpu_name']+':'+str(worker.ROOT/('incoming-'+token+'.tar')),
            '--project=vision-mix','--zone=us-east5-b','--worker=0'],check=True,
            capture_output=True,text=True,timeout=180)
        return self.call(resource,step,'launch',token=token,
            sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),deadline=run['created_at']+300,
            runtime_sha256=runtime_sha,runtime_fingerprint=(root/'runtime-fingerprint').read_text())


def tick(database, adapter, *, adopt_only=False):
    from shared_inference_controller import enabled, transitioning
    if enabled(database) or transitioning(database):return
    store = ExternalRuns(database)
    snapshot = build_snapshot(database,load_registry(database.root/'control-board.yaml'))
    experiments = {row['experiment_id']:row for row in snapshot['experiments']}
    from sft_assignment_policy import effective_assignments
    routing = effective_assignments(database)
    for step,spec in SPECS.items():
        experiment = experiments.get(spec['id'])
        if not experiment or experiment['lifecycle'] != 'ACTIVE':
            continue
        assigned = {r['resource_id']:r for r in experiment['assigned_resources']
                    if r['region']=='us-east5' and r['accelerator']=='v6e-8'
                    and routing.get(r['resource_id'], spec['id']) == spec['id']}
        # Do not compete with unpreserved/idle capacity supervisors. A live
        # capacity hold is required for automatic replacement placement.
        eligible = {rid:r for rid,r in assigned.items() if r.get('job_status')=='RUNNING'
                    and any(j['job_id']==r.get('job_id') and j['role']=='CAPACITY_REQUEST'
                            for j in experiment['jobs'])}
        database.register_experiment_shards(spec['id'],['seed-0'])
        # This controller owns only the canonical evaluator. Opportunistic
        # replicas have separate observers and must not redirect its probes,
        # recovery decisions, or experiment-completion accounting.
        runs = [run for run in store.rows(spec['id']) if run['shard_id'] == 'seed-0']
        active = next((r for r in reversed(runs) if r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}),None)
        if active:
            resource = assigned.get(active['resource_id'])
            if not resource:
                store.observe(active['claim_token'],'UNKNOWN',detail='resource assignment removed; no automatic move')
                continue
            # Absence of a replacement is not absence of the previous owner.
            resource = {**resource, 'tpu_name': active['tpu_name']}
            try:
                obs = adapter.probe(resource,step,active['claim_token'])
                state = obs['state']
                count = adapter.retain(resource,step,obs,active['claim_token']) if obs.get('manifest') else None
                detail = observation_detail(active,obs,count)
                if state == 'SUCCEEDED' and count == 3840:
                    uri,checksum = adapter.finish(resource,step)
                    store.observe(active['claim_token'],'SUCCEEDED',detail=json.dumps(detail,sort_keys=True),output_uri=uri,output_checksum=checksum)
                    database.record_workload_heartbeat(spec['id'],job_id=None,phase='completed',completed_units=3840,total_units=3840)
                    database.set_experiment_lifecycle(spec['id'],'COMPLETED',note='External inference finished; full prediction cache and final metrics retained on controller local disk.')
                else:
                    effective = 'RUNNING' if state=='SUCCEEDED' else state
                    store.observe(active['claim_token'],effective,detail=json.dumps(detail,sort_keys=True))
                    if state in {'RUNNING','SUCCEEDED'}:
                        database.record_workload_heartbeat(spec['id'],job_id=None,
                            phase='retaining-final-artifacts' if state=='SUCCEEDED' else obs.get('phase','external-launcher-active'),
                            completed_units=detail['progress']['completed'],total_units=3840,
                            observed_at=obs.get('observed_at'),
                            detail=f'External run {active["run_id"]} on {resource["tpu_name"]}; {count} predictions retained on controller local disk.')
                print(json.dumps({'step':step,'run_id':active['run_id'],'state':state,'retained_predictions':count}),flush=True)
            except Exception as exc:
                current=next(r for r in store.rows(spec['id'])
                             if r['shard_id']=='seed-0' and r['claim_token']==active['claim_token'])
                if current['state'] not in {'LOST','SUCCEEDED'}:
                    store.observe(active['claim_token'],'UNKNOWN',detail=str(exc)[:1500])
                print(json.dumps({'step':step,'state':'UNKNOWN','error':str(exc)}),flush=True)
            continue
        if runs and runs[-1]['state']=='SUCCEEDED':
            # Recover a controller crash between committed shard completion
            # and updating the experiment lifecycle, without launching again.
            database.set_experiment_lifecycle(spec['id'],'COMPLETED',note='External inference completed with controller-retained prediction cache and final metrics.')
            continue
        candidates = sorted(eligible,key=lambda rid:rid!=spec['initial'])
        # Initial adoption never launches or changes the observed worker.
        if not runs and spec['initial'] in assigned and spec['initial'] not in candidates:
            candidates.insert(0,spec['initial'])
        for rid in candidates:
            resource = assigned[rid]
            try:
                obs = adapter.probe(resource,step)
                if not runs and rid==spec['initial'] and obs['state'] in {'RUNNING','SUCCEEDED'}:
                    run = store.claim(spec['id'],'seed-0',rid,expected_tpu_name=resource['tpu_name'])
                    count = adapter.retain(resource,step,obs,run['claim_token'])
                    store.observe(run['claim_token'],'RUNNING',detail='Adopted existing external evaluator without restart')
                    database.record_workload_heartbeat(spec['id'],job_id=None,phase='evaluation-process-running',
                        completed_units=obs.get('generated_count'),total_units=3840,
                        detail=f'Adopted external run on {resource["tpu_name"]}; {count} predictions retained on controller local disk.')
                    print(json.dumps({'step':step,'adopted':rid,'retained_predictions':count}),flush=True)
                    break
                if not adopt_only and adapter.compatible(step,obs):
                    # Commit ownership BEFORE a launch can escape the controller.
                    run = store.claim(spec['id'],'seed-0',rid,expected_tpu_name=resource['tpu_name'])
                    try:
                        adapter.launch(resource,step,run)
                    except Exception as exc:
                        store.observe(run['claim_token'],'UNKNOWN',detail='Launch outcome requires observation: '+str(exc))
                    print(json.dumps({'step':step,'launch_requested':rid,'run_id':run['run_id']}),flush=True)
                    break
            except Exception as exc:
                print(json.dumps({'step':step,'candidate':rid,'error':str(exc)}),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adopt-only',action='store_true',help='Observe/adopt/retain; never launch inference')
    args = parser.parse_args()
    database = Database()
    lock = worker.local(database.root/'external-inference-controller.lock')
    with lock.open('a') as held:
        try: fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return
        tick(database,Adapter(database),adopt_only=args.adopt_only)


if __name__ == '__main__':
    main()
