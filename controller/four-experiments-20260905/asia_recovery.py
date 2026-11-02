"""On-grant Asia v6e-32 replica dispatch, with one fenced 8-worker owner per step.

The caller holds the fleet controller lock. Unknown cloud/SSH observations
never free a claim. Spare assigned nodes resume only a positively lost claim.
Canonical east5 and v4-replica predictions are never read or merged here.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import uuid

from jobman.board import build_snapshot, load_registry
from jobman.external import ExternalRuns
import asia_worker as worker
import inference_worker as common
from v4_recovery import progress_change_evidence

HERE = Path(__file__).resolve().parent
ZONE = worker.ZONE
SHARD = 'seed-0-asia-v6e32-replica'
ACTIVE = {'LAUNCHING', 'RUNNING', 'UNKNOWN'}
SPECS = {step: f'olmo3-posttraining8k-step{step}-aime2022-2025-seed0-20260905' for step in (20, 40)}
ADAPTER = 'olmo-asia-v6e32-replica'


def snapshot(db):
    return build_snapshot(db, load_registry(db.root / 'control-board.yaml'))


def assignment(db, experiment_id, resource):
    """The linked generic hold can belong to another experiment's old record."""
    state = snapshot(db)
    holds = {job['job_id'] for experiment in state['experiments']
             for job in experiment['jobs'] if job['role'] == 'CAPACITY_REQUEST'}
    for experiment in state['experiments']:
        if experiment['experiment_id'] != experiment_id or experiment['lifecycle'] != 'ACTIVE':
            continue
        return any(row['resource_id'] == resource['resource_id']
                   and row['tpu_name'] == resource['tpu_name']
                   and row['region'] == 'asia-northeast1' and row['accelerator'] == 'v6e-32'
                   and row.get('job_status') == 'RUNNING' and row.get('job_id') in holds
                   for row in experiment['assigned_resources'])
    return False


def remote_source():
    """Observe unprepared nodes without installing software or using GCS."""
    common_source = (HERE / 'inference_worker.py').read_text().split("if __name__ == '__main__':", 1)[0]
    worker_source = (HERE / 'asia_worker.py').read_text().split("if __name__ == '__main__':", 1)[0]
    return ('import types,sys,json,base64\n'
            'common=types.ModuleType("inference_worker");sys.modules[common.__name__]=common\n'
            'exec(' + repr(common_source) + ',common.__dict__)\n'
            'worker=types.ModuleType("asia_worker");worker.__file__="/noninstalled/asia_worker.py"\n'
            'exec(' + repr(worker_source) + ',worker.__dict__)\n'
            'request=json.loads(sys.argv[1])\n'
            'if request["action"]=="probe": result=worker.probe(request["step"],request["token"],request["worker"])\n'
            'elif request["action"]=="export": result=worker.export(request["step"],request["generation"],request["numbers"])\n'
            'elif request["action"]=="final":\n'
            ' worker.guard();root=worker.root(request["step"])/"outputs-corrected/seed-0/finalize"\n'
            ' result={}\n'
            ' for name in ("protocol-manifest.json","metrics.json","metrics-all.jsonl"):\n'
            '  path=common.local(root/name);assert path.stat().st_size<=4*1024**2\n'
            '  result[name]=base64.b64encode(path.read_bytes()).decode()\n'
            'else: raise ValueError("unknown action")\n'
            'print(json.dumps(result,separators=(",",":")))\n')


def aggregate(workers, *, claimed):
    if len(workers) != 8 or {r['worker'] for r in workers} != set(range(8)):
        raise RuntimeError('all eight distinct workers must be freshly observed')
    now = time.time()
    if any(not 0 <= now - r['observed_at'] <= 120 for r in workers):
        raise RuntimeError('worker observation stale or from the future')
    active = any(r['processes'] for r in workers)
    own_device = any(r['assigned_work_active'] is True for r in workers)
    # A foreign owner or unexplained lock cannot be called idle or absent.
    idle = all(r['idle'] for r in workers)
    final = next((r['final'] for r in workers if r['worker'] == 0), None)
    state = 'RUNNING' if active else 'ABSENT' if idle else 'UNKNOWN'
    if not claimed and final:
        state = 'UNKNOWN'  # Never adopt an unclaimed previous owner's outputs.
    return dict(state=state, idle=idle, workers=workers, final=final,
                assigned_work_active=own_device if active else False,
                observed_at=min(r['observed_at'] for r in workers),
                boot_id=':'.join(r['boot_id'] for r in sorted(workers, key=lambda r: r['worker'])))


class Adapter:
    def __init__(self, db):
        self.db = db
        self.artifacts = common.local(db.root / 'asia-external-artifacts')
        self.artifacts.mkdir(parents=True, exist_ok=True)

    def ssh(self, resource, index, command, timeout=120):
        result = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', resource['tpu_name'],
            '--project=vision-mix', '--zone=' + ZONE, '--worker=' + str(index), '--command=' + command],
            capture_output=True, text=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f'worker {index}: ' + result.stderr[-1200:])
        return result

    def call(self, resource, step, index, action, **extra):
        request = dict(step=step, worker=index, token=resource.get('claim_token', '0' * 32), action=action, **extra)
        result = self.ssh(resource, index, 'python3 -c ' + shlex.quote(remote_source()) + ' ' + shlex.quote(json.dumps(request)))
        return json.loads(result.stdout.strip().splitlines()[-1])

    def probe(self, resource, step):
        if resource.get('zone', ZONE) != ZONE:
            raise RuntimeError('claim zone mismatch')
        result = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', resource['tpu_name'],
            '--project=vision-mix', '--zone=' + ZONE, '--format=json'], capture_output=True, text=True, timeout=40)
        node = f'projects/vision-mix/locations/{ZONE}/nodes/{resource["tpu_name"]}'
        if result.returncode:
            if ('(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND:' in result.stderr
                    and re.search(re.escape(node) + r'(?:[^a-zA-Z0-9-]|$)', result.stderr)):
                return dict(state='ABSENT', idle=False, workers=[], observed_at=time.time(),
                            detail='Cloud API reports exact node NOT_FOUND')
            raise RuntimeError('fresh cloud API failed: ' + result.stderr[-600:])
        info = json.loads(result.stdout)
        assert info['name'].endswith('/locations/' + ZONE + '/nodes/' + resource['tpu_name'])
        assert info['acceleratorType'] == 'v6e-32' and len(info['networkEndpoints']) == 8
        current = self.db.resource(resource['resource_id'])
        if current and current['tpu_name'] == resource['tpu_name']:
            self.db.record_resource_observation(resource['resource_id'], vm_state=info['state'],
                queued_resource_state='UNKNOWN', observed_at=time.time())
        if info['state'] != 'READY':
            return dict(state='UNKNOWN', idle=False, workers=[], detail='TPU state ' + info['state'])
        with ThreadPoolExecutor(max_workers=8) as pool:
            workers = list(pool.map(lambda index: self.call(resource, step, index, 'probe'), range(8)))
        return aggregate(workers, claimed=bool(resource.get('claim_token')))

    def directory(self, step):
        return common.local(self.artifacts / SPECS[step] / SHARD)

    def retain(self, run, step, observation):
        directory = self.directory(step)
        directory.mkdir(parents=True, exist_ok=True)
        generation = None
        manifest = None
        for worker_result in observation.get('workers', []):
            value = worker_result['manifest']
            if value is None:
                continue
            name = worker.manifest_identity(value, step)
            if generation and generation != name:
                raise RuntimeError('workers disagree on replica generation')
            generation, manifest = name, value
            common.immutable(directory / 'generation', name.encode())
            cache = directory / name
            common.immutable(cache / 'manifest.json', json.dumps(value, sort_keys=True).encode())
            index = worker_result['worker']
            available = worker_result['available']
            if any(type(i) is not int or i < 0 or i >= len(value['chunks']) for i in available):
                raise RuntimeError('invalid manifest-indexed available chunk')
            # Finalizer worker0 legitimately has every imported chunk. Shard
            # workers can only contribute their deterministic modulo partition.
            available = [i for i in available if i % 8 == index]
            missing = [i for i in available if not (cache / f'predictions-{i:06d}.jsonl').is_file()][:32]
            if missing:
                if shutil.disk_usage(directory).free < 1536 * 1024**2 + 32 * 1024**2:
                    raise RuntimeError('insufficient durable controller disk headroom')
                fetched = self.call(run, step, index, 'export', generation=name, numbers=missing)
                for number, data in fetched.items():
                    number = int(number)
                    assert number in missing
                    payload = base64.b64decode(data, validate=True)
                    common.validate_chunk(payload, value, number)
                    common.immutable(cache / f'predictions-{number:06d}.jsonl', payload)
        pointer = directory / 'generation'
        if not pointer.is_file():
            return 0
        generation = pointer.read_text()
        manifest = json.loads((directory / generation / 'manifest.json').read_text())
        assert worker.manifest_identity(manifest, step) == generation
        return sum(len(indices) for i, indices in enumerate(manifest['chunks'])
                   if (directory / generation / f'predictions-{i:06d}.jsonl').is_file())

    def bundle(self, step, index, target, *, final=False):
        directory = self.directory(step)
        files = {}
        pointer = directory / 'generation'
        if pointer.is_file():
            name = pointer.read_text()
            manifest = json.loads((directory / name / 'manifest.json').read_text())
            assert worker.manifest_identity(manifest, step) == name
            files[name + '/manifest.json'] = json.dumps(manifest, sort_keys=True).encode()
            for number in range(len(manifest['chunks'])):
                if not final and number % 8 != index:
                    continue
                path = directory / name / f'predictions-{number:06d}.jsonl'
                if path.is_file():
                    payload = path.read_bytes()
                    common.validate_chunk(payload, manifest, number)
                    files[name + '/' + path.name] = payload
                elif final:
                    raise RuntimeError('finalizer requires the complete retained replica')
        elif final:
            raise RuntimeError('finalizer needs a retained manifest')
        with tarfile.open(target, 'x:') as archive:
            for name, data in sorted(files.items()):
                member = tarfile.TarInfo(name); member.size = len(data); member.mode = 0o600
                archive.addfile(member, io.BytesIO(data))
        from inference_runtime import digest
        return digest(target)

    def launch(self, resource, step, run, history):
        if not assignment(self.db, SPECS[step], resource):
            raise RuntimeError('assignment or capacity hold changed before preparation')
        directory = self.directory(step) / run['claim_token']
        directory.mkdir(parents=True, exist_ok=True)
        self.enqueue(run, step, list(range(8)), deadline=run['created_at'] + 300)

    def enqueue(self, run, step, indices, *, final=False, deadline=None):
        directory = self.directory(step) / run['claim_token']
        directory.mkdir(parents=True, exist_ok=True)
        request = dict(step=step, run=run, indices=indices, final=final,
                       deadline=deadline or time.time() + 300)
        # A launch intent is durable before detach; uncertain Popen/SSH outcomes
        # remain fenced for ten minutes, never immediately retried.
        for index in indices:
            (directory / f'dispatch-{index}.json').write_text(json.dumps(dict(at=time.time(), final=final)))
        path = directory / ('launch-' + uuid.uuid4().hex + '.json')
        common.immutable(path, json.dumps(request, sort_keys=True).encode())
        with (directory / 'preparation.log').open('ab') as log:
            # The detached controller staging task checks a bounded deadline;
            # each remote wrapper becomes visible before the large capsule SCP.
            subprocess.Popen([sys.executable, str(HERE / 'asia_recovery.py'), '--stage', str(path)],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, env=dict(os.environ, JOBMAN_STATE_DIR=str(self.db.root)))

    def dispatch_worker(self, run, step, index, *, final=False, deadline=None):
        deadline = deadline or time.time() + 300
        if not assignment(self.db, SPECS[step], run):
            raise RuntimeError('assignment changed before worker dispatch')
        current = next(row for row in ExternalRuns(self.db).rows(SPECS[step]) if row['claim_token'] == run['claim_token'])
        assert current['state'] in ACTIVE
        observation = self.call(run, step, index, 'probe')
        if not observation['idle']:
            raise RuntimeError('worker no longer freshly idle; no process stopped')
        directory = self.directory(step) / run['claim_token']
        directory.mkdir(parents=True, exist_ok=True)
        mode = 'finalize' if final else 'shard'
        bundle = directory / f'resume-{index}-{mode}-{uuid.uuid4().hex}.tar'
        checksum = self.bundle(step, index, bundle, final=final)
        files = [HERE / 'asia_worker.py', HERE / 'inference_worker.py', HERE / 'inference_runtime.py',
                 HERE / 'olmo/run_checkpoint.py', HERE / 'olmo/prefetch_model.py']
        code_hash = hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
        remote = str(worker.ROOT / ('source-' + code_hash))
        target = str(worker.ROOT / f'step-{step}')
        guard = 'import subprocess;from pathlib import Path\n'
        import inspect
        guard += 'LOCAL_FS=' + repr(common.LOCAL_FS) + '\n' + inspect.getsource(common.local)
        guard += f'local({remote!r}).mkdir(parents=True,exist_ok=True)\nlocal({target!r}).mkdir(parents=True,exist_ok=True)\n'
        self.ssh(run, index, 'python3 -c ' + shlex.quote(guard))
        for path in files + [bundle]:
            self.stage_immutable(run, index, path, remote + '/' + path.name)
        # Recheck assignment after software transfer, before any worker launch.
        if not assignment(self.db, SPECS[step], run):
            raise RuntimeError('assignment changed during staging')
        current = next(row for row in ExternalRuns(self.db).rows(SPECS[step]) if row['claim_token'] == run['claim_token'])
        assert current['state'] in ACTIVE and time.time() <= deadline, 'claim superseded or dispatch expired'
        command = ('nohup env JOBMAN_ASIA_TOKEN=' + run['claim_token'] + ' python3 -u '
            + shlex.quote(remote + '/asia_worker.py') + f' launch {step} {run["claim_token"]} {index} {deadline} {mode} '
            + shlex.quote(remote + '/' + bundle.name) + ' ' + checksum
            + ' >>' + shlex.quote(target + '/evaluation.log') + ' 2>&1 </dev/null & echo ASIA_WRAPPER_PID=$!')
        self.ssh(run, index, command)
        capsule = common.local(self.db.root / 'external-runtime/capsule.tar.gz')
        remote_capsule = str(worker.ROOT / ('capsule-' + worker.CAPSULE_SHA + '.tar.gz'))
        # Exact deterministic cache check, never a directory listing.
        exists = self.ssh(run, index, 'test -f ' + shlex.quote(remote_capsule) + ' && echo PRESENT || echo MISSING').stdout.strip()
        if exists != 'PRESENT':
            temporary = remote_capsule + '.' + run['claim_token'] + '.partial'
            self.scp(run, index, capsule, temporary, timeout=900)
            promote = ('import os,hashlib;from pathlib import Path\n'
                + f'p=Path({temporary!r});h=hashlib.sha256()\n'
                + 'with p.open("rb") as f:\n for block in iter(lambda:f.read(8388608),b""):h.update(block)\n'
                + f'assert h.hexdigest()=={worker.CAPSULE_SHA!r}\n'
                + f'target=Path({remote_capsule!r})\n'
                + 'if not target.exists():os.link(p,target)\np.unlink()\n')
            self.ssh(run, index, 'python3 -c ' + shlex.quote(promote), timeout=180)

    def scp(self, run, index, path, destination, timeout=180):
        result = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(common.local(path)),
            run['tpu_name'] + ':' + destination, '--project=vision-mix', '--zone=' + ZONE,
            '--worker=' + str(index)], capture_output=True, text=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f'worker {index} staging failed: ' + result.stderr[-1000:])

    def stage_immutable(self, run, index, path, destination):
        from inference_runtime import digest
        checksum = digest(common.local(path))
        check = ('import hashlib;from pathlib import Path\n' + f'p=Path({destination!r})\n'
                 + 'if p.exists():\n assert p.is_file() and not p.is_symlink()\n'
                 + f' assert hashlib.sha256(p.read_bytes()).hexdigest()=={checksum!r}\n print("PRESENT")\n'
                 + 'else:print("MISSING")\n')
        if self.ssh(run, index, 'python3 -c ' + shlex.quote(check)).stdout.strip() == 'PRESENT':
            return
        temporary = destination + '.' + run['claim_token'] + '.partial'
        self.scp(run, index, path, temporary)
        promote = ('import hashlib,os;from pathlib import Path\n'
                   + f'p=Path({temporary!r});target=Path({destination!r})\n'
                   + f'assert hashlib.sha256(p.read_bytes()).hexdigest()=={checksum!r}\n'
                   + 'if target.exists():assert target.read_bytes()==p.read_bytes()\n'
                   + 'else:os.link(p,target)\np.unlink()\n')
        self.ssh(run, index, 'python3 -c ' + shlex.quote(promote))

    def repairable(self, run, step, observation):
        """Two fresh idle probes and expired dispatch uncertainty per worker."""
        directory = self.directory(step) / run['claim_token']
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'worker-absence.json'
        previous = json.loads(path.read_text()) if path.is_file() else {}
        absent = {}
        repair = []
        now = time.time()
        for result in observation['workers']:
            index = result['worker']
            manifest = result.get('manifest')
            expected = [i for i in range(len(manifest['chunks'])) if i % 8 == index] if manifest else None
            if expected is not None and set(expected) <= set(result.get('available', [])):
                continue
            if not result['idle']:
                continue
            before = previous.get(str(index), now)
            absent[str(index)] = before
            receipt = directory / f'dispatch-{index}.json'
            dispatched = json.loads(receipt.read_text())['at'] if receipt.is_file() else run['created_at']
            if now - before >= 30 and now - dispatched >= 600:
                repair.append(index)
        path.write_text(json.dumps(absent))
        return repair

    def finalizer_ready(self, run, step):
        receipt = self.directory(step) / run['claim_token'] / 'dispatch-0.json'
        if not receipt.is_file():
            return True
        previous = json.loads(receipt.read_text())
        return not previous.get('final') or time.time() - previous['at'] >= 600

    def reset_absence(self, run, step):
        directory = self.directory(step) / run['claim_token']
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'worker-absence.json').write_text('{}')

    def finish(self, run, step):
        data = self.call(run, step, 0, 'final')
        directory = self.directory(step) / run['claim_token'] / 'final'
        checksums = {}
        for name, encoded in data.items():
            assert name in {'protocol-manifest.json', 'metrics.json', 'metrics-all.jsonl'}
            payload = base64.b64decode(encoded, validate=True)
            common.immutable(directory / name, payload)
            checksums[name] = hashlib.sha256(payload).hexdigest()
        assert len(checksums) == 3
        summary = json.dumps(checksums, sort_keys=True).encode()
        common.immutable(directory / 'checksums.json', summary)
        return str(directory), hashlib.sha256(summary).hexdigest()


def tick(database, *, launch=False, adapter=None):
    from shared_inference_controller import enabled, transitioning
    if enabled(database) or transitioning(database):return []
    adapter = adapter or Adapter(database)
    store = ExternalRuns(database)
    state = snapshot(database)
    rows = []
    for step, experiment_id in SPECS.items():
        experiment = next((row for row in state['experiments'] if row['experiment_id'] == experiment_id), None)
        if not experiment:
            continue
        history = [run for run in store.rows(experiment_id) if run['shard_id'] == SHARD]
        active = [run for run in history if run['state'] in ACTIVE]
        for run in active:
            row = dict(adapter=ADAPTER, experiment_id=experiment_id, resource_id=run['resource_id'],
                       tpu_name=run['tpu_name'], run_id=run['run_id'])
            try:
                observed = adapter.probe(run, step)
                retained = adapter.retain(run, step, observed)
                status = observed['state']
                final = {}
                phase = 'replica-inference'
                if retained == 3840 and observed.get('final'):
                    uri, checksum = adapter.finish(run, step)
                    final = dict(output_uri=uri, output_checksum=checksum)
                    status = 'SUCCEEDED'; phase = 'replica-complete'
                elif retained == 3840 and observed.get('workers'):
                    status = 'RUNNING'; phase = 'replica-awaiting-finalizer'
                    worker0 = next(w for w in observed['workers'] if w['worker'] == 0)
                    if launch and worker0['idle'] and adapter.finalizer_ready(run, step) and assignment(database, experiment_id, run):
                        adapter.enqueue(run, step, [0], final=True)
                        phase = 'replica-finalizing'
                elif status == 'RUNNING' and not observed.get('assigned_work_active'):
                    phase = 'preparing-replica-workers'
                if (retained < 3840 and observed.get('workers') and launch
                        and assignment(database, experiment_id, run)):
                    repair = adapter.repairable(run, step, observed)
                    if repair:
                        adapter.enqueue(run, step, repair)
                        status = 'UNKNOWN'; phase = 'preparing-replica-workers'
                measured = [w for w in observed.get('workers', []) if w.get('manifest')]
                generated = (sum(len(w['manifest']['chunks'][i]) for w in measured
                             for i in w['available'] if i % 8 == w['worker']) if measured else None)
                detail = dict(run_id=run['run_id'], phase=phase, canonical_progress=False,
                    observation_time=observed.get('observed_at'), boot_id=observed.get('boot_id'),
                    progress=dict(completed=retained, total=3840), retained_count=retained,
                    generated_count=generated,
                    progress_observed_at=observed.get('observed_at') if measured else None,
                    assigned_work_active=observed.get('assigned_work_active'),
                    workers=[{k: w.get(k) for k in ('worker', 'observed_at', 'processes', 'device_pids',
                                                  'assigned_work_active', 'phase', 'error')} for w in observed.get('workers', [])])
                detail.update(progress_change_evidence(run.get('detail'), detail))
                current = store.observe(run['claim_token'], status, detail=json.dumps(detail, sort_keys=True), **final)
                row.update(status=current['state'], retained_count=retained, phase=phase,
                           observed_at=observed.get('observed_at'))
            except Exception as exc:
                adapter.reset_absence(run, step)
                store.observe(run['claim_token'], 'UNKNOWN', detail='Asia observation/dispatch uncertainty: ' + str(exc)[-1400:])
                row.update(status='UNKNOWN', reason=str(exc)[-1400:])
            rows.append(row)
        if active or experiment['lifecycle'] != 'ACTIVE' or (history and history[-1]['state'] == 'SUCCEEDED'):
            continue
        owners = {run['resource_id'] for run in store.rows() if run['state'] in ACTIVE}
        for resource in experiment['assigned_resources']:
            if resource['region'] != 'asia-northeast1' or resource['accelerator'] != 'v6e-32':
                continue
            row = dict(adapter=ADAPTER, experiment_id=experiment_id, resource_id=resource['resource_id'],
                       tpu_name=resource['tpu_name'])
            if resource['resource_id'] in owners:
                rows.append({**row, 'status': 'BUSY'}); continue
            if not assignment(database, experiment_id, resource):
                rows.append({**row, 'status': 'WAITING_CAPACITY_HOLD'}); continue
            try:
                observed = adapter.probe(resource, step)
                row['observed_at'] = observed.get('observed_at')
                if observed['state'] != 'ABSENT' or not observed.get('idle'):
                    rows.append({**row, 'status': 'NOT_FRESH_IDLE', 'reason': observed.get('detail', observed['state'])}); continue
                if not launch:
                    rows.append({**row, 'status': 'READY_TO_LAUNCH'}); break
                if not assignment(database, experiment_id, resource):
                    raise RuntimeError('assignment changed immediately before claim')
                database.register_experiment_shards(experiment_id, [SHARD])
                run = store.claim(experiment_id, SHARD, resource['resource_id'], expected_tpu_name=resource['tpu_name'])
                try:
                    adapter.launch(resource, step, run, history)
                    rows.append({**row, 'status': 'LAUNCHING', 'run_id': run['run_id']})
                except Exception as exc:
                    store.observe(run['claim_token'], 'UNKNOWN', detail='Launch outcome requires fresh observation: ' + str(exc)[-1400:])
                    rows.append({**row, 'status': 'UNKNOWN', 'run_id': run['run_id'], 'reason': str(exc)[-1400:]})
                break
            except Exception as exc:
                rows.append({**row, 'status': 'BLOCKED', 'reason': str(exc)[-1400:]})
    return rows


def stage(path):
    from jobman.database import Database
    import fcntl
    request = json.loads(Path(path).read_text())
    run, step = request['run'], request['step']
    db = Database(); adapter = Adapter(db)
    with Path(path).with_suffix('.lock').open('a') as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert time.time() <= request['deadline'], 'late preparation controller refused'
        fresh = adapter.probe(run, step)
        assert fresh.get('workers'), 'all eight workers must be freshly reachable before staging'
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [(index, pool.submit(adapter.dispatch_worker, run, step, index,
                        final=request['final'], deadline=request['deadline'])) for index in request['indices']]
            for index, future in futures:
                try:
                    future.result()
                    print(json.dumps(dict(worker=index, staging='complete')), flush=True)
                except Exception as exc:
                    print(json.dumps(dict(worker=index, staging='failed', error=str(exc)[-1400:])), flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 3 and sys.argv[1] == '--stage'
    stage(sys.argv[2])
