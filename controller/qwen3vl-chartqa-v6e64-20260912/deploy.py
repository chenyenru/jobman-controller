from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, '/home/rebecca/repo/jobman')
from jobman.cloud import CloudRuntime
from jobman.config import load_queue
from jobman.database import Database
from jobman.external import ExternalRuns

HERE = Path('/home/rebecca/controller/qwen3vl-chartqa-v6e64-20260912')
ROOT = '/home/rebecca/qwen3vl-chartqa-v6e64-20260912'
SOURCE_SHA = '4f50abb99dd34b0065b0a3faeb1c24851617ad20c4edbc6c7db7ad66fafef533'
RUNTIME_SHA = 'a5ad29a3dccf12bbb610f2f4a6be4dd6cd834c0e2429cf41ad267592b296730b'
SOURCE = ROOT + '/source-' + SOURCE_SHA
EXPERIMENT = 'qwen3vl-8b-chartqa-rlvr-20260912'
RESOURCE = 'suspended-refresh-east5b-v6e64-x1-20260905-r1:0'
TPU = 'rebecca-jobman-suspended-refresh-east5b-v6e64-x1-20260905-r1-1'
PROJECT = 'vision-mix'
ZONE = 'us-east5-b'
QUEUE = '/home/rebecca/.local/state/jobman/queues/suspended-refresh-east5b-v6e64-x1-20260905-r1/snapshots/d09fe552d02f3fc24429fb271e2954a566310d2d230535a28f719a3acf54d12f/queue.yaml'
ARTIFACTS = ['source.tar.gz', 'deployed-versions.json', 'config.yaml', 'prepare.sh', 'launch_one.sh']
STATUS = HERE / 'deploy-status.json'
LOG = HERE / 'deploy.log'
OVERALL_DEADLINE = time.time() + 43200


def emit(phase: str, **fields):
    value = {'schema': 1, 'phase': phase, 'observed_at': time.time(), **fields}
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True))
    temporary.replace(STATUS)
    with LOG.open('a') as stream:
        stream.write(json.dumps(value, sort_keys=True) + '\n')
    print(json.dumps(value, sort_keys=True), flush=True)


def run(command: list[str], *, timeout: int, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    if check and result.returncode:
        detail = ((result.stderr or '') + '\n' + (result.stdout or '')).strip()
        raise RuntimeError(f'{command[0]} exited {result.returncode}: {detail[-4000:]}')
    return result


def gcloud_base(track: str | None = None) -> list[str]:
    value = ['gcloud']
    if track:
        value.append(track)
    return value


def ssh(worker: str | int, command: str, *, timeout: int = 1200) -> subprocess.CompletedProcess:
    return run(gcloud_base('alpha') + ['compute', 'tpus', 'tpu-vm', 'ssh', TPU,
        '--project=' + PROJECT, '--zone=' + ZONE, '--worker=' + str(worker), '--command=' + command], timeout=timeout)


def guard() -> dict:
    secret = json.loads((HERE / 'claim.json').read_text())
    db = Database()
    current = next((row for row in ExternalRuns(db).rows(EXPERIMENT)
                    if row['run_id'] == secret['run_id']), None)
    if not current or current['claim_token'] != secret['claim_token']:
        raise RuntimeError('ChartQA claim identity changed')
    if current['state'] not in {'LAUNCHING', 'RUNNING', 'UNKNOWN'}:
        raise RuntimeError('ChartQA claim is no longer active: ' + str(current['state']))
    if current['resource_id'] != RESOURCE or current['tpu_name'] != TPU:
        raise RuntimeError('ChartQA placement identity changed')
    routing = json.loads(Path('/home/rebecca/.local/state/jobman/board-resource-assignments.json').read_text())
    if routing.get(RESOURCE, {}).get('experiment_id') != EXPERIMENT:
        raise RuntimeError('ChartQA routing changed')
    return current


def cloud_identity() -> dict:
    result = run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', TPU,
        '--project=' + PROJECT, '--zone=' + ZONE, '--format=json'], timeout=60)
    value = json.loads(result.stdout)
    if value.get('state') not in {'READY', 'ACTIVE'}:
        raise RuntimeError('TPU is not ready: ' + str(value.get('state')))
    if value.get('acceleratorType') != 'v6e-64':
        raise RuntimeError('TPU accelerator changed')
    endpoints = value.get('networkEndpoints') or []
    if len(endpoints) != 16:
        raise RuntimeError('TPU worker count changed')
    return value


def stage_and_prepare():
    emit('STAGING')
    ssh('all', 'mkdir -p ' + ROOT, timeout=300)
    run(gcloud_base('alpha') + ['compute', 'tpus', 'tpu-vm', 'scp',
        *[str(HERE / name) for name in ARTIFACTS], TPU + ':' + ROOT + '/',
        '--project=' + PROJECT, '--zone=' + ZONE, '--worker=all'], timeout=900)
    # W&B authenticates only process zero. Preserve mode 0600 and never print the file.
    run(gcloud_base('alpha') + ['compute', 'tpus', 'tpu-vm', 'scp',
        '/home/rebecca/.netrc', TPU + ':/home/rebecca/.netrc',
        '--project=' + PROJECT, '--zone=' + ZONE, '--worker=0'], timeout=180)
    ssh(0, 'chmod 600 /home/rebecca/.netrc', timeout=120)
    emit('PREPARING_WORKERS')
    result = ssh('all', 'bash -lc "bash ' + ROOT + '/prepare.sh"', timeout=2400)
    with (HERE / 'prepare-last.log').open('w') as stream:
        stream.write((result.stdout or '') + '\n' + (result.stderr or ''))
    verify = ssh('all', "bash -lc 'root=" + ROOT + "; test -s \"$root/prepared.json\"; python3 -c \"import json; p=json.load(open(\\\"$root/prepared.json\\\")); assert p[\\\"source_sha256\\\"]==\\\"" + SOURCE_SHA + "\\\" and p[\\\"runtime_sha256\\\"]==\\\"" + RUNTIME_SHA + "\\\" and p[\\\"dataset_train_rows\\\"]==28299; print(\\\"PREPARED_OK\\\",p[\\\"host\\\"])\"'", timeout=300)
    if verify.stdout.count('PREPARED_OK') != 16:
        raise RuntimeError('Expected 16 prepared workers, observed ' + str(verify.stdout.count('PREPARED_OK')))
    emit('PREPARED', workers=16, dataset_train_rows=28299)


def collective(identity: dict) -> bool:
    emit('COLLECTIVE_RUNNING')
    coordinator = identity['networkEndpoints'][0]['ipAddress']
    def one(index: int):
        command = (f'set -euo pipefail; export PYTHONPATH={SOURCE}; export JAX_PLATFORMS=tpu; '
            f'export TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1 TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS=300; '
            f'export JAX_COORDINATOR_ADDRESS={coordinator}:8476 JAX_PROCESS_COUNT=16 JAX_PROCESS_ID={index}; '
            f'export JAX_ENABLE_COMPILATION_CACHE=false; cd {SOURCE}; '
            f'exec timeout --signal=TERM --kill-after=30 360 {ROOT}/venv/bin/python '
            'scripts/grpo_multihost_preflight.py --collective --expected-workers 16 --expected-local-devices 4')
        try:
            result = ssh(index, command, timeout=450)
            return index, result.returncode, result.stdout, result.stderr
        except Exception as error:
            return index, 124, '', str(error)
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = sorted(f.result() for f in [pool.submit(one, i) for i in range(16)])
    (HERE / 'collective-last.json').write_text(json.dumps([
        {'worker': i, 'returncode': rc, 'stdout_tail': out[-2000:], 'stderr_tail': err[-2000:]}
        for i, rc, out, err in results], sort_keys=True, indent=2))
    passed = all(rc == 0 and 'QWEN3VL_PREFLIGHT_COLLECTIVE=' in out for i, rc, out, err in results)
    emit('COLLECTIVE_PASS' if passed else 'COLLECTIVE_FAILED', workers_passed=sum(
        rc == 0 and 'QWEN3VL_PREFLIGHT_COLLECTIVE=' in out for i, rc, out, err in results))
    return passed


def launch(identity: dict, claim: dict):
    coordinator = identity['networkEndpoints'][0]['ipAddress']
    deadline = int(time.time() + 300)
    context = {'schema': 1, 'run_id': claim['run_id'], 'resource_id': RESOURCE,
        'tpu_name': TPU, 'zone': ZONE, 'accelerator': 'v6e-64',
        'source_sha256': SOURCE_SHA, 'created_at': time.time(), 'launch_deadline': deadline}
    context_path = HERE / 'launch-context.json'
    descriptor = os.open(context_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(context, stream, sort_keys=True)
    token = claim['claim_token']
    emit('LAUNCH_REQUESTED', workers=16)
    def one(index: int):
        remote = (f'set -euo pipefail; test "$(date +%s)" -lt {deadline}; '
            f'nohup bash {ROOT}/launch_one.sh {index} {coordinator} {token} {deadline} '
            f'>>{ROOT}/logs/launcher-{index}.log 2>&1 </dev/null & echo LAUNCH_PID=$!')
        try:
            result = ssh(index, remote, timeout=180)
            return index, result.returncode, result.stdout, result.stderr
        except Exception as error:
            return index, 124, '', str(error)
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = sorted(f.result() for f in [pool.submit(one, i) for i in range(16)])
    (HERE / 'launch-results.json').write_text(json.dumps([
        {'worker': i, 'returncode': rc, 'stdout': out[-1000:], 'stderr': err[-1000:]}
        for i, rc, out, err in results], sort_keys=True, indent=2))
    if not all(rc == 0 and 'LAUNCH_PID=' in out for i, rc, out, err in results):
        ExternalRuns(Database()).observe(token, 'UNKNOWN', detail='ChartQA multi-host launch transport was ambiguous; exact worker observation required before any retry.')
        raise RuntimeError('Ambiguous multi-host launch; claim retained UNKNOWN')
    for attempt in range(12):
        time.sleep(30)
        def observe(index: int):
            code = r'''python3 - <<'PY'
from pathlib import Path
import json,os,subprocess
claim=os.environ['EXPECTED_CLAIM']
trainers=[]
for p in Path('/proc').iterdir():
 if not p.name.isdecimal(): continue
 try:
  env=dict(x.split('=',1) for x in (p/'environ').read_bytes().decode().split('\0') if '=' in x)
  args=(p/'cmdline').read_bytes().decode().split('\0')
  if env.get('QWEN3VL_DEPLOYMENT_TOKEN')==claim and 'qwen3vl.grpo' in args:
   trainers.append(int(p.name))
 except (OSError,UnicodeError): pass
devices=[str(p) for p in Path('/dev/vfio').iterdir() if p.name.isdecimal()]
r=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
users=sorted(set(map(int,r.stdout.split()))) if r.returncode==0 and r.stdout.strip() else []
print(json.dumps({'trainers':trainers,'device_pids':users,'ready':len(trainers)==1 and trainers[0] in users}))
PY'''
            result = ssh(index, 'EXPECTED_CLAIM=' + token + ' bash -lc ' + json.dumps(code), timeout=120)
            lines=[line for line in result.stdout.splitlines() if line.startswith('{')]
            return index, json.loads(lines[-1]) if lines else {'ready': False}
        with ThreadPoolExecutor(max_workers=16) as pool:
            observations=sorted(f.result() for f in [pool.submit(observe,i) for i in range(16)])
        (HERE/'launch-observations.json').write_text(json.dumps(dict(observed_at=time.time(),workers=[{'worker':i,**v} for i,v in observations]),sort_keys=True,indent=2))
        if all(value.get('ready') for _,value in observations):
            ExternalRuns(Database()).observe(token, 'RUNNING', detail='ChartQA trainer verified on 16/16 workers and each exact trainer PID owns TPU devices; 64-device collective passed before launch.')
            emit('PROCESS_STARTED', workers=16, devices=64)
            return
    ExternalRuns(Database()).observe(token, 'UNKNOWN', detail='ChartQA launch commands succeeded but 16-worker TPU ownership was not verified within six minutes; claim retained and no retry issued.')
    raise RuntimeError('Trainer ownership verification timed out')


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    with (HERE / 'deploy.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cloud = CloudRuntime(load_queue(QUEUE))
        attempt = 0
        while time.time() < OVERALL_DEADLINE:
            attempt += 1
            claim = guard()
            emit('WAITING_FOR_CAPACITY', attempt=attempt)
            cloud.validate_bucket_region()
            cloud.ensure_ready(TPU, deadline=OVERALL_DEADLINE, poll_interval=60)
            identity = cloud_identity()
            emit('CAPACITY_READY', attempt=attempt)
            try:
                stage_and_prepare()
                identity = cloud_identity()
                if not collective(identity):
                    time.sleep(120)
                    continue
                identity = cloud_identity()
                launch(identity, claim)
                emit('RUNNING', workers=16, devices=64)
                return
            except Exception as error:
                emit('RETRYABLE_FAILURE', attempt=attempt, error=str(error)[-2000:])
                # A passed collective followed by launch-context creation is single-use.
                if (HERE / 'launch-context.json').exists():
                    raise
                time.sleep(120)
        raise RuntimeError('Capacity/deployment deadline expired')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        emit('BLOCKED', error=str(error)[-3000:])
        raise
